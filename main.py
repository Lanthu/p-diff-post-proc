import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def read_csv_files(folder_path):
    """
    Read all CSV files from a given folder.
    
    Args:
        folder_path (str): Path to the folder containing CSV files
    
    Returns:
        dict: Dictionary where keys are filenames and values are DataFrames
    """
    dataframes = {}
    for file in os.listdir(folder_path):
        if file.endswith('.csv'):
            file_path = os.path.join(folder_path, file)
            dataframes[file] = pd.read_csv(file_path)
    return dataframes

def convert_voltages_to_pressure(df, conversion_factor, voltage_col1=None, voltage_col2=None):
    """
    Process voltage data: subtract initial values and convert to pressure.
    
    This function:
    1. Subtracts the first recorded value from each voltage column
    2. Converts the adjusted voltages to pressure (Pa) by multiplying with a conversion factor
    
    Args:
        df (pd.DataFrame): DataFrame with columns [time, voltage1, voltage2]
        conversion_factor (float): Factor to multiply voltage by to get pressure in Pa
        voltage_col1 (str, optional): Name of first voltage column. If None, uses second column
        voltage_col2 (str, optional): Name of second voltage column. If None, uses third column
    
    Returns:
        pd.DataFrame: New DataFrame with original columns plus two pressure columns:
                      'pressure_1' and 'pressure_2'
    """
    df_processed = df.copy()
    
    # Determine voltage column names
    if voltage_col1 is None or voltage_col2 is None:
        cols = df_processed.columns.tolist()
        if voltage_col1 is None:
            voltage_col1 = cols[1]  # Second column (first voltage)
        if voltage_col2 is None:
            voltage_col2 = cols[2]  # Third column (second voltage)
    
    # Subtract initial values from voltage columns
    initial_voltage_1 = df_processed[voltage_col1].iloc[0]
    initial_voltage_2 = df_processed[voltage_col2].iloc[0]
    
    df_processed[voltage_col1] = df_processed[voltage_col1] - initial_voltage_1
    df_processed[voltage_col2] = df_processed[voltage_col2] - initial_voltage_2
    
    # Convert to pressure by multiplying with conversion factor
    df_processed['p1 in Pa'] = df_processed[voltage_col1] * conversion_factor
    df_processed['p2 in Pa'] = df_processed[voltage_col2] * conversion_factor

    # Calculate absolute pressure difference
    df_processed['p_diff in Pa'] = np.abs(df_processed['p1 in Pa'] - df_processed['p2 in Pa'])

    return df_processed

def calculate_viscosity_hagen_poiseuille(df, length, radius, flow_rate):
    """
    Calculate viscosity using Hagen-Poiseuille equation.
    
    The equation is: Q = (π * r^4 * ΔP) / (8 * η * L)
    Rearranged to solve for viscosity (η): η = (π * r^4 * ΔP) / (8 * Q * L)
    
    Args:
        df (pd.DataFrame): DataFrame with a column 'p_diff in Pa' representing pressure difference
        length (float): Length of the tube (L) in meters
        radius (float): Radius of the tube (r) in meters
        flow_rate (float): Flow rate (Q) in m^3/s
    """
    l = length # Length in meters
    r = radius # Radius in meters
    Q = flow_rate  # Flow rate in m^3/s

    # Calculate viscosity for each row in the DataFrame
    df['viscosity in Pa.s'] = (np.pi * r**4 * df['p_diff in Pa']) / (8 * Q * l)
    df['viscosity in mPa.s'] = df['viscosity in Pa.s'] * 1000  # Convert to mPa.s

    return df

def detect_plateau_viscosity(df, viscosity_col='viscosity in mPa.s', 
                            window_size=10, std_threshold=0.1, min_plateau_size=5):
    """
    Detect a plateau in viscosity data and calculate its average.
    
    A plateau is identified as a region where viscosity values are relatively constant
    (low standard deviation) and non-zero.
    
    Args:
        df (pd.DataFrame): DataFrame containing viscosity data
        viscosity_col (str): Name of the viscosity column to analyze
        window_size (int): Size of rolling window for plateau detection
        std_threshold (float): Standard deviation threshold to identify plateaus.
                              Values below this indicate a plateau region.
        min_plateau_size (int): Minimum number of points to consider as a valid plateau
    
    Returns:
        dict: Contains:
            - 'average_viscosity': Average viscosity of the detected plateau
            - 'plateau_start_idx': Starting index of the plateau
            - 'plateau_end_idx': Ending index of the plateau
            - 'num_points': Number of points in the plateau
            - 'std_dev': Standard deviation of the plateau
    """
    viscosity = df[viscosity_col].values
    
    # Calculate rolling standard deviation to find stable regions
    rolling_std = pd.Series(viscosity).rolling(window=window_size, center=True).std()
    
    # Find regions where std is below threshold and viscosity is not zero
    is_plateau = (rolling_std < std_threshold) & (viscosity > 0)
    
    # Find contiguous plateau regions
    plateau_regions = []
    current_start = None
    
    for i, is_plat in enumerate(is_plateau):
        if is_plat:
            if current_start is None:
                current_start = i
        else:
            if current_start is not None:
                plateau_length = i - current_start
                if plateau_length >= min_plateau_size:
                    plateau_regions.append((current_start, i - 1))
                current_start = None
    
    # Check if last region was a plateau
    if current_start is not None:
        plateau_length = len(is_plateau) - current_start
        if plateau_length >= min_plateau_size:
            plateau_regions.append((current_start, len(is_plateau) - 1))
    
    # Select the longest plateau region
    if not plateau_regions:
        raise ValueError("No stable viscosity plateau found in the data")
    
    longest_plateau = max(plateau_regions, key=lambda x: x[1] - x[0])
    start_idx, end_idx = longest_plateau
    
    plateau_data = viscosity[start_idx:end_idx + 1]
    
    return {
        'average_viscosity': float(np.mean(plateau_data)),
        'plateau_start_idx': start_idx,
        'plateau_start_time': df['time_s'].iloc[start_idx],
        'plateau_end_idx': end_idx,
        'plateau_end_time': df['time_s'].iloc[end_idx],
        'num_points': len(plateau_data),
        'std_dev': float(np.std(plateau_data))
    }

def plot_viscosity_plateau(df, plateau_info, filename, true_viscosity=None, save_path=None):
    """
    Plot viscosity data with detected plateau highlighted.
    
    Args:
        df (pd.DataFrame): DataFrame with viscosity data and time column
        plateau_info (dict): Dictionary from detect_plateau_viscosity() containing plateau info
        filename (str): Filename for the plot title
        true_viscosity (float, optional): True viscosity of the fluid (in mPa·s)
        save_path (str, optional): Path to save the figure. If None, displays the plot
    """
    plt.figure(figsize=(12, 6))
    
    # Plot viscosity data
    plt.plot(df['time_s'], df['viscosity in mPa.s'], 'b-', linewidth=1.5, label='Viscosity data')
    
    # Highlight plateau region with shaded area
    plateau_start_time = plateau_info['plateau_start_time']
    plateau_end_time = plateau_info['plateau_end_time']
    plt.axvspan(plateau_start_time, plateau_end_time, alpha=0.2, color='green', label='Plateau region')
    
    # Draw horizontal line at plateau viscosity level
    plateau_viscosity = plateau_info['average_viscosity']
    plt.axhline(y=plateau_viscosity, color='red', linestyle='--', linewidth=2, 
                label=f'Plateau viscosity: {plateau_viscosity:.2f} mPa.s')
    
    # Add vertical lines at plateau boundaries
    plt.axvline(x=plateau_start_time, color='orange', linestyle=':', alpha=0.7)
    plt.axvline(x=plateau_end_time, color='orange', linestyle=':', alpha=0.7)
    
    # Plot true viscosity if provided
    if true_viscosity is not None:
        plt.axhline(y=true_viscosity, color='purple', linestyle='-.', linewidth=2,
                    label=f'True viscosity: {true_viscosity:.2f} mPa.s')
    
    plt.xlabel('Time (s)', fontsize=11)
    plt.ylabel('Viscosity (mPa.s)', fontsize=11)
    plt.title(f'Viscosity Data with Detected Plateau - {filename}', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def extract_flow_rate_from_filename(filename):
    """
    Extract volume flow rate from filename and convert to m³/s.
    
    Assumes filename format like: Measurement_2026_04_20_17_56_12_60mlmin.csv
    where the number before 'mlmin' is the flow rate in mL/min.
    
    Args:
        filename (str): Filename containing the flow rate
    
    Returns:
        float: Flow rate in m³/s
    
    Raises:
        ValueError: If flow rate cannot be extracted from filename
    """
    try:
        # Find the position of 'mlmin' in the filename
        if 'mlmin' not in filename:
            raise ValueError(f"Flow rate indicator 'mlmin' not found in {filename}")
        
        # Extract the part before 'mlmin'
        parts = filename.replace('.csv', '').split('_')
        # The last part should be something like '60mlmin'
        flow_part = parts[-1]
        
        # Remove 'mlmin' to get the number
        flow_str = flow_part.replace('mlmin', '')
        flow_rate_mlmin = float(flow_str)
        
        # Convert from mL/min to m³/s
        flow_rate_m3s = flow_rate_mlmin * 1.0e-6 / 60
        
        return flow_rate_m3s
    except (ValueError, IndexError) as e:
        raise ValueError(f"Could not extract flow rate from filename '{filename}': {e}")

def extract_viscosity_from_filename(filename):
    """
    Extract true viscosity of the fluid from filename.
    
    Assumes filename format like: Measurement_2026_04_20_16_32_22_Wasserglycerin_8.26mPas_80mlmin.csv
    where the number before 'mPas' is the true viscosity in mPa·s.
    
    Args:
        filename (str): Filename containing the viscosity
    
    Returns:
        float: Viscosity in mPa·s
    
    Raises:
        ValueError: If viscosity cannot be extracted from filename
    """
    try:
        if 'mPas' not in filename:
            raise ValueError(f"Viscosity indicator 'mPas' not found in {filename}")
        
        # Find the position of 'mPas' and extract the number before it
        base_name = filename.replace('.csv', '')
        
        # Split by underscore and find the part containing 'mPas'
        parts = base_name.split('_')
        
        for part in parts:
            if 'mPas' in part:
                # Remove 'mPas' to get the number (in mPa·s)
                visc_str = part.replace('mPas', '')
                viscosity_mpas = float(visc_str)
                
                return viscosity_mpas
        
        raise ValueError("Could not find viscosity value in filename")
    except (ValueError, IndexError) as e:
        raise ValueError(f"Could not extract viscosity from filename '{filename}': {e}")

def process_measurement_file(filename, df):
    """
    Process a single measurement CSV file through the entire pipeline.
    
    Args:
        filename (str): Name of the CSV file
        df (pd.DataFrame): DataFrame containing the raw measurement data
    
    Returns:
        dict: Dictionary containing all processing results with keys:
            - 'filename': Original filename
            - 'df_processed': Processed dataframe with all calculated columns
            - 'flow_rate': Extracted flow rate in m³/s
            - 'flow_rate_mlmin': Flow rate in mL/min
            - 'true_viscosity': True viscosity extracted from filename in mPa.s
            - 'calculated_viscosity': Calculated viscosity from plateau in mPa.s
            - 'viscosity_error_pct': Error percentage (None if true viscosity not available)
            - 'avg_pressure_loss': Average pressure loss in Pa
            - 'plateau_info': Dictionary with plateau detection results
            - 'plot_path': Path where the plot was saved
            - 'error': Error message if processing failed (None if successful)
    """
    results = {
        'filename': filename,
        'df_processed': None,
        'flow_rate': None,
        'flow_rate_mlmin': None,
        'true_viscosity': None,
        'calculated_viscosity': None,
        'viscosity_error_pct': None,
        'avg_pressure_loss': None,
        'plateau_info': None,
        'plot_path': None,
        'error': None
    }
    
    try:
        # Process the data
        df_processed = convert_voltages_to_pressure(df, conversion_factor=5054.974227)
        
        # Extract flow rate from filename
        flow_rate = extract_flow_rate_from_filename(filename)
        flow_rate_mlmin = flow_rate * 60 * 1.0e6
        
        # Calculate viscosity using extracted flow rate
        df_processed = calculate_viscosity_hagen_poiseuille(df_processed,
                            length=0.45, radius=0.00125, flow_rate=flow_rate)
        
        results['df_processed'] = df_processed
        results['flow_rate'] = flow_rate
        results['flow_rate_mlmin'] = flow_rate_mlmin
        
        print(f"\nProcessing: {filename}")
        print(f"Extracted flow rate: {flow_rate_mlmin:.1f} mL/min ({flow_rate:.2e} m³/s)")
        print(df_processed.head())
        
        # Detect plateau and calculate average viscosity
        plateau_info = detect_plateau_viscosity(df_processed, viscosity_col='viscosity in mPa.s',
                                                window_size=10, std_threshold=0.1, min_plateau_size=5)
        
        results['plateau_info'] = plateau_info
        results['calculated_viscosity'] = plateau_info['average_viscosity']
        
        print(f"Plateau detected:")
        print(f"  Average Viscosity: {plateau_info['average_viscosity']:.2f} mPa.s")
        print(f"  Plateau Start Time: {plateau_info['plateau_start_time']:.2f} s")
        print(f"  Plateau End Time: {plateau_info['plateau_end_time']:.2f} s")
        print(f"  Number of Points: {plateau_info['num_points']}")
        print(f"  Standard Deviation: {plateau_info['std_dev']:.4f} mPa.s")
        
        # Calculate average pressure loss over the plateau region
        plateau_start_idx = plateau_info['plateau_start_idx']
        plateau_end_idx = plateau_info['plateau_end_idx']
        avg_pressure_loss = df_processed['p_diff in Pa'].iloc[plateau_start_idx:plateau_end_idx + 1].mean()
        results['avg_pressure_loss'] = avg_pressure_loss
        print(f"  Average Pressure Loss (over plateau): {avg_pressure_loss:.2f} Pa")
        
        # Extract true viscosity from filename and calculate error
        try:
            true_viscosity = extract_viscosity_from_filename(filename)
            results['true_viscosity'] = true_viscosity
            
            # Calculate error percentage
            error_pct = abs(plateau_info['average_viscosity'] - true_viscosity) / true_viscosity * 100
            results['viscosity_error_pct'] = error_pct
            
            print(f"Extracted true viscosity: {true_viscosity:.2f} mPa.s")
            print(f"Viscosity Error: {error_pct:.2f}%")
        except ValueError as e:
            print(f"Warning: {e}")
        
        # Plot the viscosity data with detected plateau
        plot_name = f"{filename[:-4]}_viscosity_plot.png"
        plot_viscosity_plateau(df_processed, plateau_info, filename, 
                              true_viscosity=results['true_viscosity'], save_path=plot_name)
        results['plot_path'] = plot_name
        
    except ValueError as e:
        results['error'] = str(e)
        print(f"Error processing {filename}: {e}")
    except Exception as e:
        results['error'] = str(e)
        print(f"Unexpected error processing {filename}: {e}")
    
    return results

def plot_error_vs_pressure_loss(all_results, save_path=None):
    """
    Plot viscosity error against average pressure loss for all measurements.
    
    Args:
        all_results (dict): Dictionary of results from process_measurement_file()
        save_path (str, optional): Path to save the figure. If None, displays the plot
    """
    errors = []
    pressures = []
    labels = []
    
    for filename, results in all_results.items():
        # Only include results that have both error and pressure loss data
        if (results['error'] is None and 
            results['viscosity_error_pct'] is not None and 
            results['avg_pressure_loss'] is not None):
            errors.append(results['viscosity_error_pct'])
            pressures.append(results['avg_pressure_loss'])
            labels.append(filename.replace('.csv', ''))
    
    if not errors:
        print("No valid data to plot error vs pressure loss")
        return
    
    plt.figure(figsize=(12, 7))
    
    # Create scatter plot
    scatter = plt.scatter(pressures, errors, s=100, alpha=0.6, c=range(len(errors)), 
                         cmap='viridis', edgecolors='black', linewidth=1.5)
    
    # Add labels for each point
    for i, label in enumerate(labels):
        plt.annotate(label, (pressures[i], errors[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.7)
    
    plt.xlabel('Average Pressure Loss (Pa)', fontsize=12)
    plt.ylabel('Viscosity Error (%)', fontsize=12)
    plt.title('Viscosity Error vs Average Pressure Loss', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nError vs Pressure Loss plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Print statistics
    print(f"\nError vs Pressure Loss Statistics:")
    print(f"  Number of measurements: {len(errors)}")
    print(f"  Average error: {np.mean(errors):.2f}%")
    print(f"  Min error: {np.min(errors):.2f}% at {pressures[np.argmin(errors)]:.2f} Pa")
    print(f"  Max error: {np.max(errors):.2f}% at {pressures[np.argmax(errors)]:.2f} Pa")
    print(f"  Pressure loss range: {np.min(pressures):.2f} - {np.max(pressures):.2f} Pa")

def main():
    folder_path = r'C:\Users\gener\OneDrive - Charité - '\
        r'Universitätsmedizin Berlin\Dokumente - Biofluid'\
            r'\Hemo-MT\Strömungskanal\Schlauch Viskositätsmessung\Ergebnisse'
    
    dataframes = read_csv_files(folder_path)
    
    # Process all files and store results
    all_results = {}
    for filename, df in dataframes.items():
        all_results[filename] = process_measurement_file(filename, df)
    
    # Summary of results
    print("\n" + "="*70)
    print("PROCESSING SUMMARY")
    print("="*70)
    
    for filename, results in all_results.items():
        if results['error'] is None:
            print(f"✓ {filename}: Success")
            print(f"  Calculated viscosity: {results['plateau_info']['average_viscosity']:.2f} mPa.s", end="")
            if results['true_viscosity'] is not None:
                print(f" | True viscosity: {results['true_viscosity']:.2f} mPa.s | Error: {results['viscosity_error_pct']:.2f}%")
            else:
                print()
        else:
            print(f"✗ {filename}: Failed - {results['error']}")
    
    # Plot error vs average pressure loss
    plot_error_vs_pressure_loss(all_results, save_path="error_vs_pressure_loss.png")
    
    return all_results

if __name__ == "__main__":
    main()
