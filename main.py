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

def calculate_wall_shear_stress_apparent_shear_rate_and_apparent_viscosity(df, radius, length, flow_rate):
    """
    Calculate (real for Newtonian and apparent for non-Newtonian) wall shear stress using (r * ΔP) / (2 * L),
    the shear rate using (4 * Q / (π * r^3)),
    and the (real/apparent) viscosity using (τ_w / γ̇').
    
    Args:
        df (pd.DataFrame): DataFrame with a column 'p_diff in Pa' representing pressure difference
        radius (float): Radius of the tube (r) in meters
        length (float): Length of the tube (L) in meters
        flow_rate (float): Flow rate (Q) in m^3/s
    
    Returns:
        pd.DataFrame: DataFrame with additional columns 'wall_shear_stress in Pa', 'wall_shear_rate in 1/s',
        'apparent_viscosity in Pa.s' and 'apparent_viscosity in mPa.s'
    """
    r = radius  # Radius in meters
    L = length  # Length in meters
    Q = flow_rate  # Flow rate in m^3/s

    df['wall_shear_stress in Pa'] = (df['p_diff in Pa'] * r) / (2 * L)
    df['wall_shear_rate in 1/s'] = 4 * Q / (np.pi * r**3)
    df['apparent_viscosity in Pa.s'] = df['wall_shear_stress in Pa'] / df['wall_shear_rate in 1/s']
    df['apparent_viscosity in mPa.s'] = df['apparent_viscosity in Pa.s'] * 1000  # Convert to mPa.s

    return df


def calculate_rabinowitch_true_viscosity(flow_rates, wall_shear_stresses, radius):
    """
    Calculate true wall shear rate and true viscosity for non-Newtonian fluids using the Rabinowitch equation.

    Args:
        flow_rates (array-like): Flow rates Q in m^3/s for each measurement point.
        wall_shear_stresses (array-like): Wall shear stresses tau_w in Pa for each measurement point.
        radius (float): Tube radius in meters.

    Returns:
        dict: Dictionary containing:
            - 'flow_rate': Flow rates in original input order (m^3/s)
            - 'wall_shear_stress': Wall shear stresses in original input order (Pa)
            - 'dlogQ_dlogtau': Numerical derivative d(log Q) / d(log tau) in original order
            - 'wall_shear_rate_true': True wall shear rates gamma_w in original order (1/s)
            - 'true_viscosity': True viscosity eta in original order (Pa.s)
    """
    Q = np.asarray(flow_rates, dtype=float)
    tau_w = np.asarray(wall_shear_stresses, dtype=float)

    if Q.shape != tau_w.shape:
        raise ValueError('flow_rates and wall_shear_stresses must have the same shape')
    if np.any(Q <= 0) or np.any(tau_w <= 0):
        raise ValueError('flow_rates and wall_shear_stresses must contain positive values')

    sort_idx = np.argsort(tau_w)
    inv_idx = np.empty_like(sort_idx)
    inv_idx[sort_idx] = np.arange(len(sort_idx))

    tau_w_sorted = tau_w[sort_idx]
    Q_sorted = Q[sort_idx]

    log_tau = np.log(tau_w_sorted)
    log_Q = np.log(Q_sorted)

    dlogQ_dlogtau_sorted = np.gradient(log_Q, log_tau)
    print(f"Calculated d(log Q) / d(log tau) for sorted data: {dlogQ_dlogtau_sorted}")
    wall_shear_rate_true_sorted = (Q_sorted / (np.pi * radius**3)) * (3.0 + dlogQ_dlogtau_sorted)
    true_viscosity_sorted = tau_w_sorted / wall_shear_rate_true_sorted

    return {
        'flow_rate': Q[inv_idx],
        'wall_shear_stress': tau_w[inv_idx],
        'dlogQ_dlogtau': dlogQ_dlogtau_sorted[inv_idx],
        'wall_shear_rate_true': wall_shear_rate_true_sorted[inv_idx],
        'true_viscosity': true_viscosity_sorted[inv_idx],
    }


def calculate_rabinowitch_true_viscosity_with_bounds(flow_rates, wall_shear_stresses, wall_shear_stress_errors, radius):
    """
    Calculate true viscosity and bounds using Rabinowitch equation, given wall shear stress errors.

    Args:
        flow_rates (array-like): Flow rates Q in m^3/s.
        wall_shear_stresses (array-like): Wall shear stresses tau_w in Pa.
        wall_shear_stress_errors (array-like): Uncertainties in wall shear stress in Pa.
        radius (float): Tube radius in meters.

    Returns:
        dict: Same fields as calculate_rabinowitch_true_viscosity plus
              'true_viscosity_low' and 'true_viscosity_high'.
    """
    Q = np.asarray(flow_rates, dtype=float)
    tau_w = np.asarray(wall_shear_stresses, dtype=float)
    tau_err = np.asarray(wall_shear_stress_errors, dtype=float)

    if Q.shape != tau_w.shape or Q.shape != tau_err.shape:
        raise ValueError('flow_rates, wall_shear_stresses, and wall_shear_stress_errors must have the same shape')
    if np.any(Q <= 0) or np.any(tau_w <= 0):
        raise ValueError('flow_rates and wall_shear_stresses must contain positive values')
    if np.any(tau_err < 0):
        raise ValueError('wall_shear_stress_errors must be non-negative')

    base = calculate_rabinowitch_true_viscosity(Q, tau_w, radius)
    tau_w_low = np.maximum(tau_w - tau_err, 1e-12)
    tau_w_high = tau_w + tau_err
    low = calculate_rabinowitch_true_viscosity(Q, tau_w_low, radius)
    high = calculate_rabinowitch_true_viscosity(Q, tau_w_high, radius)

    base['true_viscosity_low'] = low['true_viscosity']
    base['true_viscosity_high'] = high['true_viscosity']
    return base


def calculate_rabinowitch_true_viscosity_from_results(all_results, radius, length):
    """
    Compute true viscosity via the Rabinowitch equation from combined processed datasets.

    Args:
        all_results (dict): Dictionary of processed measurement results.
        radius (float): Tube radius in meters.
        length (float): Tube length in meters.
    Returns:
        pd.DataFrame: DataFrame with columns ['filename', 'flow_rate', 'wall_shear_stress',
                      'wall_shear_stress_error', 'dlogQ_dlogtau', 'wall_shear_rate_true',
                      'true_viscosity', 'true_viscosity_low', 'true_viscosity_high']
    """
    records = []
    for filename, results in all_results.items():
        if results['error'] is None and results.get('plateau_info') is not None:
            plateau = results['plateau_info']
            df_processed = results['df_processed']
            start = plateau['plateau_start_idx']
            end = plateau['plateau_end_idx'] + 1
            tau_w_mean = df_processed['wall_shear_stress in Pa'].iloc[start:end].mean()
            pressure_error_pa = results.get('plateau_pressure_uncertainty_pa', 0.0)
            delta_tau_w = pressure_error_pa * radius / (2.0 * length)
            records.append({
                'filename': filename,
                'flow_rate': results['flow_rate'],
                'wall_shear_stress': tau_w_mean,
                'wall_shear_stress_error': delta_tau_w,
            })

    combined_df = pd.DataFrame(records)
    if combined_df.empty:
        raise ValueError('No valid plateau results available for Rabinowitch calculation')

    rabinowitch = calculate_rabinowitch_true_viscosity_with_bounds(
        combined_df['flow_rate'].values,
        combined_df['wall_shear_stress'].values,
        combined_df['wall_shear_stress_error'].values,
        radius
    )

    combined_df['dlogQ_dlogtau'] = rabinowitch['dlogQ_dlogtau']
    combined_df['wall_shear_rate_true'] = rabinowitch['wall_shear_rate_true']
    combined_df['true_viscosity'] = rabinowitch['true_viscosity']
    combined_df['true_viscosity_low'] = rabinowitch['true_viscosity_low']
    combined_df['true_viscosity_high'] = rabinowitch['true_viscosity_high']

    return combined_df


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

def plot_pressure_plateau(df, plateau_info, filename, save_path=None):
    """
    Plot both pressure data (p1 and p2) with detected plateau highlighted.
    
    Args:
        df (pd.DataFrame): DataFrame with pressure data and time column
        plateau_info (dict): Dictionary from detect_plateau_viscosity() containing plateau info
        filename (str): Filename for the plot title
        save_path (str, optional): Path to save the figure. If None, displays the plot
    """
    plt.figure(figsize=(12, 6))
    
    # Plot both pressure data
    plt.plot(df['time_s'], df['p1 in Pa'], 'b-', linewidth=1.5, label='Pressure 1 (p1)')
    plt.plot(df['time_s'], df['p2 in Pa'], 'r-', linewidth=1.5, label='Pressure 2 (p2)')
    
    # Highlight plateau region with shaded area
    plateau_start_time = plateau_info['plateau_start_time']
    plateau_end_time = plateau_info['plateau_end_time']
    plt.axvspan(plateau_start_time, plateau_end_time, alpha=0.2, color='green', label='Plateau region')
    
    # Add vertical lines at plateau boundaries
    plt.axvline(x=plateau_start_time, color='orange', linestyle=':', alpha=0.7)
    plt.axvline(x=plateau_end_time, color='orange', linestyle=':', alpha=0.7)
    
    plt.xlabel('Time (s)', fontsize=11)
    plt.ylabel('Pressure (Pa)', fontsize=11)
    plt.title(f'Pressure Data (p1 and p2) with Detected Plateau - {filename}', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Pressure plot saved to {save_path}")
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
        df_processed = calculate_viscosity_hagen_poiseuille(
            df_processed, length=0.45, radius=0.001, flow_rate=flow_rate)
        
        # Calculate wall shear stress and apparent shear rate
        df_processed = calculate_wall_shear_stress_apparent_shear_rate_and_apparent_viscosity(
            df_processed, length=0.45, radius=0.001, flow_rate=flow_rate)
        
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
        plateau_df = df_processed['p_diff in Pa'].iloc[plateau_start_idx:plateau_end_idx + 1]
        avg_pressure_loss = plateau_df.mean()
        results['avg_pressure_loss'] = avg_pressure_loss
        print(f"  Average Pressure Loss (over plateau): {avg_pressure_loss:.2f} Pa")

        # Estimate pressure uncertainty from two independent sensors with ±500 Pa uncertainty
        pressure_diff_uncertainty = np.sqrt(500.0**2 + 500.0**2)
        results['plateau_pressure_uncertainty_pa'] = pressure_diff_uncertainty

        # Relative error propagation from pressure difference to viscosity using Hagen-Poiseuille
        if avg_pressure_loss > 0:
            viscosity_error_rel = pressure_diff_uncertainty / avg_pressure_loss
        else:
            viscosity_error_rel = np.nan
        results['viscosity_error_rel'] = viscosity_error_rel
        results['viscosity_error_mPa_s'] = viscosity_error_rel * plateau_info['average_viscosity']
        print(f"  Pressure uncertainty (plateau mean): {pressure_diff_uncertainty:.2f} Pa")
        print(f"  Relative viscosity error: {viscosity_error_rel * 100:.2f}%")
        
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
        os.makedirs("plots/viscosity", exist_ok=True)
        plot_name = f"plots/viscosity/{filename[:-4]}_viscosity_plot.png"
        plot_viscosity_plateau(df_processed, plateau_info, filename, 
                              true_viscosity=results['true_viscosity'], save_path=plot_name)
        results['plot_path'] = plot_name
        
        # Plot the pressure data with detected plateau for debugging
        os.makedirs("plots/pressure", exist_ok=True)
        pressure_plot_name = f"plots/pressure/{filename[:-4]}_pressure_plot.png"
        plot_pressure_plateau(df_processed, plateau_info, filename, save_path=pressure_plot_name)
        
    except ValueError as e:
        results['error'] = str(e)
        print(f"Error processing {filename}: {e}")
    except Exception as e:
        results['error'] = str(e)
        print(f"Unexpected error processing {filename}: {e}")
    
    return results

def plot_apparent_viscosity_vs_wall_shear_rate(all_results, save_path=None):
    """
    Plot apparent viscosity over apparent wall shear rate for plateau regions only.

    Args:
        all_results (dict): Dictionary of results from process_measurement_file()
        save_path (str, optional): Path to save the figure. If None, displays the plot
    """
    valid_data = []
    for filename, results in all_results.items():
        if (results['error'] is None and results['df_processed'] is not None and
                results['plateau_info'] is not None):
            df = results['df_processed']
            plateau_info = results['plateau_info']
            start_idx = plateau_info['plateau_start_idx']
            end_idx = plateau_info['plateau_end_idx']
            plateau_df = df.iloc[start_idx:end_idx + 1]

            if {'wall_shear_rate in 1/s', 'apparent_viscosity in mPa.s'}.issubset(plateau_df.columns):
                # Apparent shear rate should be constant over the plateau, so we take the first value
                shear_rate = plateau_df['wall_shear_rate in 1/s'].iloc[0]
                viscosity = plateau_df['apparent_viscosity in mPa.s']
                yerr = results.get('viscosity_error_mPa_s', None)
                if len(viscosity) > 0:
                    valid_data.append((filename, shear_rate, viscosity, yerr))

    if not valid_data:
        print("No valid plateau data to plot apparent viscosity vs wall shear rate")
        return

    plt.figure(figsize=(12, 7))
    for filename, shear_rate, viscosity, yerr in valid_data:
        label = filename.replace('.csv', '')
        plt.scatter([shear_rate] * len(viscosity), viscosity,
                    alpha=0.5, s=20, label=label)
        plt.plot([shear_rate, shear_rate], [viscosity.min(), viscosity.max()],
                 alpha=0.3, linewidth=1)
        plt.errorbar(shear_rate, viscosity.mean(), yerr=yerr, fmt='x', color='black',
                     capsize=5, capthick=1.5, markersize=8)

    plt.xlabel('Apparent Wall Shear Rate (1/s)', fontsize=12)
    plt.ylabel('Apparent Viscosity (mPa.s)', fontsize=12)
    plt.title('Plateau Apparent Viscosity vs Apparent Wall Shear Rate', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nApparent viscosity vs wall shear rate plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_rabinowitch_true_viscosity(all_results, radius, length,save_path=None):
    """
    Plot true viscosity over true wall shear rate using the Rabinowitch equation.

    Args:
        all_results (dict): Dictionary of processed measurement results.
        radius (float): Tube radius in meters used for the Rabinowitch calculation.
        length (float): Tube length in meters used for the Rabinowitch calculation.
        save_path (str, optional): Path to save the figure. If None, displays the plot.
    """
    combined_df = calculate_rabinowitch_true_viscosity_from_results(all_results, radius, length)
    if combined_df.empty:
        print("No valid data to plot Rabinowitch true viscosity")
        return

    plt.figure(figsize=(12, 7))
    x = combined_df['wall_shear_rate_true']
    y = combined_df['true_viscosity'] * 1000
    y_lower = (combined_df['true_viscosity'] - combined_df['true_viscosity_low']) * 1000
    y_upper = (combined_df['true_viscosity_high'] - combined_df['true_viscosity']) * 1000
    yerr = np.vstack([y_lower, y_upper])

    plt.errorbar(x, y, yerr=yerr, fmt='o-', color='tab:blue', linewidth=2,
                 markersize=8, capsize=5, capthick=1.5, label='True viscosity')

    # for idx, filename in enumerate(combined_df['filename']):
    #     plt.annotate(filename.replace('.csv', ''),
    #                  (combined_df['wall_shear_rate_true'].iloc[idx], combined_df['true_viscosity'].iloc[idx]),
    #                  xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.8)

    plt.xlabel('True Wall Shear Rate (1/s)', fontsize=12)
    plt.ylabel('True Viscosity (mPa.s)', fontsize=12)
    plt.title('Rabinowitch True Viscosity vs True Wall Shear Rate', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Rabinowitch true viscosity plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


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
    # folder_path = r'C:\Users\gener\OneDrive - Charité - '\
    #    r'Universitätsmedizin Berlin\Dokumente - Biofluid'\
    #        r'\Hemo-MT\Strömungskanal\Schlauch Viskositätsmessung\Ergebnisse'
    
    folder_path = r'E:/Arbeit/Ergebnisse'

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
    os.makedirs("plots", exist_ok=True)
    plot_error_vs_pressure_loss(all_results, save_path="plots/error_vs_pressure_loss.png")

    # Plot apparent viscosity vs wall shear rate for all processed measurements
    plot_apparent_viscosity_vs_wall_shear_rate(
        all_results,
        save_path="plots/apparent_viscosity_vs_wall_shear_rate.png"
    )

    # Plot Rabinowitch true viscosity vs true wall shear rate
    plot_rabinowitch_true_viscosity(
        all_results,
        radius=0.001,
        length=0.45,
        save_path="plots/rabinowitch_true_viscosity_vs_wall_shear_rate.png"
    )

    return all_results

if __name__ == "__main__":
    main()
