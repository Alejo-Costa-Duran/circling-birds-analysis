import numpy as np
import polars as pl
import matplotlib.pyplot as plt

# Import your custom modules
from data_utils import FlockDatasetLoader
from ism_utils import compute_individual_spins, compute_flock_spin
from window_utils import find_stable_time_window, filter_dataframe_by_window
from correlation_utils import (
    compute_C_k_lag, 
    compute_C_planar_analytical, 
    compute_C_spherical_analytical, 
    compute_spectrum
)

# =====================================================================
# DEFAULT CONFIGURATION (Used if no config argument is provided)
# =====================================================================
DEFAULT_CONFIGURATION = {
    # 1. Dataset Selection
    "file_type": "mat",               
    "file_path": "chimney_swift_flock_landing_trajectory_datcaset.mat",
    "bird_filter_key": None,          # Set to 'entryBirds' or None if evaluating full tracking
    
    # 2. Stable Window Selection Settings
    "window_mode": "birds",           # Choose: 'birds' (count/volatility), 'spin', or 'both'
    "min_birds": 25,                  # Minimum absolute number of birds required
    "max_birds_std": 3.0,             # Max allowed rolling std of bird count (population volatility)
    "min_window_seconds": 2.0,        # Minimum duration of the stable window (seconds)
    
    # 3. Correlation Vector Analytics Configuration
    "analysis_target": "spin",        # Vector component to test: 'velocity' or 'spin'
    "k_magnitudes": [0.25],              # Inverse space scale wavenumber parameter (|k|)
    "max_lag_seconds": 1.5,           # Maximum time lag to calculate (seconds)
    
    # 4. Technical Configuration
    "translate_to_origin": True
}

def run_pipeline(config=None):
    """
    Executes the Inertial Spin Model correlation pipeline.
    Accepts an optional runtime configuration dictionary for dynamic notebook execution.
    """
    # Merge custom user adjustments dynamically into the core configuration
    current_config = DEFAULT_CONFIGURATION.copy()
    if config is not None:
        current_config.update(config)

    print("=" * 92)
    print("      INERTIAL SPIN MODEL & CORRELATION PIPELINE FLIGHT")
    print("=" * 92)

    # --- Initialize Data Engine ---
    loader = FlockDatasetLoader()
    
    # 1. Load pristine raw dataframe using your working Pandas parser wrapper
    df_raw, fps = loader.load_mat_dataset(
        file_path=current_config["file_path"],
        bird_filter_key=current_config["bird_filter_key"],
        translate_to_origin=current_config["translate_to_origin"]
    )
    print(f"[Pipeline] Data loaded successfully. Initial entries: {len(df_raw)} | Sample Rate: {fps} Hz")

    # 2. Compute the TRUE, unpurged flock timeline directly from df_raw to maintain high bird counts
    print("[Pipeline] Reconstructing true flock population profile timeline...")
    flock_timeline = (
        df_raw
        .group_by('t')
        .agg([
            pl.col('bird_id').count().alias('active_birds')
        ])
        .sort('t')
    )
    
    # If window mode evaluates spin parameters, mock a baseline column so find_stable_time_window doesn't crash
    if current_config["window_mode"] in ["spin", "both"]:
        flock_timeline = flock_timeline.with_columns(pl.lit(0.0).alias('flock_sz'))

    # 3. Locate your optimal stable window using the real bird counts
    print(f"[Pipeline] Scanning for stable window using mode='{current_config['window_mode']}'...")
    t_start, t_end = find_stable_time_window(
        flock_timeline,
        mode=current_config["window_mode"],
        min_birds=current_config["min_birds"],
        max_birds_std=current_config["max_birds_std"],
        consecutive_frames_min=int(current_config["min_window_seconds"] * fps)
    )

    if t_start is None or t_end is None:
        raise ValueError("Pipeline execution halted: No stable frame window met configuration filters.")

    # 4. Slice your pristine dataframe down to the window FIRST
    print(f"[Pipeline] Isolating trajectory records to stable window frames [{t_start} - {t_end}]...")
    df_window = filter_dataframe_by_window(df_raw, t_start, t_end)

    # 5. Compute microscopic kinematics and spin fields inside the isolated stable bounds
    print("[Pipeline] Computing individual spins and collective baselines inside stable window...")
    df_spin = compute_individual_spins(df_window, fps)
    df_with_fluctuations, window_timeline = compute_flock_spin(df_spin)

    # --- Determine Variable Context to Feed Spatiotemporal Correlations ---
    if current_config["analysis_target"] == 'velocity':
        df_analysis = df_window.select([
            't', 'bird_id', 'x', 'y', 'z', 'vx', 'vy', 'vz'
        ])
    else:
        df_analysis = df_with_fluctuations.select([
            't', 'bird_id', 'x', 'y', 'z',
            pl.col('dsx').alias('vx'),
            pl.col('dsy').alias('vy'),
            pl.col('dsz').alias('vz')
        ])

    # 6. Compute Spatiotemporal Correlations over Time Lags
    max_lag_frames = int(current_config["max_lag_seconds"] * fps)
    lag_frames_range = np.arange(0, max_lag_frames + 1)
    lag_times = lag_frames_range / fps
    k_magnitudes = current_config["k_magnitudes"]

    print(f"[Pipeline] Executing space-time correlation tracking loop across {max_lag_frames} frames...")
    
    # 1. Initialize data structures to collect results for all k values
    results = {k: {} for k in k_magnitudes}

    for k_mag in k_magnitudes:
        C_planar = np.zeros(len(lag_frames_range), dtype=complex)
        C_spherical = np.zeros(len(lag_frames_range), dtype=complex)
        C_axial = np.zeros(len(lag_frames_range), dtype=complex)
        for idx, lag in enumerate(lag_frames_range):
            C_planar[idx] = compute_C_planar_analytical(df_analysis, k_mag, lag)
            C_spherical[idx] = compute_C_spherical_analytical(df_analysis, k_mag, lag)
            C_axial[idx] = compute_C_k_lag(df_analysis, [0.0, 0.0, k_mag], lag)
        C_planar = np.array(C_planar)/C_planar[0]
        C_spherical =np.array(C_spherical)/C_spherical[0]
        C_axial = np.array(C_axial)/C_axial[0]
        # Transform to frequency domain
        w_planar, c_omega_planar = compute_spectrum(C_planar, fps)
        w_spher, c_omega_spher = compute_spectrum(C_spherical, fps)
        w_axial, c_omega_axial = compute_spectrum(C_axial, fps)
        
        # Save calculations for plotting
        results[k_mag] = {
            "C_planar": C_planar.real, "w_planar": w_planar, "c_omega_planar": np.abs(c_omega_planar),
            "C_spher": C_spherical.real, "w_spher": w_spher, "c_omega_spher": np.abs(c_omega_spher),
            "C_axial": C_axial.real, "w_axial": w_axial, "c_omega_axial": np.abs(c_omega_axial)
        }
        print(f"Finished with k {k_mag}")
        # Compute trajectories
        

    # 2. Setup plotting metadata and color maps
    target_str = current_config['analysis_target'].upper()
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(k_magnitudes)))

    # Definition structure for generating 6 individual figures
    plot_definitions = [
        {"key_x": "lag_times", "key_y": "C_planar", "is_time": True, "title": f"Planar Space-Time Decay $C_{{planar}}(k,t)$ \\n({target_str})", "ylabel": "$C(k, \\Delta t)$", "xlabel": "Time Lag $\\Delta t$ (Seconds)"},
        {"key_x": "w_planar", "key_y": "c_omega_planar", "is_time": False, "title": f"Planar Dynamic Power Spectrum $c_{{planar}}(k,\\omega)$", "ylabel": "$|C(k, \\omega)|$", "xlabel": "Frequency $\\omega$ (Hz)"},
        
        {"key_x": "lag_times", "key_y": "C_spher", "is_time": True, "title": f"Spherical Isotropic Decay $C_{{{{\\rm spher}}}}(k,t)$ \\n({target_str})", "ylabel": "$C(k, \\Delta t)$", "xlabel": "Time Lag $\\Delta t$ (Seconds)"},
        {"key_x": "w_spher", "key_y": "c_omega_spher", "is_time": False, "title": f"Spherical Dynamic Power Spectrum $c_{{{{\\rm spher}}}}(k,\\omega)$", "ylabel": "$|C(k, \\omega)|$", "xlabel": "Frequency $\\omega$ (Hz)"},
        
        {"key_x": "lag_times", "key_y": "C_axial", "is_time": True, "title": f"Axial Longitudinal Decay $C_z(k,t)$ \\n({target_str})", "ylabel": "$C(k, \\Delta t)$", "xlabel": "Time Lag $\\Delta t$ (Seconds)"},
        {"key_x": "w_axial", "key_y": "c_omega_axial", "is_time": False, "title": f"Axial Dynamic Power Spectrum $c_z(k,\\omega)$", "ylabel": "$|C(k, \\omega)|$", "xlabel": "Frequency $\\omega$ (Hz)"}
    ]

    # 3. Generate the 6 distinct figures sequentially
    print("[Pipeline] Launching 6 independent analysis figures...")
    for fig_idx, pdef in enumerate(plot_definitions):
        plt.figure(fig_idx + 1, figsize=(8, 5))
        
        # Overlay each k magnitude line onto this specific figure context
        for k_idx, k_mag in enumerate(k_magnitudes):
            x_data = lag_times if pdef["is_time"] else results[k_mag][pdef["key_x"]]
            y_data = results[k_mag][pdef["key_y"]]
            
            plt.plot(x_data, y_data, color=colors[k_idx], label=f"$k = {k_mag:.2f}$", linewidth=2)
            
        if pdef["is_time"]:
            plt.axhline(0, color='black', linestyle=':', alpha=0.4)
            
        plt.title(pdef["title"])
        plt.xlabel(pdef["xlabel"])
        plt.ylabel(pdef["ylabel"])
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')
        plt.tight_layout()

    plt.show()
    print("[Pipeline] Process complete. All 6 dynamic figure windows loaded successfully.")