import numpy as np
import polars as pl

def find_stable_time_window(flock_timeline, mode='birds', min_birds=20, max_birds_std=2.0, max_spin_std=1.0, consecutive_frames_min=150):
    """
    Identifies the start and end frame ('t') for the longest contiguous window.
    Safely handles rolling metrics to prevent inf/nan from corrupting window selection.
    """
    t_array = flock_timeline['t'].to_numpy()
    birds_array = flock_timeline['active_birds'].to_numpy()
    
    # 1. Evaluate Bird Count Conditions
    birds_min_pass = birds_array >= min_birds
    
    # Handle the rolling std calculation safely by casting nulls and inf values to 0
    timeline_df = flock_timeline.with_columns([
        pl.col('active_birds')
        .rolling_std(window_size=15, center=True)
        .fill_null(0)
        .fill_nan(0)
        .alias('birds_rolling_std')
    ]).with_columns([
        pl.when(pl.col('birds_rolling_std').is_infinite())
        .then(0.0)
        .otherwise(pl.col('birds_rolling_std'))
        .alias('birds_rolling_std')
    ])
    
    birds_std_array = timeline_df['birds_rolling_std'].to_numpy()
    birds_volatility_pass = birds_std_array <= max_birds_std
    
    # Combine absolute threshold and rolling standard deviation stability pass
    birds_pass = birds_min_pass & birds_volatility_pass
    
    # 2. Evaluate Spin Criteria or combine them depending on mode config
    if mode in ['spin', 'both']:
        timeline_df = timeline_df.with_columns([
            pl.col('flock_sz').rolling_std(window_size=15, center=True).fill_null(0).fill_nan(0).alias('spin_rolling_std')
        ]).with_columns([
            pl.when(pl.col('spin_rolling_std').is_infinite())
            .then(0.0)
            .otherwise(pl.col('spin_rolling_std'))
            .alias('spin_rolling_std')
        ])
        spin_std_array = timeline_df['spin_rolling_std'].to_numpy()
        spin_pass = spin_std_array <= max_spin_std
        
        if mode == 'spin':
            is_stable = spin_pass
        else:
            is_stable = birds_pass & spin_pass
    else:
        # Defaults to 'birds' mode
        is_stable = birds_pass

    # 3. Scan the boolean sequence for the longest contiguous segment
    longest_streak = 0
    current_streak = 0
    best_start_idx = None
    current_start_idx = None
    
    for idx, stable in enumerate(is_stable):
        if stable:
            if current_streak == 0:
                current_start_idx = idx
            current_streak += 1
            if current_streak > longest_streak:
                longest_streak = current_streak
                best_start_idx = current_start_idx
        else:
            current_streak = 0
            
    if longest_streak < consecutive_frames_min or best_start_idx is None:
        print(f"[Warning] No window found matching '{mode}' criteria for {consecutive_frames_min} consecutive frames.")
        return None, None
        
    best_end_idx = best_start_idx + longest_streak - 1
    
    t_start = int(t_array[best_start_idx])
    t_end = int(t_array[best_end_idx])
    
    print(f"[Window Utils] Optimal window found using mode='{mode}':")
    print(f"  -> Frames: {t_start} to {t_end} ({longest_streak} frames | ~{longest_streak/29.97:.2f} seconds)")
    print(f"  -> Bird count range in window: {birds_array[best_start_idx:best_end_idx].min()} to {birds_array[best_start_idx:best_end_idx].max()}\")")
    
    return t_start, t_end

def filter_dataframe_by_window(df, t_start, t_end):
    """
    Slices the individual long-form tracking dataframe down to the selected window bounds.
    """
    return df.filter(pl.col('t').is_between(t_start, t_end))