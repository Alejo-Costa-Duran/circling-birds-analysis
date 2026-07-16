import polars as pl
import numpy as np

def compute_individual_spins(df_proc, fps, chi=1.0):
    """
    Computes the microscopic spin vector s_i for each individual bird.
    Approximates individual acceleration using a central difference scheme.
    
    Parameters:
    -----------
    df_proc : pl.DataFrame
        The curated Polars DataFrame from data_utils.
    fps : float
        The tracking frame rate (Hz).
    chi : float, optional
        The behavioral moment of inertia. Defaults to 1.0 (kinematic normalization).
        
    Returns:
    --------
    pl.DataFrame
        DataFrame with added individual spin components ('sx', 'sy', 'sz') 
        and velocity squared ('v_sq').
    """
    dt = 1.0 / fps
    
    # 1. Sort sequentially by bird and time to ensure differences align
    df_sorted = df_proc.sort(['bird_id', 't'])
    
    # 2. Compute individual acceleration (ax, ay, az) via central differences per bird
    df_accel = (
        df_sorted
        .with_columns([
            ((pl.col('vx').shift(-1) - pl.col('vx').shift(1)) / (2 * dt)).over('bird_id').alias('ax'),
            ((pl.col('vy').shift(-1) - pl.col('vy').shift(1)) / (2 * dt)).over('bird_id').alias('ay'),
            ((pl.col('vz').shift(-1) - pl.col('vz').shift(1)) / (2 * dt)).over('bird_id').alias('az'),
        ])
        # Drop boundary frames for birds where shifts go out of bounds
        .drop_nulls(subset=['ax', 'ay', 'az'])
    )
    
    # 3. Compute speed squared: v_sq = vx^2 + vy^2 + vz^2
    df_accel = df_accel.with_columns([
        (pl.col('vx')**2 + pl.col('vy')**2 + pl.col('vz')**2).alias('v_sq')
    ])
    
    # 4. Calculate Cross Product: s_i = chi * (v_i x a_i) / |v_i|^2
    df_spin = df_accel.with_columns([
        (chi * (pl.col('vy') * pl.col('az') - pl.col('vz') * pl.col('ay')) / pl.col('v_sq')).alias('sx'),
        (chi * (pl.col('vz') * pl.col('ax') - pl.col('vx') * pl.col('az')) / pl.col('v_sq')).alias('sy'),
        (chi * (pl.col('vx') * pl.col('ay') - pl.col('vy') * pl.col('ax')) / pl.col('v_sq')).alias('sz'),
    ])
    
    return df_spin

def compute_flock_spin(df_spin):
    """
    Aggregates individual spins to track the total collective flock spin over time.
    Also calculates individual spin fluctuations: ds = s_i - S(t).
    
    Parameters:
    -----------
    df_spin : pl.DataFrame
        The DataFrame outputted by `compute_individual_spins`.
        
    Returns:
    --------
    df_with_fluctuations : pl.DataFrame
        The input DataFrame appended with flock spin baseline columns ('flock_sx', etc.)
        and individual fluctuation columns ('dsx', 'dsy', 'dsz') ready for correlation analysis.
    df_flock_timeline : pl.DataFrame
        A separate summary DataFrame indexed uniquely by time 't', containing the collective
        averages and bird counts for tracking/plotting timelines.
    """
    # 1. Compute collective baseline averages per frame
    flock_timeline = (
        df_spin
        .group_by('t')
        .agg([
            pl.col('sx').mean().alias('flock_sx'),
            pl.col('sy').mean().alias('flock_sy'),
            pl.col('sz').mean().alias('flock_sz'),
            pl.col('bird_id').count().alias('active_birds')
        ])
        .sort('t')
    )
    
    # 2. Join the collective averages back to the individual long-form DataFrame
    df_joined = df_spin.join(flock_timeline, on='t', how='left')
    
    # 3. Compute individual spin fluctuations around the collective baseline
    df_with_fluctuations = df_joined.with_columns([
        (pl.col('sx') - pl.col('flock_sx')).alias('dsx'),
        (pl.col('sy') - pl.col('flock_sy')).alias('dsy'),
        (pl.col('sz') - pl.col('flock_sz')).alias('dsz'),
    ])
    
    return df_with_fluctuations, flock_timeline