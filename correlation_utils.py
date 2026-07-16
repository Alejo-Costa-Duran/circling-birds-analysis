import numpy as np
import polars as pl
import scipy.fft as fft
from scipy.special import j0

def compute_C_k_lag(df_proc, k_vector, lag_frames):
    """
    Computes C(k, t) for a specific k-vector at a specific time lag.
    """
    k_vec = np.array(k_vector, dtype=np.float64)
    frames_dict = df_proc.partition_by('t', as_dict=True)
    unique_t0 = sorted([int(k) if hasattr(k, 'item') else int(k[0]) for k in frames_dict.keys()])
    
    correlations = []
    for t0 in unique_t0:
        t_target = t0 + lag_frames
        
        # Look up using tuples to match Polars dict key format
        key_t0 = (t0,)
        key_target = (t_target,)
        
        if key_t0 not in frames_dict or key_target not in frames_dict: 
            continue
            
        df_t0, df_tt = frames_dict[key_t0], frames_dict[key_target]
        if len(df_t0) < 2 or len(df_tt) < 2: continue
            
        r_t0 = df_t0.select(['x', 'y', 'z']).to_numpy()
        r_tt = df_tt.select(['x', 'y', 'z']).to_numpy()
        dv_t0 = df_t0.select(['vx', 'vy', 'vz']).to_numpy()
        dv_tt = df_tt.select(['vx', 'vy', 'vz']).to_numpy()
        
        r_ij = r_t0[:, np.newaxis, :] - r_tt[np.newaxis, :, :]
        k_dot_r = np.tensordot(r_ij, k_vec, axes=([2], [0]))
        
        dv_dot = np.dot(dv_t0, dv_tt.T)
        total_sum = np.sum(dv_dot * np.exp(-1j * k_dot_r))
        correlations.append(total_sum / len(df_t0))
            
    return np.mean(correlations) if correlations else 0.0

def compute_C_planar_analytical(df_proc, k_planar, lag_frames):
    """
    Computes planar-averaged correlation using the analytical Bessel function J0,
    integrating over all continuous wavevector directions [k*cos(theta), k*sin(theta), 0].
    """
    k = float(k_planar)
    frames_dict = df_proc.partition_by('t', as_dict=True)
    unique_t0 = sorted([int(k) if hasattr(k, 'item') else int(k[0]) for k in frames_dict.keys()])
    
    correlations = []
    for t0 in unique_t0:
        t_target = t0 + lag_frames
        
        key_t0 = (t0,)
        key_target = (t_target,)
        
        if key_t0 not in frames_dict or key_target not in frames_dict: 
            continue
            
        df_t0, df_tt = frames_dict[key_t0], frames_dict[key_target]
        if len(df_t0) < 2 or len(df_tt) < 2: continue
        
        # 2. Distance matrix in the XY planar projection: r_ij_planar
        r_ij_planar = np.sqrt(
            (df_t0.select('x').to_numpy()[:, None] - df_tt.select('x').to_numpy().T)**2 +
            (df_t0.select('y').to_numpy()[:, None] - df_tt.select('y').to_numpy().T)**2
        )
        
        # 3. Planar velocity components dot product (vx, vy)
        # Note: Swap back to ['vx','vy','vz'] if you need the full 3D field correlation
        dv_dot_planar = np.dot(df_t0.select(['vx','vy']).to_numpy(), 
                               df_tt.select(['vx','vy']).to_numpy().T)
        
        # J0(k * r_ij) is the analytical result of the continuous angular integration
        correlations.append(np.sum(dv_dot_planar * j0(k * r_ij_planar)) / len(df_t0))
        
    return np.mean(correlations) if correlations else 0.0

def compute_C_spherical_analytical(df_proc, k_magnitude, lag_frames):
    """
    Computes isotropic, spherically-averaged correlation using the analytical 
    sinc weighting function sin(k*rij) / (k*rij).
    """
    k = float(k_magnitude)
    frames_dict = df_proc.partition_by('t', as_dict=True)
    unique_t0 = sorted([int(k) if hasattr(k, 'item') else int(k[0]) for k in frames_dict.keys()])
    
    correlations = []
    for t0 in unique_t0:
        t_target = t0 + lag_frames
        
        # Look up using tuples to match Polars dict key format
        key_t0 = (t0,)
        key_target = (t_target,)
        
        if key_t0 not in frames_dict or key_target not in frames_dict: 
            continue
              
        df_t0, df_tt = frames_dict[key_t0], frames_dict[key_target]
        if len(df_t0) < 2 or len(df_tt) < 2: continue
        
        # Calculate full 3D relative distances
        r_ij_3d = np.sqrt(
            (df_t0.select('x').to_numpy()[:, None] - df_tt.select('x').to_numpy().T)**2 +
            (df_t0.select('y').to_numpy()[:, None] - df_tt.select('y').to_numpy().T)**2 +
            (df_t0.select('z').to_numpy()[:, None] - df_tt.select('z').to_numpy().T)**2
        )
        
        # Compute dynamic argument: k * r_ij
        kr = k * r_ij_3d
        
        # Safely compute sin(kr)/kr, dealing with limit kr -> 0 where sinc(0) = 1
        # NumPy's np.sinc computes sin(pi*x)/(pi*x), so we divide out the pi factor
        sinc_weight = np.sinc(kr / np.pi)
        
        dv_dot = np.dot(df_t0.select(['vx','vy','vz']).to_numpy(), 
                        df_tt.select(['vx','vy','vz']).to_numpy().T)
        
        correlations.append(np.sum(dv_dot * sinc_weight) / len(df_t0))
        
    return np.mean(correlations) if correlations else 0.0

def compute_spectrum(C_k_t, fps):
    """
    Computes the frequency spectrum c(k, omega) from a symmetric C(k, t).
    """
    C_full = np.concatenate([np.conj(C_k_t[::-1][:-1]), C_k_t])
    C_fft_ready = fft.ifftshift(C_full)
    
    freqs = fft.fftfreq(len(C_full), d=1/fps) * 2 * np.pi
    c_k_omega = fft.fft(C_fft_ready)
    
    sort_idx = np.argsort(freqs)
    return freqs[sort_idx], c_k_omega[sort_idx]