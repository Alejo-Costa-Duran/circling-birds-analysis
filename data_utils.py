import os
import h5py
import polars as pl
import numpy as np
from scipy.io import loadmat
from scipy import sparse
import pandas as pd


def parse_sparse_trajectories(sparse_pos, sparse_v):
    # Convert to Coordinate format to get explicit row/col indices
    coo_p = sparse_pos.tocoo()
    coo_v = sparse_v.tocoo()
    
    # --- Process Positions ---
    t_p = coo_p.row
    bird_id_p = coo_p.col // 3       # e.g., cols 0,1,2 -> bird 0; cols 3,4,5 -> bird 1
    coord_axis_p = coo_p.col % 3     # 0 = x, 1 = y, 2 = z
    val_p = coo_p.data
    
    # Map axes to strings for pivoting
    axis_map = {0: 'x', 1: 'y', 2: 'z'}
    
    # Create a long-form DataFrame for positions
    df_p = pd.DataFrame({
        't': t_p,
        'bird_id': bird_id_p,
        'axis': [axis_map[a] for a in coord_axis_p],
        'pos': val_p
    })
    # Pivot so x, y, z become columns
    df_p = df_p.pivot(index=['t', 'bird_id'], columns='axis', values='pos').reset_index()
    
    # --- Process Velocities ---
    t_v = coo_v.row
    bird_id_v = coo_v.col // 3
    coord_axis_v = coo_v.col % 3
    val_v = coo_v.data
    
    df_v = pd.DataFrame({
        't': t_v,
        'bird_id': bird_id_v,
        'axis': [axis_map[a] for a in coord_axis_v],
        'vel': val_v
    })
    # Pivot so vx, vy, vz become columns
    df_v = df_v.pivot(index=['t', 'bird_id'], columns='axis', values='vel').reset_index()
    df_v = df_v.rename(columns={'x': 'vx', 'y': 'vy', 'z': 'vz'})
    
    # --- Merge Positions and Velocities ---
    df = pd.merge(df_p, df_v, on=['t', 'bird_id'], how='inner')
    
    return df

class FlockDatasetLoader:
    def __init__(self, target_fps=29.97):
        self.default_fps = target_fps

    def load_mat_dataset(self, file_path, xyz_key='xyzF', v_key='xyzF_d1', bird_filter_key=None, freq_key='freq', center_key='chimneyCenter', translate_to_origin=True):
        """
        Loads the trajectory structure from a .mat v7.3 Sparse format natively into Polars.
        Guarantees exact position-velocity row alignment by parsing CSC pointers directly.
        """
        print("[Data Utils] Opening file via h5py engine (Assuming v7.3 Sparse)...")
        with h5py.File(file_path, 'r') as f:
            # 1. Parse recording frequency
            fps = float(f[freq_key][0][0]) if freq_key in f else self.default_fps
            
            # 2. Parse Chimney Translation Vector 
            cx, cy, cz = 0.0, 0.0, 0.0
            if translate_to_origin and center_key in f:
                center_vector = np.array(f[center_key]).flatten()
                cx, cy, cz = center_vector[0], center_vector[1], center_vector[2]
                print(f"[Data Utils] Center found. Translating origin via: [{cx:.2f}, {cy:.2f}, {cz:.2f}]")
            
            # Helper to extract CSC data structures from HDF5
            def get_csc_vectors(key):
                group = f[key]
                return (
                    np.array(group['data'], dtype=np.float64),
                    np.array(group['ir'], dtype=np.int32),
                    np.array(group['jc'], dtype=np.int32)
                )

            print(f"[Data Utils] Extracting sparse vectors for positions '{xyz_key}' and velocities '{v_key}'...")
            xyz_data, xyz_ir, xyz_jc = get_csc_vectors(xyz_key)
            v_data, v_ir, v_jc = get_csc_vectors(v_key)
            
        sparse_matrix_position = sparse.csc_matrix((xyz_data,xyz_ir,xyz_jc))
        sparse_matrix_velocity = sparse.csc_matrix((v_data,v_ir,v_jc))
        
        df_raw = parse_sparse_trajectories(sparse_matrix_position,sparse_matrix_velocity)
        df_cleaned = df_raw.dropna(subset=['x', 'y', 'z', 'vx', 'vy', 'vz']).copy()
        df_cm = df_cleaned.groupby('t').agg(
    cx=('x', 'mean'), cy=('y', 'mean'), cz=('z', 'mean'),
    cvx=('vx', 'mean'), cvy=('vy', 'mean'), cvz=('vz', 'mean')
).reset_index()

# Merge CM back into cleaned dataframe
        df_complete = pd.merge(df_cleaned, df_cm, on='t')
        # --- Generate Clean Polars DataFrame ---
        df = pl.DataFrame(df_complete)
        if df.is_empty():
            raise ValueError("Pipeline configuration error: No valid bird rows survived matrix unpacking filters.")
            
        df = df.sort(['t', 'bird_id'])
        
        return df, fps

    def load_hdf5_dataset(self, file_path, allowed_bird_ids=None, center_coords=None):
        cx, cy, cz = 0.0, 0.0, 0.0
        if center_coords is not None:
            cx, cy, cz = center_coords[0], center_coords[1], center_coords[2]
            print(f"[Data Utils] Translating .hdf5 positions relative to custom origin: [{cx:.2f}, {cy:.2f}, {cz:.2f}]")

        records = []
        with h5py.File(file_path, 'r') as f:
            for frame_str in f.keys():
                try: t_frame = int(frame_str)
                except ValueError: continue 
                    
                group = f[frame_str]
                tids = np.array(group['tid']).flatten()
                xs, ys, zs = np.array(group['x']).flatten(), np.array(group['y']).flatten(), np.array(group['z']).flatten()
                vxs, vys, vzs = np.array(group['vx']).flatten(), np.array(group['vy']).flatten(), np.array(group['vz']).flatten()
                
                for i in range(len(tids)):
                    bird_id = int(tids[i])
                    if allowed_bird_ids is not None and bird_id not in allowed_bird_ids:
                        continue
                        
                    records.append({
                        't': t_frame, 'bird_id': bird_id,
                        'x': float(xs[i] - cx), 'y': float(ys[i] - cy), 'z': float(zs[i] - cz),
                        'vx': float(vxs[i]), 'vy': float(vys[i]), 'vz': float(vzs[i])
                    })
                    
        df = pl.DataFrame(records).sort(['t', 'bird_id'])
        return df, self.default_fps