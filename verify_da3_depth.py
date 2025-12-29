import sys
import os
import numpy as np
import torch

# Ensure we can import from local modules
sys.path.append(os.getcwd())

from datasets.kitti_360.kitti_360_dataset import Kitti360Dataset

def verify():
    data_path = "/data/lmh_data/KITTI360"
    pose_path = os.path.join(data_path, "poses")
    # Use a split file we know exists from previous context
    split_path = "datasets/kitti_360/splits/sscbench/train_files.txt" 
    da3_path = "/data/lmh_data/KITTI360/data_2d_depth_da3"

    print(f"Data Path: {data_path}")
    print(f"DA3 Path: {da3_path}")

    # 1. Load with DA3
    print("\n=== 1. Testing depth_source='da3' ===")
    try:
        ds_da3 = Kitti360Dataset(
            data_path=data_path,
            pose_path=pose_path,
            split_path=split_path,
            return_depth=True,
            depth_source="da3",
            depth_da3_path=da3_path,
            depth_da3_scale=256.0,
            frame_count=1, # Minimal
            return_stereo=True,
            return_fisheye=True
        )
        
        # Get first item
        item = ds_da3[0]
        depth = item["depths"][0] # (1, H, W) numpy array usually
        
        print(f"Successfully loaded sample 0.")
        print(f"Shape: {depth.shape}")
        print(f"Dtype: {depth.dtype}")
        
        valid_mask = depth > 0
        valid_ratio = np.mean(valid_mask)
        print(f"Valid Ratio (>0): {valid_ratio:.4f} (Expected ~1.0 for dense depth)")
        
        if valid_ratio > 0:
            print(f"Stats (valid only): Min={depth[valid_mask].min():.4f}, Max={depth[valid_mask].max():.4f}, Mean={depth[valid_mask].mean():.4f}")
        else:
            print("WARNING: Depth map is all zeros!")

    except Exception as e:
        print(f"FAILED to load DA3 depth: {e}")
        import traceback
        traceback.print_exc()

    # 2. Load with LiDAR (Comparison)
    print("\n=== 2. Testing depth_source='lidar' (Baseline) ===")
    try:
        ds_lidar = Kitti360Dataset(
            data_path=data_path,
            pose_path=pose_path,
            split_path=split_path,
            return_depth=True,
            depth_source="lidar",
            frame_count=1,
            return_stereo=True,
            return_fisheye=True
        )
        
        item = ds_lidar[0]
        depth = item["depths"][0]
        
        valid_mask = depth > 0
        valid_ratio = np.mean(valid_mask)
        print(f"Valid Ratio (>0): {valid_ratio:.4f} (Expected <0.1 for sparse LiDAR)")
        
        if valid_ratio > 0:
            print(f"Stats (valid only): Min={depth[valid_mask].min():.4f}, Max={depth[valid_mask].max():.4f}, Mean={depth[valid_mask].mean():.4f}")

    except Exception as e:
        print(f"FAILED to load LiDAR depth: {e}")

if __name__ == "__main__":
    verify()
