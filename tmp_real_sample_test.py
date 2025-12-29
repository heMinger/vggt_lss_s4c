import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from datasets.data_util import make_datasets
from models.bts.model.loss import ReconstructionLoss
from models.bts.model.models_bts import BTSNet


def _merge_cfg() -> dict:
    cfg_default = OmegaConf.load("configs/default.yaml")
    cfg_data = OmegaConf.load("configs/data/kitti_360.yaml")
    cfg_exp = OmegaConf.load("configs/exp_kitti_360.yaml")

    cfg = OmegaConf.merge(cfg_default, cfg_exp)

    # Merge data defaults + experiment overrides
    cfg.data = OmegaConf.merge(cfg_data, cfg.data)

    # Keep segmentation_mode consistent with how training expects it.
    if "segmentation_mode" in cfg and cfg.segmentation_mode is not None:
        cfg.model_conf.segmentation_mode = cfg.segmentation_mode

    return OmegaConf.to_container(cfg, resolve=True)


def _stack_list(batch, key: str) -> torch.Tensor:
    # default_collate gives list[Tensor(B,...)] for list fields
    return torch.stack(batch[key], dim=1)


def main() -> None:
    cfg = _merge_cfg()

    data_path = Path(cfg["data"]["data_path"])
    pose_path = Path(cfg["data"]["pose_path"])
    split_path = Path(cfg["data"]["split_path"])  # relative inside repo

    print("Config:")
    print(f"  data_path: {data_path}")
    print(f"  pose_path: {pose_path}")
    print(f"  split_path: {split_path} (exists={split_path.exists()})")

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_path}")
    if not pose_path.exists():
        raise FileNotFoundError(f"Pose folder not found: {pose_path}")

    # Dataset
    train_ds, test_ds = make_datasets(cfg["data"])
    test_ds.return_depth = True
    test_ds.length = min(getattr(test_ds, "length", len(test_ds)), 8)

    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    # Force diagnostics
    batch = dict(batch)
    batch["debug_train_diagnostics"] = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build tensors
    # imgs: list[nv] of (B,3,H,W)
    images = _stack_list(batch, "imgs").to(device)
    Ks = _stack_list(batch, "projs").to(device)
    poses_c2w = _stack_list(batch, "poses").to(device)
    vggt_inputs = batch["vggt_inputs"].to(device)

    # Sparse LiDAR-projected depths (list by frame)
    depths_list = batch.get("depths", [])
    print(f"depths_list: type={type(depths_list)} len={len(depths_list) if isinstance(depths_list, (list, tuple)) else 'n/a'}")

    # Match BTSWrapper: rebase poses to the first frame so coordinates are local (meters around origin)
    # instead of absolute world coordinates (which can be thousands of meters and will fall out of voxel bounds).
    to_base = torch.inverse(poses_c2w[:, :1])
    poses_c2w = to_base @ poses_c2w

    B, NV, C, H, W = images.shape
    print(f"Batch shapes: images={tuple(images.shape)}, Ks={tuple(Ks.shape)}, poses_c2w={tuple(poses_c2w.shape)}, vggt_inputs={tuple(vggt_inputs.shape)}")

    # Model
    net = BTSNet(cfg["model_conf"]).to(device).eval()

    # Scheme B: keep fixed xyz bounds, but renormalize depth mass that falls inside bounds.
    net.lss_mask_inbounds = True

    # Use only the first view for encoder/render to keep it cheap and deterministic.
    ids_encoder = [0]
    ids_render = [0]

    with torch.no_grad():
        net.encode(batch, vggt_inputs, images, Ks, poses_c2w, ids_encoder=ids_encoder, ids_render=ids_render)

    feature_3d = getattr(net, "feature_3d", None)
    if feature_3d is None:
        raise RuntimeError("encode() did not set net.feature_3d")

    print(f"feature_3d shape: {tuple(feature_3d.shape)}")

    # Depth supervision sanity check (same loss as training uses)
    dep_pred = getattr(net, "dep_pred", None)
    if dep_pred is None:
        print("dep_pred missing on net (VGGT depth head not exposed)")
    else:
        dbound = getattr(net, "grid_config", {}).get("dbound", None)
        if dbound is None:
            print("dbound missing on net.grid_config")
        elif not isinstance(depths_list, (list, tuple)) or len(depths_list) == 0:
            print("No depths returned by dataset (check return_depth=True and dataset supports load_depth)")
        else:
            depth_gt0 = depths_list[0].to(device)
            crit = ReconstructionLoss(cfg["loss"], cfg["model_conf"].get("use_automasking", False))
            # dep_pred: (B, N, D, H, W) -> take encoder view 0
            nll, valid_ratio = crit._depth_bin_nll(dep_pred[:, 0], depth_gt0, dbound)
            print(f"depth_supervision: nll={nll.item():.6g} valid_ratio={valid_ratio.item():.6g} dbound={dbound} dep_pred_shape={tuple(dep_pred.shape)} depth_gt_shape={tuple(depth_gt0.shape)}")

    # Voxel stats
    vox = feature_3d.detach()
    sigma_sum = vox[:, -1]  # last channel is sigma_sum by construction
    print(
        "voxel sigma_sum stats: "
        f"min={sigma_sum.min().item():.6g} max={sigma_sum.max().item():.6g} mean={sigma_sum.mean().item():.6g} "
        f"nonzero_ratio={(sigma_sum > 0).float().mean().item():.6g}"
    )

    # Debug stats from voxel_pooling
    debug_stats = getattr(net, "debug_stats", None)
    print("debug_stats:")
    if isinstance(debug_stats, dict):
        for k in sorted(debug_stats.keys()):
            v = debug_stats[k]
            if torch.is_tensor(v):
                v = v.detach().cpu().item() if v.numel() == 1 else v.detach().cpu().tolist()
            print(f"  {k}: {v}")
    else:
        print("  (missing) net.debug_stats")


if __name__ == "__main__":
    main()
