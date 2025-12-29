import torch


def main():
    from models.bts.model.models_bts import BTSNet

    conf = {
        "z_near": 2.0,
        "z_far": 54.0,
        "learn_empty": False,
        "inv_z": True,
        "code_mode": "z",
        "sample_color": True,
        "color_interpolation": "bilinear",
        "flip_augmentation": False,
    }

    net = BTSNet(conf).eval()

    B, N = 1, 1
    H, W = 196, 644  # multiple of 14

    # images are [-1, 1] in this repo; VGGT expects [0, 1]
    images = torch.rand(B, N, 3, H, W) * 2 - 1
    vggt_inputs = (images * 0.5 + 0.5).clamp(0, 1)

    # Normalized intrinsics compatible with [-1, 1] grid_sample coords.
    # Use a more realistic K than identity/2.0 to avoid an artificially huge vertical FOV.
    K = torch.eye(3).view(1, 1, 3, 3).repeat(B, N, 1, 1)
    # Roughly matches KITTI-like intrinsics when normalized by W/H (order-of-magnitude sanity).
    K[..., 0, 0] = 1.7  # fx
    K[..., 1, 1] = 5.6  # fy (smaller vertical FOV)
    K[..., 0, 2] = 0.0
    K[..., 1, 2] = 0.0

    # poses_c2w identity
    poses_c2w = torch.eye(4).view(1, 1, 4, 4).repeat(B, N, 1, 1)

    with torch.no_grad():
        net.encode({"debug_train_diagnostics": True}, vggt_inputs, images, K, poses_c2w, ids_encoder=[0], ids_render=[0])

    print("feature_3d shape:", tuple(net.feature_3d.shape))
    print("debug_stats:", getattr(net, "debug_stats", {}))

    vol = net.feature_3d
    sigma_vol = vol[:, -1]
    rgb_vol = vol[:, :3]
    seg_vol = vol[:, 3:-1]
    with torch.no_grad():
        nonzero_sigma = (sigma_vol != 0).float().mean().item()
        print("voxel sigma min/max/mean:", float(sigma_vol.min()), float(sigma_vol.max()), float(sigma_vol.mean()))
        print("voxel sigma nonzero ratio:", float(nonzero_sigma))
        print("voxel rgb min/max:", float(rgb_vol.min()), float(rgb_vol.max()))
        print("voxel seg min/max:", float(seg_vol.min()), float(seg_vol.max()))

    # sample some points in camera coords (x=right, y=up, z=forward)
    pts = torch.zeros(1, 2000, 3)
    pts[..., 2] = torch.rand(1, 2000) * 30 + 1
    pts[..., 0] = torch.rand(1, 2000) * 20 - 10
    pts[..., 1] = torch.rand(1, 2000) * 3 - 1

    with torch.no_grad():
        rgb, invalid, sigma, segs = net.forward(pts, predict_segmentation=True)

    print("rgb", tuple(rgb.shape), "sigma", tuple(sigma.shape), "segs", tuple(segs.shape))
    print("sigma min/max:", float(sigma.min()), float(sigma.max()))
    print("invalid ratio:", float(invalid.float().mean()))
    print("segs min/max:", float(segs.min()), float(segs.max()))


if __name__ == "__main__":
    main()
