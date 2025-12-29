import sys
from typing import Dict, Any, List

import torch


def _make_minimal_data(
    *,
    depth_scale: torch.Tensor,
    dbound: List[float],
    dep_pred_all: torch.Tensor,
    depth_gt: torch.Tensor,
) -> Dict[str, Any]:
    """Construct the smallest data dict that ReconstructionLoss.__call__ needs."""

    # RGB tensors: (B, pc, H, W, nv, C)
    b, pc, h, w, nv, c = 1, 1, 2, 2, 1, 3
    rgb_gt = torch.zeros((b, pc, h, w, c), dtype=torch.float32)
    rgb_pred = torch.zeros((b, pc, h, w, nv, c), dtype=torch.float32)

    # Invalid tensors: provide shape with at least two trailing dims so loss can reduce.
    invalid_shape = (b, pc, h, w, nv, 1)
    invalid = torch.zeros(invalid_shape, dtype=torch.bool)

    # Provide weights (unused when invalid_policy='none' and lambda_entropy=0).
    weights = torch.zeros((b, pc, h, w, 4), dtype=torch.float32)

    coarse0 = {
        "rgb": rgb_pred,
        "invalid": invalid,
        "weights": weights,
        "depth": torch.ones((b, pc, h, w), dtype=torch.float32),
        "alphas": torch.zeros((b, pc, h, w, 4), dtype=torch.float32),
    }
    fine0 = {
        "rgb": rgb_pred,
        "invalid": invalid,
        "weights": weights,
        "depth": torch.ones((b, pc, h, w), dtype=torch.float32),
        "alphas": torch.zeros((b, pc, h, w, 4), dtype=torch.float32),
    }

    return {
        "coarse": [coarse0],
        "fine": [fine0],
        "rgb_gt": rgb_gt,
        # Depth supervision inputs
        "dep_pred": dep_pred_all,
        "depths": [depth_gt],
        "lss_dbound": dbound,
        "ids_encoder": [0],
        # The learnable depth scale path
        "depth_scale": depth_scale,
    }


def main() -> int:
    # Ensure repo imports work
    sys.path.insert(0, "/home/lmh/vggt_lss_s4c_DA3_v2")

    from models.bts.model.loss import ReconstructionLoss

    torch.manual_seed(0)

    # Minimal depth-bin distribution
    b, nenc, d, h, w = 1, 1, 8, 2, 2
    dbound = [2.0, 6.0, 0.5]
    dep_pred_all = torch.softmax(torch.randn((b, nenc, d, h, w), dtype=torch.float32), dim=2)

    # DA3 pseudo depth GT (meters), positive and within [d_min, d_max)
    depth_gt = torch.full((b, 1, h, w), 3.5, dtype=torch.float32)

    # Configure loss to only exercise depth_l1 and depth_scale_reg (no entropy, no invalid masking).
    cfg = {
        "criterion": "l1",
        "invalid_policy": "none",
        "lambda_coarse": 0.0,
        "lambda_fine": 0.0,
        "lambda_segmentation": 0.0,
        "lambda_entropy": 0.0,
        "lambda_density_entropy": 0.0,
        "lambda_depth_supervision": 0.0,
        "lambda_depth_l1": 1.0,
        "lambda_depth_scale_reg": 0.01,
    }
    loss_fn = ReconstructionLoss(cfg)

    # Compare two scales and ensure loss differs.
    scale1 = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    scale2 = torch.tensor(1.5, dtype=torch.float32, requires_grad=True)

    data1 = _make_minimal_data(depth_scale=scale1, dbound=dbound, dep_pred_all=dep_pred_all, depth_gt=depth_gt)
    data2 = _make_minimal_data(depth_scale=scale2, dbound=dbound, dep_pred_all=dep_pred_all, depth_gt=depth_gt)

    loss1, dict1 = loss_fn(data1)
    loss2, dict2 = loss_fn(data2)

    print("loss(scale=1.0)=", float(loss1), "depth_scale=", float(dict1.get("depth_scale", -1)))
    print("loss(scale=1.5)=", float(loss2), "depth_scale=", float(dict2.get("depth_scale", -1)))

    if torch.allclose(loss1.detach(), loss2.detach()):
        raise RuntimeError("Expected different losses for different depth scales, but got identical values.")

    # Backprop through scale2; should receive gradient via depth_gt_scaled.
    loss2.backward()

    if scale2.grad is None:
        raise RuntimeError("depth_scale did not receive gradients (grad is None).")

    grad_val = float(scale2.grad)
    print("grad(depth_scale @ 1.5)=", grad_val)

    if abs(grad_val) < 1e-12:
        raise RuntimeError("depth_scale gradient is ~0; expected a non-zero gradient.")

    print("OK: depth_scale influences loss and receives gradients.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
