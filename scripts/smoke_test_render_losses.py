import sys
from pathlib import Path

import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    from models.bts.model.loss import ReconstructionLoss

    torch.manual_seed(0)

    B = 2
    pc = 4
    ph = 2
    pw = 2
    nv = 1
    c = 3
    n_classes = 5

    # Minimal config enabling new losses
    cfg = {
        "criterion": "l1",
        "invalid_policy": "strict",
        "lambda_coarse": 0.0,
        "lambda_fine": 0.0,
        "lambda_segmentation": 0.0,
        "lambda_render_depth": 1.0,
        "lambda_render_semantic": 1.0,
    }

    loss_fn = ReconstructionLoss(cfg)

    # Fake render outputs (these should require grad, mimicking SSCHead->renderer)
    raw_depth = torch.rand(B, pc, ph, pw, requires_grad=True)
    depth_pred = raw_depth * 10 + 0.5
    seg_logits = torch.randn(B, pc, ph, pw, n_classes, requires_grad=True)
    segs_pred = torch.softmax(seg_logits, dim=-1)

    n_smps = 8
    data = {
        "coarse": [
            {
                "rgb": torch.zeros(B, pc, ph, pw, nv, c),
                "depth": depth_pred,
                "invalid": torch.zeros(B, pc, ph, pw, n_smps, nv, dtype=torch.bool),
                "weights": torch.ones(B, pc, n_smps),
                "alphas": torch.ones(B, pc, n_smps),
                "rgb_samps": torch.zeros(B, pc, n_smps, nv, c),
            }
        ],
        "fine": [
            {
                "rgb": torch.zeros(B, pc, ph, pw, nv, c),
                "depth": depth_pred,
                "invalid": torch.zeros(B, pc, ph, pw, n_smps, nv, dtype=torch.bool),
                "weights": torch.ones(B, pc, n_smps),
                "alphas": torch.ones(B, pc, n_smps),
                "rgb_samps": torch.zeros(B, pc, n_smps, nv, c),
            }
        ],
        "rgb_gt": torch.zeros(B, pc, ph, pw, c),
        "depth_gt": (torch.rand(B, pc, ph, pw, 1) * 10 + 0.5),
        "depth_scale": torch.tensor(1.3, requires_grad=True),
        "segmentation": [
            {
                "segs": segs_pred,
                "invalid": torch.zeros(B, pc, ph, pw, n_smps, nv, dtype=torch.bool),
                "weights": torch.ones(B, pc, n_smps),
            }
        ],
        "segmentation_gt": torch.randint(0, n_classes, (B, pc, ph, pw, 1)),
    }

    loss, loss_dict = loss_fn(data)
    loss.backward()

    assert raw_depth.grad is not None, "raw_depth should receive gradients"
    assert seg_logits.grad is not None, "seg_logits should receive gradients"
    assert data["depth_scale"].grad is not None, "depth_scale should receive gradients"

    print("OK: render_depth/render_semantic losses compute and backprop.")
    print({k: float(v) if torch.is_tensor(v) else v for k, v in loss_dict.items() if k.startswith("loss_")})


if __name__ == "__main__":
    main()
