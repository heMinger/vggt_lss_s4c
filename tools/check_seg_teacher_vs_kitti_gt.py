"""Quick quantitative check: agreement between teacher 2D semantics (Mask2Former/panoptic labels)
and KITTI-360 semantic GT returned by this repo's dataset.

This does NOT run the model. It only loads dataset samples and compares:
- teacher labels: batch['segs_gt'] (multi-view)
- KITTI-360 GT labels: batch['segs_kitti_gt'] (left perspective only)

We mask out pixels that are out of range for Cityscapes-like classes (default 19).

Usage (recommended):
  conda run -n s4c --no-capture-output python tools/check_seg_teacher_vs_kitti_gt.py --num-samples 50

Notes:
- The repo's KITTI-360 GT mapping uses a contiguous remap that typically maps void to an id >= 19.
  Those pixels are excluded automatically by the < num_classes mask.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import cv2

# Make repo imports work when running as a file from tools/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.data_util import make_datasets


@dataclass
class AccStats:
    correct: int = 0
    total: int = 0

    def update(self, pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> None:
        # pred/gt/valid: (H,W) or broadcastable
        v = valid.bool()
        if v.any():
            self.correct += int((pred[v] == gt[v]).sum().item())
            self.total += int(v.sum().item())

    @property
    def acc(self) -> float:
        return float(self.correct) / float(self.total) if self.total > 0 else 0.0


def _load_cfg() -> dict:
    cfg_default = OmegaConf.load("configs/default.yaml")
    cfg_data = OmegaConf.load("configs/data/kitti_360.yaml")
    cfg_exp = OmegaConf.load("configs/exp_kitti_360.yaml")

    cfg = OmegaConf.merge(cfg_default, cfg_exp)
    cfg.data = OmegaConf.merge(cfg_data, cfg.data)

    # Match train-time behavior: copy top-level segmentation_mode into data.
    cfg.data.segmentation_mode = cfg.get("segmentation_mode", None)

    return OmegaConf.to_container(cfg, resolve=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--num-classes", type=int, default=19, help="Cityscapes-like classes")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = _load_cfg()

    _, test_ds = make_datasets(cfg["data"])
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    overall = AccStats()
    per_view: dict[int, AccStats] = {}

    seen = 0
    for batch in loader:
        # teacher: list[V] of (B,H,W)
        segs_teacher = batch.get("segs_gt", [])
        if not isinstance(segs_teacher, (list, tuple)) or len(segs_teacher) == 0:
            continue

        # Resolve the dataset index -> sequence + frame ids so we can read raw GT from disk.
        idx = batch.get("index", None)
        if idx is None:
            continue
        if torch.is_tensor(idx):
            idx0 = int(idx.view(-1)[0].item())
        else:
            idx0 = int(np.array(idx).reshape(-1)[0])

        seq, id0, _is_right = test_ds._datapoints[idx0]

        # Reconstruct the same left-perspective ids list used by the dataset for frame_count=2.
        seq_len = int(test_ds._img_ids[seq].shape[0])
        dilation = int(getattr(test_ds, "dilation", 1))
        left_offset = int(getattr(test_ds, "_left_offset", 0))
        frame_count = int(getattr(test_ds, "frame_count", 2))
        ids = [id0] + [max(min(i, seq_len - 1), 0) for i in range(id0 - left_offset, id0 - left_offset + frame_count * dilation, dilation) if i != id0]
        img_ids = [test_ds.get_img_id_from_id(seq, i) for i in ids]

        # Load raw KITTI-360 semantic GT from disk (already in Cityscapes trainId space).
        gt_list = []
        for img_id in img_ids:
            gt_path = (
                Path(cfg["data"]["data_path"]) / "data_2d_semantics" / "train" / seq / "image_00" / "data_192x640" / f"{int(img_id):010d}.png"
            )
            gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
            if gt is None:
                gt_list = []
                break
            gt_list.append(torch.from_numpy(gt).long())
        if len(gt_list) == 0:
            continue

        # Compare only left perspective views: teacher[0..len(gt_list)-1] correspond to image_00 frames.
        v_kitti = min(len(gt_list), len(segs_teacher))
        for vi in range(v_kitti):
            t_pred = segs_teacher[vi][0].long()  # (H,W)
            t_gt = gt_list[vi]  # (H,W)

            valid = (t_gt >= 0) & (t_gt < args.num_classes) & (t_pred >= 0) & (t_pred < args.num_classes)
            # Common ignore convention (not always present in this GT export)
            valid = valid & (t_gt != 255)

            overall.update(t_pred, t_gt, valid)
            per_view.setdefault(vi, AccStats()).update(t_pred, t_gt, valid)

        seen += 1
        if seen >= args.num_samples:
            break

    print("teacher_vs_kitti_gt:")
    print(f"  samples_used: {seen}")
    print(f"  num_classes: {args.num_classes}")
    print(f"  overall_acc: {overall.acc:.6f} (n={overall.total})")
    for vi in sorted(per_view.keys()):
        st = per_view[vi]
        print(f"  view[{vi}]_acc: {st.acc:.6f} (n={st.total})")


if __name__ == "__main__":
    main()
