#!/usr/bin/env python3
"""Export a BTS/S4C training checkpoint to a SSCBench-compatible `training.pt`.

SSCBench eval expects a torch checkpoint with at least:
  {"model": <state_dict>}

Your training runs already save Ignite checkpoints like:
  out/.../training_checkpoint_<iter>.pt
and those contain a "model" key, so the safest export is:
- select the latest training checkpoint by iteration
- hardlink (preferred) or copy it to `training.pt`

This script does not interact with any running training process.

Usage:
  python tools/export_training_pt.py --run-dir out/kitti_360/<run_dir>
  python tools/export_training_pt.py --run-dir out/... --out training.pt
  python tools/export_training_pt.py --checkpoint out/.../training_checkpoint_2000.pt

Notes:
- If --out is inside the run dir and linking works, it will be fast (no copy).
- If linking is not possible (different filesystem), it will fall back to copy.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path


def _iter_from_name(p: Path) -> int:
    m = re.match(r"^training_checkpoint_(\d+)\.pt$", p.name)
    if m:
        return int(m.group(1))
    m = re.match(r"^training_checkpoint_(\d+)_.*\.pt$", p.name)
    if m:
        return int(m.group(1))
    return -1


def select_latest_checkpoint(run_dir: Path) -> Path:
    if run_dir.is_file():
        return run_dir

    cands = sorted(run_dir.glob("training_checkpoint_*.pt"))
    if not cands:
        # fallback: any training*.pt
        cands = sorted(run_dir.glob("training*.pt"))
    if not cands:
        raise FileNotFoundError(f"No checkpoint found under: {run_dir}")

    by_iter = [(p, _iter_from_name(p)) for p in cands]
    best = max(by_iter, key=lambda t: (t[1], t[0].stat().st_mtime))[0]
    return best


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    # IMPORTANT: do not delete/overwrite existing files.
    # If destination exists, create a unique filename next to it.
    if dst.exists() or dst.is_symlink():
        stem = dst.stem
        suffix = dst.suffix
        i = 1
        while True:
            candidate = dst.with_name(f"{stem}_{i}{suffix}")
            if not candidate.exists() and not candidate.is_symlink():
                dst = candidate
                break
            i += 1

    # Prefer hardlink if possible (fast, no space).
    try:
        os.link(src, dst)
        return
    except OSError:
        pass

    # Try symlink next (also fast).
    try:
        os.symlink(src.resolve(), dst)
        return
    except OSError:
        pass

    # Fallback to copy.
    shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=str, help="Training output directory containing training_checkpoint_*.pt")
    g.add_argument("--checkpoint", type=str, help="A specific checkpoint file to export")
    ap.add_argument(
        "--out",
        type=str,
        default=str(Path("scripts") / "benchmarks" / "sscbench" / "training.pt"),
        help="Output path for training.pt (default: scripts/benchmarks/sscbench/training.pt)",
    )

    args = ap.parse_args()

    if args.checkpoint:
        src = Path(args.checkpoint)
    else:
        src = select_latest_checkpoint(Path(args.run_dir))

    if not src.exists():
        raise FileNotFoundError(src)

    dst = Path(args.out)
    link_or_copy(src, dst)

    print("selected:", src)
    print("exported:", dst, "(bytes:", dst.stat().st_size, ")")


if __name__ == "__main__":
    main()
