#!/usr/bin/env python3
"""Convenience wrapper to run SSCBench evaluation.

Keeps your canonical command line, but allows choosing a run dir and exporting
`training.pt` first.

Default behavior:
- export latest checkpoint from --run-dir to --out (default: ./training.pt)
- run scripts/benchmarks/sscbench/evaluate_model_sscbench.py with your standard args

This script does not stop or interfere with any running training.

Example:
  python tools/run_sscbench_eval.py \
    --run-dir out/kitti_360/<run_dir> \
    --ssc /data/lmh_data/sscbench-kitti \
    --vgt /data/lmh_data/KITTI360/s4c_labels \
    --sigma-cutoff 0.7

Tip: for quick smoke eval (fewer samples) without editing code:
  SSCBENCH_DATASET_LENGTH=10 python tools/run_sscbench_eval.py ...
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
import re


def _parse_occ_iou_51p2(log: str) -> float | None:
    m = re.findall(r"Results for size\s+51\.2\.[\s\S]*?IoU:\s*([0-9]+\.[0-9]+)", log)
    if not m:
        return None
    return float(m[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True, help="Training output dir containing checkpoints")
    ap.add_argument(
        "--out",
        type=str,
        default=str(Path("scripts") / "benchmarks" / "sscbench" / "training.pt"),
        help="Where to export training.pt (default: scripts/benchmarks/sscbench/training.pt)",
    )
    ap.add_argument("--ssc", type=str, required=True, help="SSCBench root (same as -ssc)")
    ap.add_argument("--vgt", type=str, required=True, help="Voxel GT path (same as -vgt)")
    ap.add_argument("--sigma-cutoff", type=float, default=0.7)
    ap.add_argument("--full", action="store_true", help="Pass -f to evaluator")
    ap.add_argument(
        "--subset-len",
        type=int,
        default=None,
        help="If set, runs a quick subset eval with SSCBENCH_DATASET_LENGTH=<N> (unless --full is passed).",
    )
    ap.add_argument(
        "--full-iou-threshold",
        type=float,
        default=32.0,
        help="If subset occ IoU@51.2 >= threshold, rerun with SSCBENCH_FULL_EVAL=1.",
    )
    ap.add_argument(
        "--disable-plots",
        action="store_true",
        help="Set SSCBENCH_CREATE_SIGMA_TRADEOFF_PLOT=0 for non-interactive runs",
    )
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra args forwarded to evaluator")

    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    export_cmd = [
        sys.executable,
        str(repo_root / "tools" / "export_training_pt.py"),
        "--run-dir",
        args.run_dir,
        "--out",
        args.out,
    ]

    print("[export]", " ".join(export_cmd), flush=True)
    subprocess.check_call(export_cmd, cwd=str(repo_root))

    eval_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "benchmarks" / "sscbench" / "evaluate_model_sscbench.py"),
        "-ssc",
        args.ssc,
        "-vgt",
        args.vgt,
        "-cp",
        args.out,
    ]
    if args.full:
        eval_cmd.append("-f")
    if args.sigma_cutoff is not None:
        eval_cmd += ["--sigma_cutoff", str(args.sigma_cutoff)]
    if args.extra:
        eval_cmd += args.extra

    print("[eval]", " ".join(eval_cmd), flush=True)
    base_env = os.environ.copy()
    base_env.setdefault("SSCBENCH_RELOAD_DATASET", "1")
    base_env.setdefault("SSCBENCH_SHOW_PLOTS", "0")
    if args.disable_plots:
        base_env["SSCBENCH_CREATE_SIGMA_TRADEOFF_PLOT"] = "0"

    if args.full:
        base_env["SSCBENCH_FULL_EVAL"] = "1"
        subprocess.check_call(eval_cmd, cwd=str(repo_root), env=base_env)
        return

    # Quick eval first (optional), then full eval only if IoU is strong.
    env_quick = base_env.copy()
    if args.subset_len is not None:
        env_quick["SSCBENCH_DATASET_LENGTH"] = str(args.subset_len)
        env_quick["SSCBENCH_FULL_EVAL"] = "0"
    else:
        env_quick.setdefault("SSCBENCH_FULL_EVAL", "0")

    p = subprocess.run(eval_cmd, cwd=str(repo_root), env=env_quick, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sys.stdout.write(p.stdout)
    sys.stdout.flush()
    if p.returncode != 0:
        raise SystemExit(p.returncode)

    if args.subset_len is None:
        return

    occ_iou = _parse_occ_iou_51p2(p.stdout)
    if occ_iou is None:
        print("[eval] Could not parse occ IoU@51.2; skipping full eval.", flush=True)
        return

    if occ_iou < float(args.full_iou_threshold):
        print(f"[eval] occ IoU@51.2={occ_iou:.2f} < {args.full_iou_threshold:.2f}; skipping full eval.", flush=True)
        return

    print(f"[eval-full] occ IoU@51.2={occ_iou:.2f} >= {args.full_iou_threshold:.2f}; running full eval...", flush=True)
    env_full = base_env.copy()
    env_full["SSCBENCH_FULL_EVAL"] = "1"
    subprocess.check_call(eval_cmd, cwd=str(repo_root), env=env_full)


if __name__ == "__main__":
    main()
