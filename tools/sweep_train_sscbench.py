#!/usr/bin/env python3
"""Train (short) + SSCBench quick evaluation sweep.

Goal: enable fast hyperparameter iteration toward strong SSCBench IoU.

Design constraints:
- Runs entirely within this repository (writes to out/, scripts/benchmarks/sscbench/).
- Does not attempt to stop or manage any external/running processes.

What it does per run:
1) `python train.py --config-name <config> name=<run_name> ...overrides...`
2) Export latest `training_checkpoint_*.pt` to `scripts/benchmarks/sscbench/training.pt`
3) Run SSCBench evaluation on a small subset (SSCBENCH_DATASET_LENGTH)
4) Parse and append key metrics to a CSV

Usage example:
  conda run --no-capture-output -n s4c python tools/sweep_train_sscbench.py \
    --ssc /data/lmh_data/sscbench-kitti \
    --vgt /data/lmh_data/KITTI360/s4c_labels \
    --subset-len 10

Notes:
- SSCBench eval uses CUDA:0 by default; do not run this while training is using the same GPU.
- For non-interactive eval, this script sets SSCBENCH_SHOW_PLOTS=0 and can disable plot generation.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class RunSpec:
    name: str
    overrides: List[str]


def _run(cmd: List[str], cwd: Path, env: Optional[dict] = None) -> str:
    p = subprocess.run(cmd, cwd=str(cwd), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sys.stdout.write(p.stdout)
    sys.stdout.flush()
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")
    return p.stdout


def _parse_sscbench_metrics(log: str) -> Dict[str, float]:
    """Extract occupancy IoU@51.2 and (weighted) mIoU from SSCBench stdout."""
    out: Dict[str, float] = {}

    # Occupancy IoU for size 51.2 is logged as: "Results for size 51.2." then "IoU: xx.xx"
    # We'll take the last occurrence to be safe.
    occ_iou_matches = re.findall(r"Results for size\s+51\.2\.[\s\S]*?IoU:\s*([0-9]+\.[0-9]+)", log)
    if occ_iou_matches:
        out["occ_iou_51p2"] = float(occ_iou_matches[-1])

    m = re.findall(r"Mean IoU:\s*([0-9]+\.[0-9]+)", log)
    if m:
        out["mean_iou"] = float(m[-1])

    wm = re.findall(r"Weighted Mean IoU:\s*([0-9]+\.[0-9]+)", log)
    if wm:
        out["weighted_mean_iou"] = float(wm[-1])

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", default="exp_kitti_360_render_focus")
    ap.add_argument(
        "--model-only-from",
        default=None,
        help="Optional checkpoint to initialize model weights from (passed as model_only_from=...).",
    )
    ap.add_argument("--ssc", required=True)
    ap.add_argument("--vgt", required=True)
    ap.add_argument("--sigma-cutoff", type=float, default=0.7)
    ap.add_argument("--subset-len", type=int, default=10)
    ap.add_argument(
        "--full-iou-threshold",
        type=float,
        default=32.0,
        help="If subset occ IoU@51.2 >= threshold, run full evaluation (SSCBENCH_FULL_EVAL=1).",
    )
    ap.add_argument("--stop-iters", type=int, default=2000)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--disable-plots", action="store_true", help="Disable sigma tradeoff plot generation")
    ap.add_argument("--csv", default=None, help="CSV path (default: out/ssc_sweeps/<timestamp>.csv)")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = Path(args.csv) if args.csv else (repo / "out" / "ssc_sweeps" / f"sweep_{stamp}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Minimal, high-signal sweep.
    # Start with weights only; add one regularization variant to avoid all-occupied collapse.
    runs: List[RunSpec] = [
        RunSpec(
            name=f"k360_ssc_rd0p3_rs0p1_reg0p01_{stamp}",
            overrides=[
                f"stop_iteration={args.stop_iters}",
                f"checkpoint_every={args.checkpoint_every}",
                "vis_use_iters=true",
                "visualize_every=200",
                "loss.lambda_render_depth=0.3",
                "loss.lambda_render_semantic=0.1",
                "loss.lambda_depth_scale_reg=0.01",
            ],
        ),
        RunSpec(
            name=f"k360_ssc_rd0p3_rs0p2_reg0p01_{stamp}",
            overrides=[
                f"stop_iteration={args.stop_iters}",
                f"checkpoint_every={args.checkpoint_every}",
                "vis_use_iters=true",
                "visualize_every=200",
                "loss.lambda_render_depth=0.3",
                "loss.lambda_render_semantic=0.2",
                "loss.lambda_depth_scale_reg=0.01",
            ],
        ),
        RunSpec(
            name=f"k360_ssc_rd0p5_rs0p1_reg0p01_{stamp}",
            overrides=[
                f"stop_iteration={args.stop_iters}",
                f"checkpoint_every={args.checkpoint_every}",
                "vis_use_iters=true",
                "visualize_every=200",
                "loss.lambda_render_depth=0.5",
                "loss.lambda_render_semantic=0.1",
                "loss.lambda_depth_scale_reg=0.01",
            ],
        ),
        RunSpec(
            name=f"k360_ssc_rd0p5_rs0p2_reg0p01_{stamp}",
            overrides=[
                f"stop_iteration={args.stop_iters}",
                f"checkpoint_every={args.checkpoint_every}",
                "vis_use_iters=true",
                "visualize_every=200",
                "loss.lambda_render_depth=0.5",
                "loss.lambda_render_semantic=0.2",
                "loss.lambda_depth_scale_reg=0.01",
            ],
        ),
        RunSpec(
            name=f"k360_ssc_rd0p3_rs0p2_reg0p01_alpha0p01_{stamp}",
            overrides=[
                f"stop_iteration={args.stop_iters}",
                f"checkpoint_every={args.checkpoint_every}",
                "vis_use_iters=true",
                "visualize_every=200",
                "loss.lambda_render_depth=0.3",
                "loss.lambda_render_semantic=0.2",
                "loss.lambda_depth_scale_reg=0.01",
                "+loss.lambda_alpha_reg=0.01",
            ],
        ),
    ]

    fieldnames = [
        "run_name",
        "config_name",
        "stop_iters",
        "checkpoint_every",
        "subset_len",
        "sigma_cutoff",
        "occ_iou_51p2",
        "mean_iou",
        "weighted_mean_iou",
        "did_full_eval",
        "full_occ_iou_51p2",
        "full_mean_iou",
        "full_weighted_mean_iou",
        "output_dir",
    ]

    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()

        for rs in runs:
            print("\n" + "=" * 80)
            print("RUN:", rs.name)
            print("=" * 80)

            base_overrides: List[str] = []
            if args.model_only_from:
                base_overrides.append(f"model_only_from={args.model_only_from}")

            train_cmd = (
                [sys.executable, "train.py", "--config-name", args.config_name, f"name={rs.name}"]
                + base_overrides
                + rs.overrides
            )
            print("[train]", " ".join(train_cmd), flush=True)
            _run(train_cmd, cwd=repo)

            # Output folder name is deterministic when stop_iteration is set.
            output_dir = repo / "out" / "kitti_360" / f"{rs.name}_backend-None-1_stop-on-{args.stop_iters}"
            if not output_dir.exists():
                # Fallback: find by prefix.
                cands = sorted((repo / "out" / "kitti_360").glob(f"{rs.name}_backend-*") )
                if not cands:
                    raise FileNotFoundError(f"Could not find output dir for run {rs.name}")
                output_dir = cands[-1]

            # Export to a unique path per run to avoid overwriting/deleting any existing files.
            export_out = repo / "scripts" / "benchmarks" / "sscbench" / "checkpoints" / f"{rs.name}.pt"
            export_cmd = [
                sys.executable,
                "tools/export_training_pt.py",
                "--run-dir",
                str(output_dir),
                "--out",
                str(export_out),
            ]
            print("[export]", " ".join(export_cmd), flush=True)
            _run(export_cmd, cwd=repo)

            env = os.environ.copy()
            env["SSCBENCH_DATASET_LENGTH"] = str(args.subset_len)
            env["SSCBENCH_FULL_EVAL"] = "0"
            env["SSCBENCH_RELOAD_DATASET"] = "1"
            env["SSCBENCH_SHOW_PLOTS"] = "0"
            if args.disable_plots:
                env["SSCBENCH_CREATE_SIGMA_TRADEOFF_PLOT"] = "0"

            eval_cwd = repo / "scripts" / "benchmarks" / "sscbench"
            eval_cmd = [
                sys.executable,
                "evaluate_model_sscbench.py",
                "-ssc",
                args.ssc,
                "-vgt",
                args.vgt,
                "-cp",
                str(export_out),
                "--sigma_cutoff",
                str(args.sigma_cutoff),
            ]
            print("[eval]", " ".join(eval_cmd), flush=True)
            eval_out = _run(eval_cmd, cwd=eval_cwd, env=env)

            metrics = _parse_sscbench_metrics(eval_out)

            did_full_eval = False
            full_metrics: Dict[str, float] = {}
            occ_iou = metrics.get("occ_iou_51p2", None)
            if occ_iou is not None and float(occ_iou) >= float(args.full_iou_threshold):
                did_full_eval = True
                env_full = os.environ.copy()
                env_full["SSCBENCH_FULL_EVAL"] = "1"
                env_full["SSCBENCH_SHOW_PLOTS"] = "0"
                env_full["SSCBENCH_RELOAD_DATASET"] = "1"
                if args.disable_plots:
                    env_full["SSCBENCH_CREATE_SIGMA_TRADEOFF_PLOT"] = "0"

                print(f"[eval-full] subset IoU@51.2={occ_iou:.2f} >= {args.full_iou_threshold:.2f}", flush=True)
                full_out = _run(eval_cmd, cwd=repo / "scripts" / "benchmarks" / "sscbench", env=env_full)
                full_metrics = _parse_sscbench_metrics(full_out)

            row = {
                "run_name": rs.name,
                "config_name": args.config_name,
                "stop_iters": args.stop_iters,
                "checkpoint_every": args.checkpoint_every,
                "subset_len": args.subset_len,
                "sigma_cutoff": args.sigma_cutoff,
                "occ_iou_51p2": metrics.get("occ_iou_51p2", ""),
                "mean_iou": metrics.get("mean_iou", ""),
                "weighted_mean_iou": metrics.get("weighted_mean_iou", ""),
                "did_full_eval": int(did_full_eval),
                "full_occ_iou_51p2": full_metrics.get("occ_iou_51p2", ""),
                "full_mean_iou": full_metrics.get("mean_iou", ""),
                "full_weighted_mean_iou": full_metrics.get("weighted_mean_iou", ""),
                "output_dir": str(output_dir),
            }
            w.writerow(row)
            f.flush()

            print("[csv] appended:", csv_path)
            print("[metrics]", metrics)


if __name__ == "__main__":
    main()
