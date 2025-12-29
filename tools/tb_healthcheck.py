#!/usr/bin/env python3
"""Lightweight TensorBoard run health check.

CPU-only: reads a single events file and prints a compact summary:
- latest step for key scalars
- mean over last N points
- latest step for key image tags (if present)

Usage:
  python tools/tb_healthcheck.py out/kitti_360/<run_dir> --tail 100

Notes:
- This does not interact with any training process.
- Works even while the event file is still being written.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable


def _find_latest_event_file(logdir: str) -> str:
    candidates: list[str] = []
    if os.path.isfile(logdir) and os.path.basename(logdir).startswith("events.out.tfevents"):
        return logdir

    for name in os.listdir(logdir):
        if name.startswith("events.out.tfevents"):
            candidates.append(os.path.join(logdir, name))

    if not candidates:
        raise FileNotFoundError(f"No events.out.tfevents.* found under: {logdir}")

    candidates.sort(key=lambda p: (os.path.getmtime(p), os.path.getsize(p)))
    return candidates[-1]


@dataclass
class ScalarSummary:
    tag: str
    n: int
    first_step: int
    first_value: float
    last_step: int
    last_value: float
    tail_mean: float


def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return float(sum(xs) / max(len(xs), 1))


def _summarize_scalar(acc, tag: str, tail: int) -> ScalarSummary | None:
    if tag not in set(acc.Tags().get("scalars", [])):
        return None
    vals = acc.Scalars(tag)
    if not vals:
        return None
    first = vals[0]
    last = vals[-1]
    tail_vals = vals[-tail:] if tail > 0 else vals
    tail_mean = _mean(v.value for v in tail_vals)
    return ScalarSummary(
        tag=tag,
        n=len(vals),
        first_step=int(first.step),
        first_value=float(first.value),
        last_step=int(last.step),
        last_value=float(last.value),
        tail_mean=tail_mean,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logdir", help="Run output dir or a specific events file")
    parser.add_argument("--tail", type=int, default=100, help="Tail window for mean (default: 100)")
    parser.add_argument(
        "--scalars",
        nargs="*",
        default=[
            "loss-train/loss",
            "loss-train/loss_render_depth",
            "loss-train/loss_render_semantic",
            "loss-train/depth_scale",
        ],
        help="Scalar tags to summarize",
    )
    parser.add_argument(
        "--images",
        nargs="*",
        default=[
            "vis/rendered_depth",
            "vis/scaled_da3_depth",
            "vis/rendered_semantics",
        ],
        help="Image tags to report last step for",
    )

    args = parser.parse_args()

    event_file = _find_latest_event_file(args.logdir)

    from tensorboard.backend.event_processing import event_accumulator as ea

    acc = ea.EventAccumulator(
        event_file,
        size_guidance={
            ea.SCALARS: 50000,
            ea.IMAGES: 5000,
        },
    )
    acc.Reload()

    print("event_file:", os.path.basename(event_file), "size:", os.path.getsize(event_file))

    print("\nSCALARS")
    for tag in args.scalars:
        s = _summarize_scalar(acc, tag, args.tail)
        if s is None:
            print(f"- {tag}: MISSING")
            continue
        print(
            f"- {tag}: n={s.n} first(step={s.first_step},v={s.first_value:.4f}) "
            f"last(step={s.last_step},v={s.last_value:.4f}) mean_last_{args.tail}={s.tail_mean:.4f}"
        )

    img_tags = set(acc.Tags().get("images", []))
    print("\nIMAGES")
    for tag in args.images:
        if tag not in img_tags:
            print(f"- {tag}: MISSING")
            continue
        imgs = acc.Images(tag)
        if not imgs:
            print(f"- {tag}: EMPTY")
            continue
        last = imgs[-1]
        print(f"- {tag}: n={len(imgs)} last_step={last.step} w={last.width} h={last.height}")


if __name__ == "__main__":
    main()
