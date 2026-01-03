#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path


def _latest_event_file(logdir: Path) -> Path | None:
    event_files = sorted(logdir.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return event_files[0] if event_files else None


def _fmt(v) -> str:
    try:
        fv = float(v)
    except Exception:
        return str(v)
    if abs(fv) >= 1000:
        return f"{fv:,.3f}"
    return f"{fv:.6f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Print latest TensorBoard scalar values periodically.")
    ap.add_argument("--logdir", type=str, required=True, help="TensorBoard logdir (folder containing run subdirs)")
    ap.add_argument(
        "--include",
        type=str,
        default=r"^(loss|metrics).*$",
        help="Regex for scalar tags to include (default: '^(loss|metrics).*$')",
    )
    ap.add_argument("--interval", type=float, default=10.0, help="Polling interval seconds")
    ap.add_argument("--top", type=int, default=50, help="Max number of scalars to print")
    ap.add_argument("--run", type=str, default=None, help="Optional specific run subdir name under logdir")
    ap.add_argument("--once", action="store_true", help="Print once and exit")
    args = ap.parse_args()

    logdir = Path(args.logdir).expanduser().resolve()
    if args.run is not None:
        logdir = (logdir / args.run).resolve()

    # Make tmux-friendly: line-buffer stdout if possible.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    print(f"[monitor] watching: {logdir}", flush=True)

    include_re = re.compile(args.include)

    # Import lazily so the script can be present without tensorboard installed.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # type: ignore

    last_seen = {}

    while True:
        ev_file = _latest_event_file(logdir)
        if ev_file is None:
            print(f"[monitor] no event files under: {logdir}", flush=True)
            time.sleep(args.interval)
            continue

        acc = EventAccumulator(str(ev_file), size_guidance={"scalars": 20000})
        try:
            acc.Reload()
        except Exception as e:
            print(f"[monitor] reload failed: {e}", flush=True)
            time.sleep(args.interval)
            continue

        tags = [t for t in acc.Tags().get("scalars", []) if include_re.search(t)]
        tags = sorted(tags)

        rows = []
        for t in tags:
            events = acc.Scalars(t)
            if not events:
                continue
            e = events[-1]
            step = int(e.step)
            val = e.value

            prev = last_seen.get(t)
            last_seen[t] = (step, float(val))

            if prev is None:
                delta = ""
            else:
                prev_step, prev_val = prev
                if step == prev_step:
                    delta = ""
                else:
                    delta = f" (Δ {_fmt(float(val) - float(prev_val))})"

            rows.append((t, step, float(val), delta))

        # Heuristic: show total loss first if present.
        def sort_key(r):
            t = r[0]
            if t.endswith("/loss") or t == "loss":
                return (0, t)
            if "loss" in t:
                return (1, t)
            return (2, t)

        rows = sorted(rows, key=sort_key)[: int(args.top)]

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{ts}] event={ev_file.parent.name}/{ev_file.name}", flush=True)
        for t, step, val, delta in rows:
            print(f"  {t:40s} step={step:7d}  val={_fmt(val)}{delta}", flush=True)

        if args.once:
            return

        time.sleep(args.interval)


if __name__ == "__main__":
    # Best-effort: enable unbuffered behavior if honored by the environment.
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
