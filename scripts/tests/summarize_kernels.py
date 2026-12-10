#!/usr/bin/env python3
"""Summarize an msprof trace: rank device kernels by total time.

Accepts either a msprof output directory (searches for kernel_details.csv) or
the CSV path itself. Prints total kernel time, the serialization proxy
(sum-of-kernel-time / wall-time of the busiest device) and the top kernels.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict


def find_csv(root: str) -> list[str]:
    hits: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith("kernel_details.csv"):
                hits.append(os.path.join(dirpath, name))
    return hits


def summarize(path: str) -> None:
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f"[kernels] {path}: empty")
        return
    cols = {c.lower(): c for c in rows[0].keys()}

    def pick(*names: str) -> str | None:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    c_name = pick("name", "kernel_name", "op_name")
    c_time = pick("duration(us)", "duration_us", "task_duration")
    c_dev = pick("device_id", "deviceid")
    c_start = pick("start_time(us)", "start_time", "task_start")
    if not c_name or not c_time:
        print(f"[kernels] {path}: unexpected columns {list(rows[0].keys())[:8]}")
        return

    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # name -> [us, count]
    dev_wall: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        try:
            dur = float(r[c_time] or 0.0)
        except ValueError:
            continue
        name = (r[c_name] or "?").split("_")[0]
        agg[name][0] += dur
        agg[name][1] += 1.0
        if c_dev:
            dev_wall[r[c_dev]].append(dur)

    total = sum(v[0] for v in agg.values())
    print(f"[kernels] file      : {path}")
    print(f"[kernels] rows      : {len(rows)}")
    print(f"[kernels] kernel time: {total / 1000.0:.1f} ms")
    if dev_wall:
        busiest = max(dev_wall.values(), key=sum)
        print(f"[kernels] busiest dev kernel time: {sum(busiest) / 1000.0:.1f} ms")
    print(f"[kernels] distinct  : {len(agg)}")
    print()
    print(f"{'kernel':<42}{'total ms':>12}{'calls':>10}{'%':>7}{'avg us':>10}")
    for name, (us, cnt) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:20]:
        print(f"{name[:42]:<42}{us / 1000.0:>12.1f}{int(cnt):>10}"
              f"{100.0 * us / total:>7.1f}{(us / cnt):>10.1f}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    target = sys.argv[1]
    files = [target] if target.endswith(".csv") else find_csv(target)
    if not files:
        print(f"[kernels] no kernel_details.csv under {target}")
        return
    for path in sorted(files)[:2]:
        summarize(path)


if __name__ == "__main__":
    main()
