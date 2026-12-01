#!/usr/bin/env python3
"""
Progress of a UTR saturation run: variants done, per-worker speed, ETA, stale locks.

Reads <run_dir>/plan.h5, done/, locks/ and progress/ only (never the shard HDF5
files, which workers hold open).

Usage:
    python Analysis/21_utr_saturation/02_status.py --run_dir Res/utr_saturation
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class Progress:
    shard: int
    worker: str
    n_total: int
    n_done: int
    session_start_done: int
    session_started_at: float
    updated_at: float

    @property
    def rate(self) -> float:
        """Variants per second over the current session."""
        elapsed = self.updated_at - self.session_started_at
        return (self.n_done - self.session_start_done) / elapsed if elapsed > 0 else 0.0


def _read_progress(path: Path) -> Progress | None:
    try:
        d = json.loads(path.read_text())
        return Progress(
            shard=int(d["shard"]), worker=str(d["worker"]), n_total=int(d["n_total"]),
            n_done=int(d["n_done"]), session_start_done=int(d["session_start_done"]),
            session_started_at=float(d["session_started_at"]), updated_at=float(d["updated_at"]),
        )
    except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
        return None


def _fmt_duration(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "n/a"
    days, rem = divmod(int(seconds), 86400)
    hours, rem = divmod(rem, 3600)
    return f"{days}d {hours}h {rem // 60}m" if days else f"{hours}h {rem // 60}m"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--plan", default=None, help="Default: <run_dir>/plan.h5")
    p.add_argument("--stale_hours", type=float, default=1.0,
                   help="A locked, unfinished shard with no progress update for this long is stale")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    plan_path = Path(args.plan) if args.plan else run_dir / "plan.h5"
    with h5py.File(plan_path, "r") as hf:
        shard_n_var = hf["shards/n_var"][:].astype(np.int64)
    n_shards = len(shard_n_var)
    total = int(shard_n_var.sum())

    done = {int(f.name.split("_")[1]) for f in (run_dir / "done").glob("shard_*")} if (run_dir / "done").exists() else set()
    locked = {int(f.name.split("_")[1]) for f in (run_dir / "locks").glob("shard_*")} if (run_dir / "locks").exists() else set()
    progress = {
        pr.shard: pr for pr in (_read_progress(f) for f in (run_dir / "progress").glob("shard_*.json"))
        if pr is not None
    } if (run_dir / "progress").exists() else {}

    now = time.time()
    stale_s = args.stale_hours * 3600
    n_done_var = int(shard_n_var[sorted(done)].sum()) if done else 0
    running: list[Progress] = []
    stale: list[tuple[int, str]] = []
    for sid in sorted(locked - done):
        pr = progress.get(sid)
        if pr is not None:
            n_invalid = int(shard_n_var[sid]) - pr.n_total
            n_done_var += pr.n_done + n_invalid
        if pr is None or now - pr.updated_at > stale_s:
            stale.append((sid, pr.worker if pr else "?"))
        else:
            running.append(pr)

    rate = sum(pr.rate for pr in running)
    remaining = total - n_done_var
    eta = remaining / rate if rate > 0 else float("inf")

    print(f"Run: {run_dir}")
    print(f"Variants: {n_done_var:,} / {total:,} ({100 * n_done_var / total:.2f}%)")
    print(f"Shards:   {len(done)} done, {len(running)} running, {len(stale)} stale, "
          f"{n_shards - len(done) - len(running) - len(stale)} pending (of {n_shards})")
    print(f"Speed:    {rate:.2f} variants/s over {len(running)} workers -> ETA {_fmt_duration(eta)}")

    if running:
        print("\nworker                shard    done/total          var/s   last update")
        for pr in sorted(running, key=lambda x: x.worker):
            print(f"{pr.worker:<20} {pr.shard:>6}  {pr.n_done:>8,}/{pr.n_total:<8,}  "
                  f"{pr.rate:>7.2f}   {_fmt_duration(now - pr.updated_at)} ago")
    if stale:
        print(f"\nStale shards (locked, no update for > {args.stale_hours} h):")
        for sid, worker in stale:
            print(f"  shard {sid:05d}  owner {worker}  -> restart that worker (same --worker_id) to resume, "
                  f"or `rm -r {run_dir}/locks/shard_{sid:05d}` to let any worker take it")


if __name__ == "__main__":
    main()
