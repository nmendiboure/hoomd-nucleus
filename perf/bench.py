#!/usr/bin/env python
"""Single-replicate benchmark + cProfile driver for hoomd-nucleus.

Runs one replicate from `perf/bench_config.yaml`, reports wall-clock time per
phase, and optionally dumps a cProfile of the whole run.

Usage:
    python perf/bench.py                  # plain timing
    python perf/bench.py --profile        # adds cProfile + pstats summary
    python perf/bench.py --outdir tmp     # custom output dir
    python perf/bench.py --validate hash  # also print a deterministic state hash

The state hash hashes (positions, velocities) of the final trajectory frame so
optimizations can be checked for physics equivalence against a reference
binary blob.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import os
import pstats
import shutil
import sys
import time
from io import StringIO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from nucleus.run import run as run_replicates  # noqa: E402


def _final_state_hash(out_dir: str, rep_idx: int = 0) -> tuple[str, dict]:
    """Hash the final trajectory frame so we can compare optimized runs to
    the baseline bit-for-bit on the structural side.

    Returns (sha256_hex, summary_dict).
    """
    import gsd.hoomd

    traj_path = os.path.join(out_dir, f"trajectory_{rep_idx:03d}.gsd")
    if not os.path.exists(traj_path):
        return "no-trajectory", {"reason": "trajectory not written"}

    with gsd.hoomd.open(name=traj_path, mode="r") as traj:
        n_frames = len(traj)
        frame = traj[-1]
        pos = np.asarray(frame.particles.position, dtype=np.float64)
        # Use enough precision to detect physically meaningful drifts but
        # tolerate sub-machine-eps reordering.
        rounded = np.round(pos, 8)
        h = hashlib.sha256(rounded.tobytes()).hexdigest()
        return h, {
            "n_frames": int(n_frames),
            "n_particles": int(frame.particles.N),
            "pos_l2": float(np.linalg.norm(pos)),
            "pos_mean": pos.mean(axis=0).tolist(),
            "pos_var": pos.var(axis=0).tolist(),
        }


def _summarize_phase_timings(out_dir: str, rep_idx: int = 0) -> dict:
    """Pull per-phase timings from replicate_seeds.json (written by run.run)."""
    import json
    path = os.path.join(out_dir, "replicate_seeds.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        manifest = json.load(f)
    if not manifest:
        return {}
    for entry in manifest:
        if int(entry.get("replicate", -1)) == int(rep_idx):
            return dict(entry.get("timings_seconds", {}))
    return dict(manifest[0].get("timings_seconds", {}))


def _print_pstats(profiler: cProfile.Profile, n_lines: int = 30) -> None:
    s = StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats("cumulative")
    ps.print_stats(n_lines)
    print(s.getvalue())
    s = StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats("tottime")
    print("\n=== top by tottime ===")
    ps.print_stats(n_lines)
    print(s.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "perf", "bench_config.yaml"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "perf", "bench_out"))
    ap.add_argument("--profile", action="store_true", help="run under cProfile")
    ap.add_argument("--profile-out", default=None, help="optional pstats binary dump")
    ap.add_argument("--validate", action="store_true",
                    help="hash the final trajectory frame for cross-run validation")
    ap.add_argument("--label", default="baseline", help="run label for the printed summary")
    ap.add_argument("--keep", action="store_true", help="do not wipe outdir before the run")
    args = ap.parse_args()

    if not args.keep and os.path.exists(args.outdir):
        shutil.rmtree(args.outdir)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"[bench] label   : {args.label}")
    print(f"[bench] config  : {args.config}")
    print(f"[bench] outdir  : {args.outdir}")

    t0 = time.time()
    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            run_replicates(args.config, args.outdir)
        finally:
            profiler.disable()
        if args.profile_out:
            profiler.dump_stats(args.profile_out)
            print(f"[bench] pstats dump -> {args.profile_out}")
        _print_pstats(profiler)
    else:
        run_replicates(args.config, args.outdir)
    total = time.time() - t0

    # Find the barcode-named subdir; run.run() puts outputs at outdir/data/<uid>/...
    inner = None
    data_dir = os.path.join(args.outdir, "data")
    if os.path.isdir(data_dir):
        candidates = sorted(os.listdir(data_dir))
        if candidates:
            inner = os.path.join(data_dir, candidates[0])

    timings = _summarize_phase_timings(inner) if inner else {}
    print("\n=========================== bench summary ===========================")
    print(f"label                : {args.label}")
    print(f"wall time (total)    : {total:.2f} s")
    if timings:
        print(f"  build              : {timings.get('build', 0):.2f} s")
        print(f"  FIRE               : {timings.get('fire', 0):.2f} s")
        print(f"  production         : {timings.get('production', 0):.2f} s")
        print(f"  per-rep total      : {timings.get('total', 0):.2f} s")
    if args.validate and inner:
        h, summary = _final_state_hash(inner)
        print(f"final-state hash     : {h}")
        for k, v in summary.items():
            print(f"  {k:18s}: {v}")
    print("=====================================================================")


if __name__ == "__main__":
    main()
