#!/usr/bin/env python
"""Per-force timing probe.

Recreates the exact production simulation, then disables one force at a time
to measure its individual cost. Each run uses the calibrated state from the
baseline benchmark, runs N_STEPS production steps, and reports steps/sec.

Use after `perf/bench.py` has produced perf/bench_out/data/<uid>/calibration_000.gsd
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import hoomd  # noqa: E402
import nucleus.genome as gn  # noqa: E402
import nucleus.protocol as proto  # noqa: E402
import importlib  # noqa: E402
nrun = importlib.import_module("nucleus.run")  # avoid name shadowing on `run`
from hoomd_ellipsoid import EllipsoidConfinement  # noqa: E402


def _find_calib(bench_out: str) -> tuple[str, proto.Protocol]:
    """Locate the calibration GSD + reload the matching Protocol."""
    candidates = sorted(glob.glob(os.path.join(bench_out, "data", "*", "calibration_000.gsd")))
    if not candidates:
        raise FileNotFoundError(
            f"No calibration_000.gsd under {bench_out}/data/*/. Run perf/bench.py first."
        )
    calib = candidates[-1]
    cfg = os.path.join(os.path.dirname(calib), "config.yaml")
    ptc = proto.Protocol(cfg)
    return calib, ptc


def _make_sim(calib_path: str, ptc: proto.Protocol, *, drop: set[str]):
    """Build the same production Simulation as run.py, then remove force(s)
    named in `drop`. Names mirror the keys returned by _force_set_names below.
    """
    device = hoomd.device.CPU(notice_level=0)
    sim = hoomd.Simulation(device=device, seed=1019)
    sim.create_state_from_gsd(calib_path)

    group_all = hoomd.filter.All()
    spb_idx = int(sim.state.N_particles - 1)
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=hoomd.filter.Tags([spb_idx]))

    # Same force factories as run.py.
    forces = []
    bonds, angles = nrun._make_bond_forces(ptc, smc_k=float(ptc.loops_bond_k))
    pair = nrun._make_pair_force(ptc, include_nucleolus_attraction=True)
    wall = nrun._make_wall_force(ptc)
    ellipsoid = nrun._make_custom_fields(ptc)

    name_to_obj = {
        "bonds": bonds,
        "angles": angles,
        "pair": pair,
        "wall": wall,
    }
    if ellipsoid:
        name_to_obj["ellipsoid"] = ellipsoid[0]

    for name, obj in name_to_obj.items():
        if name not in drop:
            forces.append(obj)

    langevin = hoomd.md.methods.Langevin(filter=group_mobile, kT=float(ptc.lj_kt))
    nrun._set_langevin_gamma(langevin, gn.BEAD_TYPES, float(ptc.langevin_gamma))

    sim.operations.integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin),
        methods=[langevin],
        forces=forces,
    )
    sim.state.thermalize_particle_momenta(filter=group_mobile, kT=float(ptc.lj_kt))
    return sim


def _force_set_names() -> list[str]:
    return ["bonds", "angles", "pair", "wall", "ellipsoid"]


def _time_run(sim, n_steps: int, warmup: int) -> float:
    if warmup > 0:
        sim.run(warmup)
    t0 = time.time()
    sim.run(n_steps)
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-out", default=os.path.join(ROOT, "perf", "bench_out"))
    ap.add_argument("--n-steps", type=int, default=10000, help="timed steps per run")
    ap.add_argument("--warmup", type=int, default=2000, help="ignored steps before timing")
    args = ap.parse_args()

    calib, ptc = _find_calib(args.bench_out)
    print(f"[probe] calibration : {calib}")
    print(f"[probe] particles   : building sim to inspect...")

    # Full ALL-forces baseline.
    sim = _make_sim(calib, ptc, drop=set())
    N = int(sim.state.N_particles)
    print(f"[probe] particles   : {N}")
    print(f"[probe] warming up  : {args.warmup} steps")
    print(f"[probe] timed steps : {args.n_steps} steps per run")

    all_forces = _force_set_names()
    runs: list[tuple[str, float]] = []

    # 1. Baseline (all forces).
    print("\n[probe] --- full force set ---")
    t = _time_run(sim, args.n_steps, args.warmup)
    sps_full = args.n_steps / t
    print(f"[probe] full         : {t:.2f} s | {sps_full:7.1f} steps/s")
    runs.append(("full", t))

    # 2. Drop each force individually.
    for name in all_forces:
        sim = _make_sim(calib, ptc, drop={name})
        t = _time_run(sim, args.n_steps, args.warmup)
        sps = args.n_steps / t
        delta = (1.0 / sps_full - 1.0 / sps) * args.n_steps  # negative -> force was a real cost
        cost_ms_per_step = (1.0 / sps_full - 1.0 / sps) * 1000.0
        print(f"[probe] drop {name:9s}: {t:.2f} s | {sps:7.1f} steps/s | "
              f"force cost ~ {-cost_ms_per_step*1000:+.0f} us/step")
        runs.append((f"drop_{name}", t))

    # 3. Bare integrator (drop everything).
    sim = _make_sim(calib, ptc, drop=set(all_forces))
    t = _time_run(sim, args.n_steps, args.warmup)
    sps = args.n_steps / t
    print(f"[probe] no forces    : {t:.2f} s | {sps:7.1f} steps/s  (Langevin + nlist only)")
    runs.append(("no_forces", t))


if __name__ == "__main__":
    main()
