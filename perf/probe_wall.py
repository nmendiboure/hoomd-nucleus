#!/usr/bin/env python
"""Wall-force micro-benchmark.

Isolate the cost of HOOMD's wall.ForceShiftedLJ vs alternatives to know
whether a custom plugin is worth writing.
"""

from __future__ import annotations

import argparse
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
nrun = importlib.import_module("nucleus.run")


def _find_calib(bench_out: str) -> tuple[str, proto.Protocol]:
    candidates = sorted(glob.glob(os.path.join(bench_out, "data", "*", "calibration_000.gsd")))
    calib = candidates[-1]
    cfg = os.path.join(os.path.dirname(calib), "config.yaml")
    return calib, proto.Protocol(cfg)


def _make_sim_with_walls(calib_path: str, ptc, *, wall_variant: str):
    device = hoomd.device.CPU(notice_level=0)
    sim = hoomd.Simulation(device=device, seed=1019)
    sim.create_state_from_gsd(calib_path)

    group_all = hoomd.filter.All()
    spb_idx = int(sim.state.N_particles - 1)
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=hoomd.filter.Tags([spb_idx]))

    bonds, angles = nrun._make_bond_forces(ptc, smc_k=float(ptc.loops_bond_k))
    pair = nrun._make_pair_force(ptc, include_nucleolus_attraction=True)

    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon)
    r_wca = float(ptc.lj_r_cut)
    R_nuc = float(ptc.nucleus_radius)
    walls_geom = [hoomd.wall.Sphere(radius=R_nuc, inside=True, open=False)]

    if wall_variant == "full":
        # The current production wall: per-type, extended LJ for telos.
        wall = nrun._make_wall_force(ptc)
        forces = [bonds, angles, pair, wall]
    elif wall_variant == "wca-only":
        # Same wall class but only the default WCA, no telo extension.
        wall = hoomd.md.external.wall.ForceShiftedLJ(walls=walls_geom)
        wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
        forces = [bonds, angles, pair, wall]
    elif wall_variant == "lj-only":
        # hoomd.md.external.wall.LJ (not force-shifted) — different math, similar cost.
        wall = hoomd.md.external.wall.LJ(walls=walls_geom)
        wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
        forces = [bonds, angles, pair, wall]
    elif wall_variant == "no-wall":
        forces = [bonds, angles, pair]
    elif wall_variant == "custom":
        from hoomd_ellipsoid import SphericalWallLJ
        d_min = (1.0 - float(ptc.telomere_target_radius_fraction)) * R_nuc
        sigma_telo = d_min / (2 ** (1 / 6))
        eps_telo = float(ptc.telomere_tether_epsilon)
        r_cut_telo = 3.0 * sigma_telo
        eps_per_type, sig_per_type, rcut_per_type = [], [], []
        for t in gn.BEAD_TYPES:
            if t == "spb":
                eps_per_type.append(0.0); sig_per_type.append(sigma); rcut_per_type.append(0.0)
            elif t == "telo":
                eps_per_type.append(eps_telo); sig_per_type.append(sigma_telo); rcut_per_type.append(r_cut_telo)
            else:
                eps_per_type.append(eps); sig_per_type.append(sigma); rcut_per_type.append(r_wca)
        wall = SphericalWallLJ(radius=R_nuc, epsilon=eps_per_type, sigma=sig_per_type, r_cut=rcut_per_type)
        forces = [bonds, angles, pair, wall]
    else:
        raise ValueError(wall_variant)

    langevin = hoomd.md.methods.Langevin(filter=group_mobile, kT=float(ptc.lj_kt))
    nrun._set_langevin_gamma(langevin, gn.BEAD_TYPES, float(ptc.langevin_gamma))

    sim.operations.integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin),
        methods=[langevin],
        forces=forces,
    )
    sim.state.thermalize_particle_momenta(filter=group_mobile, kT=float(ptc.lj_kt))
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-out", default=os.path.join(ROOT, "perf", "bench_out"))
    ap.add_argument("--n-steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=2000)
    args = ap.parse_args()

    calib, ptc = _find_calib(args.bench_out)
    print(f"[wallprobe] calib: {calib}")
    for variant in ["full", "wca-only", "lj-only", "no-wall", "custom"]:
        sim = _make_sim_with_walls(calib, ptc, wall_variant=variant)
        sim.run(args.warmup)
        t0 = time.time()
        sim.run(args.n_steps)
        dt = time.time() - t0
        print(f"[wallprobe] {variant:10s}: {dt:.2f} s | {args.n_steps/dt:7.1f} steps/s")


if __name__ == "__main__":
    main()
