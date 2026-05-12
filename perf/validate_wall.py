#!/usr/bin/env python
"""Force-equivalence check for the new SphericalWallLJ plugin.

Loads the bench calibration GSD, attaches the two walls (HOOMD's
ForceShiftedLJ wall and our custom SphericalWallLJ) one at a time, runs a
single force evaluation with `run(0)`, and compares the per-particle force
arrays. If both match to within numerical tolerance, the plugin replicates
HOOMD's wall exactly.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import hoomd  # noqa: E402

from hoomd_ellipsoid import SphericalWallLJ  # noqa: E402

import nucleus.genome as gn  # noqa: E402
import nucleus.protocol as proto  # noqa: E402
import importlib  # noqa: E402
nrun = importlib.import_module("nucleus.run")


def _find_calib(bench_out: str) -> tuple[str, proto.Protocol]:
    candidates = sorted(glob.glob(os.path.join(bench_out, "data", "*", "calibration_000.gsd")))
    calib = candidates[-1]
    cfg = os.path.join(os.path.dirname(calib), "config.yaml")
    return calib, proto.Protocol(cfg)


def _eval_forces(force_obj, calib_path: str, ptc) -> np.ndarray:
    device = hoomd.device.CPU(notice_level=0)
    sim = hoomd.Simulation(device=device, seed=7)
    sim.create_state_from_gsd(calib_path)
    spb_idx = int(sim.state.N_particles - 1)
    mobile = hoomd.filter.SetDifference(f=hoomd.filter.All(),
                                        g=hoomd.filter.Tags([spb_idx]))
    langevin = hoomd.md.methods.Langevin(filter=mobile, kT=float(ptc.lj_kt))
    nrun._set_langevin_gamma(langevin, gn.BEAD_TYPES, float(ptc.langevin_gamma))
    sim.operations.integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin),
        methods=[langevin],
        forces=[force_obj],
    )
    sim.run(0)
    forces = np.array(force_obj.forces, dtype=np.float64)
    energies = np.array(force_obj.energies, dtype=np.float64)
    return forces, energies


def _build_hoomd_wall(ptc):
    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon)
    r_wca = float(ptc.lj_r_cut) if float(ptc.lj_r_cut) > 0.0 else 2 ** (1 / 6) * sigma
    R_nuc = float(ptc.nucleus_radius)
    d_min = (1.0 - float(ptc.telomere_target_radius_fraction)) * R_nuc
    sigma_telo = d_min / (2 ** (1 / 6))
    eps_telo = float(ptc.telomere_tether_epsilon)
    r_cut_telo = 3.0 * sigma_telo
    walls = [hoomd.wall.Sphere(radius=R_nuc, inside=True, open=False)]
    wall = hoomd.md.external.wall.ForceShiftedLJ(walls=walls)
    wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
    wall.params["spb"] = dict(epsilon=0.0, sigma=sigma, r_cut=0.0)
    wall.params["telo"] = dict(epsilon=eps_telo, sigma=sigma_telo, r_cut=r_cut_telo)
    return wall


def _build_custom_wall(ptc):
    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon)
    r_wca = float(ptc.lj_r_cut) if float(ptc.lj_r_cut) > 0.0 else 2 ** (1 / 6) * sigma
    R_nuc = float(ptc.nucleus_radius)
    d_min = (1.0 - float(ptc.telomere_target_radius_fraction)) * R_nuc
    sigma_telo = d_min / (2 ** (1 / 6))
    eps_telo = float(ptc.telomere_tether_epsilon)
    r_cut_telo = 3.0 * sigma_telo

    eps_per_type, sig_per_type, rcut_per_type = [], [], []
    for t in gn.BEAD_TYPES:
        if t == "spb":
            eps_per_type.append(0.0)
            sig_per_type.append(sigma)
            rcut_per_type.append(0.0)
        elif t == "telo":
            eps_per_type.append(eps_telo)
            sig_per_type.append(sigma_telo)
            rcut_per_type.append(r_cut_telo)
        else:
            eps_per_type.append(eps)
            sig_per_type.append(sigma)
            rcut_per_type.append(r_wca)
    return SphericalWallLJ(
        radius=R_nuc,
        epsilon=eps_per_type,
        sigma=sig_per_type,
        r_cut=rcut_per_type,
    )


def main() -> None:
    bench_out = os.path.join(ROOT, "perf", "bench_baseline")
    calib, ptc = _find_calib(bench_out)
    print(f"[validate-wall] calib: {calib}")

    f_hoomd, e_hoomd = _eval_forces(_build_hoomd_wall(ptc), calib, ptc)
    f_mine, e_mine = _eval_forces(_build_custom_wall(ptc), calib, ptc)

    diff = f_mine - f_hoomd
    max_abs = float(np.abs(diff).max())
    max_rel = float(np.max(np.abs(diff) / (np.abs(f_hoomd) + 1.0e-12)))
    n_nonzero = int(np.sum(np.linalg.norm(f_hoomd, axis=1) > 1.0e-12))

    print(f"  particles with non-zero HOOMD wall force: {n_nonzero}")
    print(f"  max |F_mine - F_hoomd|     = {max_abs:.3e}")
    print(f"  max relative |dF|/|F_hoomd|= {max_rel:.3e}")
    print(f"  mean |F_hoomd|             = {float(np.abs(f_hoomd).mean()):.3e}")
    print(f"  max |E_mine - E_hoomd|     = {float(np.abs(e_mine - e_hoomd).max()):.3e}")
    print(f"  mean |E_hoomd|             = {float(np.abs(e_hoomd).mean()):.3e}")

    if max_abs < 1.0e-9:
        print("OK: forces match within floating-point noise")
    elif max_abs < 1.0e-5:
        print("OK: forces match within numerical tolerance")
    else:
        print("FAIL: forces differ; investigate the math")
        sys.exit(1)


if __name__ == "__main__":
    main()
