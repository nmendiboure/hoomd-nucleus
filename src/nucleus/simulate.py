"""
Main simulation driver for the mitotic yeast nucleus.

Pipeline
--------
I.   Load Protocol from YAML
II.  Build HOOMD snapshot (Rabl configuration, random walk init)
III. FIRE energy minimization (remove steric overlaps)
IV.  Langevin equilibration (discarded, not saved)
V.   Langevin production run (GSD snapshots saved)
VI.  Hi-C extraction from trajectory
VII. Save ensemble of individual maps (.npy) for Genomatch

The UID-based caching from hoomd-meiosis is preserved:
  - If data/{uid}/calibration.gsd exists, FIRE is skipped.
  - If data/{uid}/trajectory.gsd exists, production run is skipped.
This allows resuming interrupted runs and comparing parameters.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import hoomd
import hoomd.md
import gsd.hoomd

from .protocol import Protocol
from .genome  import get_index_groups, total_n_beads
from .build   import build_snapshot
from .forces  import setup_forces, setup_forces_soft
from .custom  import DisplayBar, HDF5Writer, RadiusOfGyrationLogger
from .hic     import compute_hic_ensemble, extract_ensemble_maps, save_ensemble
from .methods import make_blender_sphere


def run(config_path: str, base_dir: str = "data"):
    """
    Full simulation pipeline from YAML config to Hi-C ensemble.

    Parameters
    ----------
    config_path : path to config.yaml
    base_dir    : root directory for outputs (default: "data/")
    """

    # ── I. Protocol ───────────────────────────────────────────────────────────
    ptc = Protocol(config_path)
    print(f"\n{'─'*60}")
    print(f"  hoomd-nucleus  |  uid: {ptc.uid}")
    print(f"  bin_size:      {ptc.bin_size} bp/bead")
    print(f"  nucleus R:     {ptc.nucleus_radius} σ")
    print(f"  k_angle:       {ptc.k_angle} kT")
    print(f"  ε_nucleolus:   {ptc.epsilon_nucleolus} kT")
    print(f"  τ_phys:        {ptc.tau_phys:.3e} s/step")
    print(f"{'─'*60}\n")

    out_dir = Path(base_dir) / ptc.uid
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config to output dir for reproducibility
    shutil.copy(config_path, out_dir / "config.yaml")

    initial_gsd = out_dir / "initial.gsd"
    cal_gsd     = out_dir / "calibration.gsd"
    traj_gsd    = out_dir / "trajectory.gsd"
    hic_npy     = out_dir / "hic_ensemble.npy"
    hic5_npy    = out_dir / "hic_mean.npy"
    rg_log      = out_dir / "nucleolus_rg.log"

    # ── II. Build snapshot ────────────────────────────────────────────────────
    frame, table, groups, n_bins = build_snapshot(ptc)
    if not initial_gsd.exists():
        with gsd.hoomd.open(str(initial_gsd), "w") as f:
            f.append(frame)
        print(f"  Initial snapshot saved → {initial_gsd}")

    spb_idx = total_n_beads(ptc.bin_size)   # last particle is the SPB

    if ptc.blender:
        sphere_obj = out_dir / f"sphere_{ptc.nucleus_radius:.1f}.obj"
        if not sphere_obj.exists():
            make_blender_sphere(ptc.nucleus_radius, str(sphere_obj))

    # ── HOOMD device setup ────────────────────────────────────────────────────
    # Try GPU first, fall back to CPU silently (same pattern as hoomd-meiosis)
    try:
        device = hoomd.device.GPU(notice_level=ptc.notice_level)
        print("Using GPU device")
    except Exception:
        device = hoomd.device.CPU(notice_level=ptc.notice_level)
        print("Using CPU device")

    sim = hoomd.Simulation(device=device, seed=ptc.seed)

    if cal_gsd.exists():
        print(f"Found calibration.gsd for uid={ptc.uid} — skipping FIRE.")
        sim.create_state_from_gsd(str(cal_gsd), frame=-1)
    else:
        sim.create_state_from_snapshot(frame)
        # ── III. FIRE energy minimization ─────────────────────────────────────
        _fire_minimize(sim, ptc, groups, spb_idx)
        # Save calibrated state
        hoomd.write.GSD.write(state=sim.state, filename=str(cal_gsd))
        print(f"  FIRE done → {cal_gsd}")

    if traj_gsd.exists():
        print(f"Found trajectory.gsd for uid={ptc.uid} — skipping production run.")
    else:
        # ── IV+V. Equilibration then production ───────────────────────────────
        _production_run(sim, ptc, groups, spb_idx, str(traj_gsd), str(rg_log))
        print(f"  Production done → {traj_gsd}")

    # ── VI. Hi-C extraction ───────────────────────────────────────────────────
    if hic_npy.exists():
        print(f"Found hic_ensemble.npy — skipping extraction.")
    else:
        print("Extracting Hi-C ensemble from trajectory …")
        maps = extract_ensemble_maps(
            str(traj_gsd), table, n_bins,
            cutoff=ptc.hic_cutoff,
            skip=1,   # use all production frames
        )
        mean_map = maps.astype(np.float32).mean(axis=0)

        save_ensemble(maps, str(hic_npy))
        np.save(str(hic5_npy), mean_map)
        print(f"  Mean Hi-C saved → {hic5_npy}")

    print(f"\n  Done. All outputs in:  {out_dir}\n")
    return out_dir


# ──────────────────────────────────────────────────────────────────────────────
# FIRE minimization
# ──────────────────────────────────────────────────────────────────────────────

def _fire_minimize(
    sim: hoomd.Simulation,
    ptc: Protocol,
    groups: dict,
    spb_idx: int,
):
    """
    Remove steric overlaps with FIRE (Fast Inertial Relaxation Engine).

    The SPB particle is included in the freeze filter so it doesn't move.
    All chromatin beads are minimized simultaneously.
    """
    import hoomd.filter

    all_filter  = hoomd.filter.All()
    spb_filter  = hoomd.filter.Tags([spb_idx])
    chrom_filter= hoomd.filter.SetDifference(all_filter, spb_filter)

    # ── Pass 1: Soft Gaussian pair potential ──────────────────────────────────
    # Bounded at r=0, so initial overlaps cannot create force spikes. This
    # gets pairs roughly to ~σ separation without stressing FENE bonds.
    forces_soft = setup_forces_soft(sim, ptc, groups)

    fire_soft = hoomd.md.minimize.FIRE(
        dt          = ptc.dt_fire,
        force_tol   = 1e-2,
        angmom_tol  = 1e-2,
        energy_tol  = 1e-7,
        forces      = forces_soft,
        methods     = [hoomd.md.methods.DisplacementCapped(
            filter               = chrom_filter,
            maximum_displacement = 0.05,
        )],
    )
    sim.operations.integrator = fire_soft

    print(f"  FIRE pass 1 (soft DPD): {ptc.n_fire_blocks} × {ptc.n_fire_steps} steps")
    for block in range(ptc.n_fire_blocks):
        sim.run(ptc.n_fire_steps)
        if fire_soft.converged:
            print(f"    soft phase converged at block {block + 1}/{ptc.n_fire_blocks}")
            break
    else:
        print(f"    soft phase did not converge — proceeding to WCA pass anyway.")

    sim.operations.integrator = None

    # Diagnostic: report the worst-case bond and pair distances *before*
    # switching to the hard WCA pair potential. If min_pair < ~0.9σ the WCA
    # pass will likely blow up — surface this so the failure mode is obvious.
    _report_state(sim, spb_idx, label="after pass 1")

    # ── Pass 2: Real WCA pair potential ───────────────────────────────────────
    # Now that pairs are well separated, the hard WCA can converge without
    # blowing up the bonds. Use a smaller displacement cap for stability and
    # the equilibration timestep so the result is consistent with production.
    forces_hard = setup_forces(sim, ptc, groups)

    fire_hard = hoomd.md.minimize.FIRE(
        dt          = ptc.dt_langevin,
        force_tol   = 1e-2,
        angmom_tol  = 1e-2,
        energy_tol  = 1e-7,
        forces      = forces_hard,
        methods     = [hoomd.md.methods.DisplacementCapped(
            filter               = chrom_filter,
            maximum_displacement = 0.01,
        )],
    )
    sim.operations.integrator = fire_hard

    print(f"  FIRE pass 2 (WCA):      {ptc.n_fire_blocks} × {ptc.n_fire_steps} steps")
    for block in range(ptc.n_fire_blocks):
        sim.run(ptc.n_fire_steps)
        if fire_hard.converged:
            print(f"    WCA converged at block {block + 1}/{ptc.n_fire_blocks}")
            break
    else:
        print(f"    WARNING: WCA FIRE did not converge in {ptc.n_fire_blocks} blocks.")

    sim.operations.integrator = None


def _report_state(sim: hoomd.Simulation, spb_idx: int, label: str = ""):
    """
    Print min inter-bead distance and max bond length from the current state.

    Used as a diagnostic between FIRE passes: if the soft pre-relaxation
    leaves any pair below ~0.9σ, the hard WCA pass that follows will
    almost certainly blow up the FENE backbone bonds.
    """
    snap = sim.state.get_snapshot()
    if not snap.communicator.rank == 0:
        return
    pos     = np.asarray(snap.particles.position)
    bond_g  = np.asarray(snap.bonds.group)
    bond_id = np.asarray(snap.bonds.typeid)
    bond_ts = list(snap.bonds.types)

    # Max bond length (separated by bond type for clarity)
    max_per_type = {}
    for tid, name in enumerate(bond_ts):
        mask = bond_id == tid
        if mask.sum() == 0:
            continue
        d = np.linalg.norm(pos[bond_g[mask, 0]] - pos[bond_g[mask, 1]], axis=1)
        max_per_type[name] = float(d.max())

    # Min inter-bead distance excluding the SPB (whose tethers are special).
    # Brute force is fine here — runs once between FIRE passes.
    keep = np.arange(pos.shape[0]) != spb_idx
    p    = pos[keep]
    n    = p.shape[0]
    chunk = 4096
    min_d = np.inf
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        diff = p[i0:i1, None, :] - p[None, :, :]
        d2   = (diff * diff).sum(-1)
        # mask self-distances within this chunk
        for k in range(i0, i1):
            d2[k - i0, k] = np.inf
        m = float(np.sqrt(d2.min()))
        if m < min_d:
            min_d = m

    print(f"    [diag {label}] min pair dist = {min_d:.3f} σ")
    for name, m in max_per_type.items():
        print(f"    [diag {label}] max '{name}' bond = {m:.3f} σ")


# ──────────────────────────────────────────────────────────────────────────────
# Production run (equilibration + sampling)
# ──────────────────────────────────────────────────────────────────────────────

def _production_run(
    sim: hoomd.Simulation,
    ptc: Protocol,
    groups: dict,
    spb_idx: int,
    traj_path: str,
    rg_log_path: str,
):
    """
    Langevin dynamics: equilibration (discarded) + production (saved to GSD).

    Two Langevin methods are used — same architecture as hoomd-meiosis:
      - chrom_filter  : standard Langevin (all chromatin beads)
      - telo_filter   : RATTLE on sphere surface (telomere anchoring)
      - SPB           : excluded from all methods (high mass → effectively frozen)
    """
    import hoomd.filter

    all_filter  = hoomd.filter.All()
    spb_filter  = hoomd.filter.Tags([spb_idx])
    telo_filter = hoomd.filter.Tags(groups["telomere"].tolist())
    chrom_filter= hoomd.filter.SetDifference(
        hoomd.filter.SetDifference(all_filter, spb_filter),
        telo_filter,
    )

    forces = setup_forces(sim, ptc, groups)

    # Telomeres constrained to the sphere surface (nuclear envelope anchoring)
    sphere_manifold = hoomd.md.manifold.Sphere(r=ptc.nucleus_radius - 0.5)

    integrator = hoomd.md.Integrator(
        dt     = ptc.dt_langevin,
        forces = forces,
        methods= [
            # Non-telomere chromatin: free Langevin (overdamped Brownian)
            hoomd.md.methods.Langevin(filter=chrom_filter, kT=1.0),
            # Telomeres: RATTLE constraint to sphere surface
            # kT=1.0 keeps them thermalized while on the manifold
            hoomd.md.methods.rattle.Langevin(
                filter              = telo_filter,
                kT                  = 1.0,
                manifold_constraint = sphere_manifold,
                tolerance           = 1e-6,
            ),
        ],
    )
    sim.operations.integrator = integrator

    # ── IV. Equilibration (no output) ─────────────────────────────────────────
    print(f"  Equilibration: {ptc.n_equil_steps:,} steps …")
    bar_equil = DisplayBar(ptc.n_equil_steps)
    bar_updater = hoomd.update.CustomUpdater(
        trigger=hoomd.trigger.Periodic(5_000),
        action=bar_equil,
    )
    sim.operations.updaters.append(bar_updater)
    sim.run(ptc.n_equil_steps)
    sim.operations.updaters.remove(bar_updater)

    # ── V. Production run (save GSD) ─────────────────────────────────────────
    print(f"  Production:    {ptc.n_sample_steps:,} steps (every {ptc.sample_period} steps saved) …")

    gsd_writer = hoomd.write.GSD(
        filename = traj_path,
        trigger  = hoomd.trigger.Periodic(ptc.sample_period),
        mode     = "wb",
    )
    sim.operations.writers.append(gsd_writer)

    # Log nucleolus Rg for calibration monitoring
    rdna_indices = groups["rDNA"]
    rg_logger    = RadiusOfGyrationLogger(rdna_indices, rg_log_path)
    rg_updater   = hoomd.update.CustomUpdater(
        trigger=hoomd.trigger.Periodic(ptc.sample_period),
        action  =rg_logger,
    )
    sim.operations.updaters.append(rg_updater)

    bar_prod = DisplayBar(ptc.n_sample_steps)
    bar_updater2 = hoomd.update.CustomUpdater(
        trigger=hoomd.trigger.Periodic(5_000),
        action=bar_prod,
    )
    sim.operations.updaters.append(bar_updater2)

    sim.run(ptc.n_sample_steps)

    # Flush and close writers
    sim.operations.writers.remove(gsd_writer)
    sim.operations.updaters.remove(rg_updater)
    sim.operations.updaters.remove(bar_updater2)