from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import time
from collections import deque

import gsd.hoomd
import hoomd
import numpy as np

import nucleus.build as build
import nucleus.genome as gn
import nucleus.custom as cm
import nucleus.hic as hic
import nucleus.loops as loops_mod
import nucleus.methods as md
import nucleus.protocol as protocol
from nucleus._log import COMM, RANK, SIZE, info, warn

from hoomd_ellipsoid import EllipsoidConfinement

# --- MPI dispatch tags -----------------------------------------------------
# Worker -> master "give me work"; master -> worker "rep idx or None==stop";
# worker -> master "result payload". Distinct integer tags keep the master's
# select-style loop unambiguous.
_TAG_REQUEST = 11
_TAG_WORK = 12
_TAG_RESULT = 13

# Internal constants for the loop harmonic bonds.
_LOOPS_BOND_R0 = 1.0
_SEED_NAMESPACE = "hoomd-nucleus-independent-fire-v1"
_HOOMD_SEED_MAX = 65535


# --- Force factories -------------------------------------------------------

def _make_bond_forces(ptc, smc_k: float = 0.0):
    """Create topology forces. All bonds are harmonic; uncrossability is
    handled by the WCA pair force, not by a divergent bond well.

    smc bonds may already be present in the initial GSD: their stiffness is
    set explicitly so FIRE can use k=0 during the core phase and k=target
    in the full phase / production phase.
    """
    harmonic_bonds = hoomd.md.bond.Harmonic()
    harmonic_bonds.params["backbone"] = dict(k=float(ptc.k_backbone), r0=float(ptc.r0_backbone))
    harmonic_bonds.params["cen_spb"] = dict(k=float(ptc.k_cen_spb), r0=float(ptc.r0_cen_spb))
    harmonic_bonds.params["smc"] = dict(k=float(smc_k), r0=_LOOPS_BOND_R0)

    harmonic_angles = hoomd.md.angle.Harmonic()
    harmonic_angles.params["backbone"] = dict(k=float(ptc.k_angle), t0=float(ptc.r0_angle))

    return harmonic_bonds, harmonic_angles


def _make_pair_force(ptc, include_nucleolus_attraction: bool, epsilon_scale: float = 1.0):
    """ForceShiftedLJ pair force. `epsilon_scale` softens the WCA repulsion
    during the FIRE core phase so residual build-time overlaps relax without
    punching particles through the wall (polychrom-style soft start).
    """
    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon) * float(epsilon_scale)
    r_wca = float(ptc.lj_r_cut) if float(ptc.lj_r_cut) > 0.0 else 2 ** (1 / 6) * sigma

    nlist = hoomd.md.nlist.Cell(buffer=float(ptc.nlist_buffer), exclusions=[])
    pair = hoomd.md.pair.ForceShiftedLJ(nlist=nlist, default_r_cut=r_wca)

    for i, t1 in enumerate(gn.BEAD_TYPES):
        for t2 in gn.BEAD_TYPES[i:]:
            pair.params[(t1, t2)] = dict(epsilon=eps, sigma=sigma)
            pair.r_cut[(t1, t2)] = r_wca

    if include_nucleolus_attraction:
        for i, t1 in enumerate(gn.NUCLEOLAR_TYPES):
            for t2 in gn.NUCLEOLAR_TYPES[i:]:
                pair.params[(t1, t2)] = dict(epsilon=float(ptc.epsilon_nucleolus), sigma=sigma)
                pair.r_cut[(t1, t2)] = float(ptc.r_cut_nucleolus)
        for chrom_type in gn.NON_NUCLEOLAR_CHROMATIN_TYPES:
            for nuc_type in gn.NUCLEOLAR_TYPES:
                pair.params[(chrom_type, nuc_type)] = dict(
                    epsilon=float(ptc.epsilon_chromatin_nucleolus), sigma=sigma,
                )
                pair.r_cut[(chrom_type, nuc_type)] = float(ptc.r_cut_chromatin_nucleolus)

    return pair


def _make_wall_force(ptc):
    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon)
    r_wca = float(ptc.lj_r_cut) if float(ptc.lj_r_cut) > 0.0 else 2 ** (1 / 6) * sigma

    walls = [hoomd.wall.Sphere(radius=float(ptc.nucleus_radius), inside=True, open=False)]
    wall = hoomd.md.external.wall.ForceShiftedLJ(walls=walls)
    wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
    wall.params["spb"] = dict(epsilon=0.0, sigma=sigma, r_cut=0.0)
    return wall


def _make_custom_fields(ptc):
    """Return the native ellipsoidal confinement force, or [] if off.

    Implemented by the hoomd_ellipsoid C++/CUDA plugin: an analytical
    anchor that pulls rDNA-typed beads (genomic chain + off-chain copies)
    into the nucleolar ellipsoid, plus an exclusion potential that pushes
    the rest of the chromatin out.

    Telomere confinement is not a field anymore: telomeres run on a
    hoomd.md.manifold.Sphere via rattle integrators (see _telomere_manifold).
    """
    axes = (float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c))

    nucleolar_k = float(ptc.nucleolar_field_k)
    exclusion_k = float(ptc.nucleolus_exclusion_k)

    if nucleolar_k <= 0.0 and exclusion_k <= 0.0:
        return []

    return [EllipsoidConfinement(
        center=ptc.nucleolus_center,
        axes=axes,
        nucleolar_k=nucleolar_k,
        nucleolar_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NUCLEOLAR_TYPES],
        exclusion_k=exclusion_k,
        exclusion_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NON_NUCLEOLAR_CHROMATIN_TYPES],
    )]


def _telomere_manifold(ptc):
    """Inner peripheral sphere on which telomeres are rattle-constrained."""
    R_telo = float(ptc.telomere_target_radius_fraction) * float(ptc.nucleus_radius)
    return hoomd.md.manifold.Sphere(r=R_telo, P=(0.0, 0.0, 0.0))


def _set_langevin_gamma(langevin, particle_types, gamma):
    gamma = float(gamma)
    try:
        langevin.gamma.default = gamma
        return
    except Exception:
        pass
    for ptype in particle_types:
        try:
            langevin.gamma[ptype] = gamma
        except Exception:
            pass


# --- Paths / seeds ---------------------------------------------------------

def _trajectory_path(outdir: str, rep_idx: int) -> str:
    return os.path.join(outdir, f"trajectory_{int(rep_idx):03d}.gsd")


def _lattice_path(outdir: str, rep_idx: int) -> str:
    return os.path.join(outdir, f"lattice_init_{int(rep_idx):03d}.gsd")


def _calibration_path(outdir: str, rep_idx: int) -> str:
    return os.path.join(outdir, f"calibration_{int(rep_idx):03d}.gsd")


def _shared_metadata_path(outdir: str) -> str:
    """Single configuration.npz shared across replicates.

    The chromatin layout, bond/angle topology and nucleolar geometry are
    identical for every replicate (only seeds vary), so one npz is enough.
    """
    return os.path.join(outdir, "configuration.npz")


def _derive_seed(base_seed: int, rep_idx: int, stream: str, bits: int = 31) -> int:
    """Derive a deterministic non-zero seed for one replicate and RNG stream.

    The streams are intentionally separated. Changing the number of replicates
    does not change the seeds already assigned to earlier replicates.

    Use this for Python/NumPy-side random streams, where large integer seeds are
    valid and useful. Do not pass these seeds directly to HOOMD.
    """
    if not (1 <= int(bits) <= 63):
        raise ValueError("bits must be in [1, 63]")
    payload = f"{int(base_seed)}:{int(rep_idx)}:{stream}:{_SEED_NAMESPACE}".encode()
    value = int(hashlib.sha256(payload).hexdigest()[:16], 16) & ((1 << int(bits)) - 1)
    return int(value) if value > 0 else 1


def _derive_hoomd_seed(base_seed: int, rep_idx: int, stream: str) -> int:
    """Derive a deterministic HOOMD-compatible seed in [1, 65535].

    HOOMD stores only 16 seed bits. Passing larger seeds triggers a truncation
    warning and can make the seed manifest misleading. We therefore compress the
    stream explicitly and record the exact value HOOMD receives.
    """
    payload = f"{int(base_seed)}:{int(rep_idx)}:{stream}:hoomd:{_SEED_NAMESPACE}".encode()
    value = int(hashlib.sha256(payload).hexdigest()[:16], 16) % _HOOMD_SEED_MAX
    return int(value) + 1


def _replicate_seeds(base_seed: int, rep_idx: int) -> dict[str, int]:
    loop_rep = int(rep_idx)
    return {
        "base": int(base_seed),
        # Large seeds: consumed by NumPy/build/loop sampling.
        "build": _derive_seed(base_seed, rep_idx, "build", bits=31),
        "loops": _derive_seed(base_seed, loop_rep, "loops", bits=63),
        "phi": _derive_seed(base_seed, rep_idx, "phi", bits=31),
        # HOOMD seeds must be <= 65535. Store exactly what HOOMD receives.
        "fire": _derive_hoomd_seed(base_seed, rep_idx, "fire"),
        "production": _derive_hoomd_seed(base_seed, rep_idx, "production"),
    }


def _sample_replicate_phi(ptc, phi_seed: int) -> float | None:
    """Sample a per-replicate nucleus_phi if jitter is enabled, else None.

    The sampling is deterministic per (base_seed, rep_idx) via phi_seed.
    Gaussian variant is truncated to [phi_jitter_min, phi_jitter_max] using
    rejection sampling; falls back to a clamped value after 200 rejections.
    """
    if not bool(getattr(ptc, "phi_jitter_enable", False)):
        return None

    rng = np.random.default_rng(int(phi_seed))
    lo = float(ptc.phi_jitter_min)
    hi = float(ptc.phi_jitter_max)
    dist = str(ptc.phi_jitter_distribution).lower()

    if dist == "uniform":
        return float(rng.uniform(lo, hi))

    # gaussian truncated to [lo, hi]
    mean = float(ptc.nucleus_phi)
    if not (lo <= mean <= hi):
        mean = 0.5 * (lo + hi)
    std = float(ptc.phi_jitter_std)
    for _ in range(200):
        x = float(rng.normal(mean, std))
        if lo <= x <= hi:
            return x
    return float(min(max(rng.normal(mean, std), lo), hi))


def _remove_old_replicate_outputs(outdir: str):
    patterns = [
        "trajectory_*.gsd",
        "trajectory_*_loops.json",
        "lattice_init_*.gsd",
        "calibration_*.gsd",
        "configuration.npz",
        "replicate_seeds.json",
        # Legacy outputs (older drivers / per-rep metadata).
        "configuration_*.npz",
        "replicate_*_seeds.json",
        "lattice_init.gsd",
        "calibration.gsd",
    ]
    for pattern in patterns:
        for path in glob.glob(os.path.join(outdir, pattern)):
            os.remove(path)


def _write_lattice_frame(frame, path: str):
    if os.path.exists(path):
        os.remove(path)
    with gsd.hoomd.open(name=path, mode="x") as f:
        f.append(frame)


def _write_json(path: str, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _rep_label(rep_idx: int, n_reps: int) -> str:
    """Human-readable replicate label used consistently in logs.

    Format kept identical in sequential and MPI mode; the rank prefix is
    added by the logger itself so callers do not have to know about MPI.
    """
    return f"rep {int(rep_idx) + 1:>3}/{int(n_reps)}"


def _fmt_seconds(seconds: float) -> str:
    """Compact duration formatter for stage timings."""
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = seconds / 60.0
    if minutes < 60.0:
        return f"{minutes:.1f}min"
    return f"{minutes / 60.0:.2f}h"


def _production_clock_text(ptc) -> str:
    """Return the reduced and optional physical production time per replicate."""
    reduced = float(ptc.dt_langevin) * int(ptc.n_run_steps)
    if float(ptc.seconds_per_tau) > 0.0:
        seconds = float(ptc.seconds_per_tau) * reduced
        return f"{reduced:.3g} tau ({seconds:.2e} s via seconds_per_tau)"
    return f"{reduced:.3g} tau (no MSD calibration)"


# --- Loops -----------------------------------------------------------------

def _sample_loops_for_replicate(ptc, loop_seed: int, l_poly, starts):
    if not bool(ptc.loops_enable):
        return [], None
    params = loops_mod.LoopParams.from_protocol(ptc)
    loops, stats = loops_mod.sample_loops(
        seed=int(loop_seed),
        l_poly=l_poly,
        starts=starts,
        bin_size=int(ptc.bin_size),
        params=params,
    )
    return loops, stats


def _inject_loop_bonds_into_frame(frame, loops):
    """Add smc loop bonds directly to the initial GSD frame before FIRE."""
    if not loops:
        return frame

    bond_types = list(frame.bonds.types)
    if "smc" not in bond_types:
        bond_types.append("smc")
        frame.bonds.types = bond_types
    smc_typeid = bond_types.index("smc")

    n0 = int(frame.bonds.N)
    old_group = np.asarray(frame.bonds.group, dtype=np.int32).reshape((n0, 2))
    old_typeid = np.asarray(frame.bonds.typeid, dtype=np.uint32).reshape((n0,))
    loop_group = np.array([[int(a), int(b)] for (a, b, _) in loops], dtype=np.int32)
    loop_typeid = np.full(len(loops), int(smc_typeid), dtype=np.uint32)

    frame.bonds.N = n0 + len(loops)
    frame.bonds.group = np.vstack([old_group, loop_group])
    frame.bonds.typeid = np.concatenate([old_typeid, loop_typeid])
    return frame


def _loop_k_for(ptc, loops) -> float:
    return float(ptc.loops_bond_k) if bool(ptc.loops_enable) and len(loops) > 0 else 0.0


# --- FIRE ------------------------------------------------------------------

def _make_fire_forces(ptc, loops):
    """Return core/full force lists for FIRE.

    Core FIRE relaxes the polymer, walls and soft fields while loop bonds are
    present but mechanically inert. Full FIRE then activates smc bonds so
    the looped state is already relaxed before production starts.
    """
    harmonic_core, angles_core = _make_bond_forces(ptc, smc_k=0.0)
    harmonic_full, angles_full = _make_bond_forces(ptc, smc_k=_loop_k_for(ptc, loops))

    core_forces = [
        harmonic_core,
        angles_core,
        _make_pair_force(ptc, include_nucleolus_attraction=False,
                         epsilon_scale=float(ptc.fire_core_epsilon_scale)),
        _make_wall_force(ptc),
    ] + _make_custom_fields(ptc)

    full_forces = [
        harmonic_full,
        angles_full,
        _make_pair_force(ptc, include_nucleolus_attraction=True),
        _make_wall_force(ptc),
    ] + _make_custom_fields(ptc)

    return core_forces, full_forces


def _run_fire_for_replicate(
    *,
    device,
    ptc,
    rep_idx: int,
    lattice_path: str,
    calib_traj_path: str,
    n_particles: int,
    spb_idx: int,
    telo_ids,
    fire_seed: int,
    loops,
    do_fire: bool,
):
    """Run the independent FIRE relaxation for one replicate."""
    n_reps = int(ptc.production_replicates)
    label = _rep_label(rep_idx, n_reps)

    if not do_fire and os.path.exists(calib_traj_path):
        info("fire", f"{label} cached -> {os.path.basename(calib_traj_path)}")
        return False, 0.0

    if os.path.exists(calib_traj_path):
        os.remove(calib_traj_path)

    simulation = hoomd.Simulation(device=device, seed=int(fire_seed))
    simulation.create_state_from_gsd(lattice_path)

    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=group_mobile)
    simulation.operations.computes.append(thermo)

    core_forces, full_forces = _make_fire_forces(ptc, loops)
    manifold = _telomere_manifold(ptc)

    def make_fire_writer(mode: str):
        return hoomd.write.GSD(
            filename=calib_traj_path,
            trigger=hoomd.trigger.Periodic(int(ptc.fire_dump_period)),
            dynamic=["property"],
            filter=group_all,
            mode=mode,
        )

    t0 = time.time()
    loop_msg = f"{len(loops)} loop bonds present but inert during core" if loops else "no loop bonds"
    info("fire", f"{label} start | seed={fire_seed} | {loop_msg}")

    build.fire_calibration(
        simulation=simulation,
        ptc=ptc,
        gsd_writer=make_fire_writer("xb"),
        n_particles=n_particles,
        thermo=thermo,
        forces=core_forces,
        spb_idx=spb_idx,
        telo_ids=telo_ids,
        manifold=manifold,
        n_blocks=int(ptc.n_fire_core_blocks),
        n_steps=int(ptc.n_fire_steps),
        label=f"{label} core",
        colour="blue",
    )
    build.fire_calibration(
        simulation=simulation,
        ptc=ptc,
        gsd_writer=make_fire_writer("ab"),
        n_particles=n_particles,
        thermo=thermo,
        forces=full_forces,
        spb_idx=spb_idx,
        telo_ids=telo_ids,
        manifold=manifold,
        n_blocks=int(ptc.n_fire_full_blocks),
        n_steps=int(ptc.n_fire_steps),
        label=f"{label} full",
        colour="green",
    )

    elapsed = time.time() - t0
    info("fire", f"{label} done in {_fmt_seconds(elapsed)} -> {os.path.basename(calib_traj_path)}")
    return True, elapsed


# --- Production ------------------------------------------------------------

def _make_production_simulation(device, ptc, calib_traj_path: str, spb_idx: int,
                                  telo_ids, production_seed: int, loops):
    simulation = hoomd.Simulation(device=device, seed=int(production_seed))
    simulation.create_state_from_gsd(calib_traj_path)

    group_all = hoomd.filter.All()
    telo_tags = [int(t) for t in telo_ids]
    group_telo = hoomd.filter.Tags(telo_tags)
    group_pinned = hoomd.filter.Tags([int(spb_idx)] + telo_tags)
    group_bulk = hoomd.filter.SetDifference(f=group_all, g=group_pinned)

    harmonic_bonds, harmonic_angles = _make_bond_forces(
        ptc,
        smc_k=_loop_k_for(ptc, loops),
    )
    full_forces = [
        harmonic_bonds,
        harmonic_angles,
        _make_pair_force(ptc, include_nucleolus_attraction=True),
        _make_wall_force(ptc),
    ] + _make_custom_fields(ptc)

    # Bulk chromatin: standard Langevin. Telomeres: rattle.Langevin on the
    # peripheral sphere manifold (GPU-native, exact constraint).
    langevin_bulk = hoomd.md.methods.Langevin(filter=group_bulk, kT=float(ptc.lj_kt))
    _set_langevin_gamma(langevin_bulk, gn.BEAD_TYPES, float(ptc.langevin_gamma))
    langevin_telo = hoomd.md.methods.rattle.Langevin(
        filter=group_telo,
        kT=float(ptc.lj_kt),
        manifold_constraint=_telomere_manifold(ptc),
        tolerance=float(ptc.rattle_tolerance),
    )
    _set_langevin_gamma(langevin_telo, gn.BEAD_TYPES, float(ptc.langevin_gamma))

    simulation.operations.integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin),
        methods=[langevin_bulk, langevin_telo],
        forces=full_forces,
    )
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=hoomd.filter.Tags([int(spb_idx)]))
    simulation.state.thermalize_particle_momenta(filter=group_mobile, kT=float(ptc.lj_kt))
    return simulation, group_all


def _run_production_for_replicate(
    *,
    device,
    ptc,
    rep_idx: int,
    calib_traj_path: str,
    traj_path: str,
    spb_idx: int,
    telo_ids,
    production_seed: int,
    loops,
):
    """Run Langevin production for one already-relaxed replicate."""
    n_reps = int(ptc.production_replicates)
    label = _rep_label(rep_idx, n_reps)

    if os.path.exists(traj_path):
        if bool(ptc.production_overwrite):
            os.remove(traj_path)
        else:
            info("prod", f"{label} skipped (trajectory exists) -> {os.path.basename(traj_path)}")
            return traj_path, 0.0, "skipped"

    sim, group_all = _make_production_simulation(
        device=device,
        ptc=ptc,
        calib_traj_path=calib_traj_path,
        spb_idx=spb_idx,
        telo_ids=telo_ids,
        production_seed=production_seed,
        loops=loops,
    )

    cm.step_progress_updater(sim, total=int(ptc.n_run_steps), desc=f"Production {label}")
    sim.operations.writers.append(hoomd.write.GSD(
        filename=traj_path,
        trigger=hoomd.trigger.Periodic(int(ptc.run_dump_period)),
        dynamic=["property"],
        filter=group_all,
        mode="xb",
    ))

    loop_msg = f" | loops={len(loops)}" if loops else ""
    info(
        "prod",
        f"{label} start | seed={production_seed} | "
        f"steps={int(ptc.n_run_steps)} | dt={float(ptc.dt_langevin):g}{loop_msg}",
    )

    t0 = time.time()
    sim.run(int(ptc.n_run_steps))
    elapsed = time.time() - t0
    time.sleep(0.2)

    info("prod", f"{label} done in {_fmt_seconds(elapsed)} -> {os.path.basename(traj_path)}")
    return traj_path, elapsed, "done"


# --- Replicate driver ------------------------------------------------------

def _log_protocol_summary(ptc, outdir: str):
    """Print a compact, unambiguous summary before the first replicate starts."""
    n_reps = int(ptc.production_replicates)
    loop_mode = "enabled" if bool(ptc.loops_enable) else "disabled"
    resample = "resampled per replicate"

    info("run", f"output -> {outdir}")
    info(
        "run",
        f"protocol: {n_reps} independent cell(s); each cell = build -> loops -> FIRE -> production",
    )
    info(
        "run",
        f"production per cell: {int(ptc.n_run_steps)} steps | dt={float(ptc.dt_langevin):g} | "
        f"reduced time={_production_clock_text(ptc)}",
    )
    copies_str = (
        str(ptc.nucleolar_copies_count)
        if isinstance(ptc.nucleolar_copies_count, str)
        else str(int(ptc.nucleolar_copies_count))
    )
    info(
        "run",
        f"nucleolus: rdna_copies={copies_str} | "
        f"anchor_k={float(ptc.nucleolar_field_k):g} | "
        f"exclusion_k={float(ptc.nucleolus_exclusion_k):g}",
    )
    if bool(ptc.phi_jitter_enable):
        dist = str(ptc.phi_jitter_distribution).lower()
        if dist == "uniform":
            spec = (
                f"uniform [{float(ptc.phi_jitter_min):.3f}, "
                f"{float(ptc.phi_jitter_max):.3f}]"
            )
        else:
            spec = (
                f"gaussian mean={float(ptc.nucleus_phi):.3f} "
                f"std={float(ptc.phi_jitter_std):.3f} "
                f"trunc=[{float(ptc.phi_jitter_min):.3f}, "
                f"{float(ptc.phi_jitter_max):.3f}]"
            )
        info("run", f"phi_jitter: enabled, distribution={spec}")
    info("run", f"base_seed={int(ptc.seed)} | loops={loop_mode} ({resample})")


def _build_replicate_frame(ptc_base, rep_idx: int, seeds: dict[str, int], rep_metadata_path: str):
    """Build one independent initial cell state and inject its loop topology."""
    n_reps = int(ptc_base.production_replicates)
    label = _rep_label(rep_idx, n_reps)

    ptc = copy.deepcopy(ptc_base)
    ptc.seed = int(seeds["build"])

    # Per-replicate phi jitter: sample nucleus_phi from the configured
    # distribution (deterministic from rep_idx), then re-resolve geometry so
    # nucleus_radius (sigma units) and sigma_nm reflect the new phi. The
    # central nucleus_phi is ignored when jitter is enabled (used as the
    # gaussian mean if the gaussian distribution is selected).
    phi_sampled = _sample_replicate_phi(ptc, int(seeds["phi"]))
    if phi_sampled is not None:
        ptc.nucleus_phi = float(phi_sampled)
        ptc.nucleus_radius = None  # force re-derivation in mode A
        ptc._resolve_nucleus_geometry()
        info(
            "build",
            f"{label} phi_jitter sampled phi={phi_sampled:.4f} "
            f"(R={float(ptc.nucleus_radius):.1f} sigma, sigma_nm={float(ptc.sigma_nm):.1f})",
        )

    info("build", f"{label} start | seed={seeds['build']}")
    t0 = time.time()
    frame, _, telo_ids, _, spb_idx, l_poly = build.set_chromosomes(protocol=ptc, npz_path=rep_metadata_path)
    build_elapsed = time.time() - t0
    if rep_metadata_path:
        info("build", f"{label} done in {_fmt_seconds(build_elapsed)} -> {os.path.basename(rep_metadata_path)}")
    else:
        info("build", f"{label} done in {_fmt_seconds(build_elapsed)}")

    starts = np.concatenate([[0], np.cumsum(np.asarray(l_poly[:-1], dtype=np.int64))]).astype(np.int64)

    loops, stats = _sample_loops_for_replicate(ptc, int(seeds["loops"]), l_poly, starts)
    _inject_loop_bonds_into_frame(frame, loops)

    if loops:
        deficit_str = f", {stats['deficit_pct']:.0f}% deficit" if stats and stats["deficit_pct"] >= 1 else ""
        info(
            "loops",
            f"{label} {stats['placed']:>4} placed "
            f"(target {stats['target']}{deficit_str}) | "
            f"k={float(ptc.loops_bond_k):g} during full FIRE | seed={int(seeds['loops']):x}",
        )
        if stats and stats["deficit_pct"] >= 20.0:
            warn("loops", f"{label} deficit {stats['deficit_pct']:.0f}% — raise loops_mean_spacing_kb")
    elif bool(ptc.loops_enable):
        warn("loops", f"{label} 0 loops sampled (check density and bounds)")
    else:
        info("loops", f"{label} disabled")

    return ptc, frame, spb_idx, telo_ids, l_poly, loops, stats, build_elapsed


def _write_nucleolus_mesh_if_needed(ptc, outdir: str):
    """Write the calibrated nucleolar ellipsoid mesh for visualisation.

    The nucleolus axes may be auto-calibrated by build.set_chromosomes().
    Therefore this must be called after the first replicate has been built,
    using the replicate-local Protocol object returned by the builder.
    """
    if not bool(ptc.blender):
        return

    center = np.asarray(ptc.nucleolus_center, dtype=float).reshape(3)
    axes = np.asarray(
        [float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c)],
        dtype=float,
    )
    obj_path = os.path.join(outdir, "nucleolus_ellipsoid.obj")
    if os.path.exists(obj_path):
        info(
            "mesh",
            f"reusing nucleolus ellipsoid -> {os.path.basename(obj_path)} | "
            f"center=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) | "
            f"axes=({axes[0]:.2f},{axes[1]:.2f},{axes[2]:.2f})",
        )
        return

    info(
        "mesh",
        f"writing nucleolus ellipsoid -> {os.path.basename(obj_path)} | "
        f"center=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) | "
        f"axes=({axes[0]:.2f},{axes[1]:.2f},{axes[2]:.2f})",
    )
    md.make_blender_ellipsoid(
        center=center,
        axes=axes,
        path=obj_path,
        name="nucleolus",
    )

def _run_one_replicate(device, ptc_base, outdir: str, rep_idx: int) -> dict:
    """Run build, loop placement, FIRE and production for one independent cell."""
    n_reps = int(ptc_base.production_replicates)
    label = _rep_label(rep_idx, n_reps)
    rep_t0 = time.time()

    seeds = _replicate_seeds(
        base_seed=int(ptc_base.seed),
        rep_idx=int(rep_idx),
    )

    traj_path = _trajectory_path(outdir, rep_idx)
    lattice_path = _lattice_path(outdir, rep_idx)
    calib_path = _calibration_path(outdir, rep_idx)
    # Only rep 0 writes the shared configuration.npz; other reps reuse it.
    shared_meta_path = _shared_metadata_path(outdir)
    rep_metadata_path = shared_meta_path if rep_idx == 0 else None

    info(
        "rep",
        f"{label} start | build_seed={seeds['build']} | "
        f"loops_seed={seeds['loops']:x} | fire_seed={seeds['fire']} | prod_seed={seeds['production']}",
    )

    ptc, frame, spb_idx, telo_ids, l_poly, loops, stats, build_elapsed = _build_replicate_frame(
        ptc_base=ptc_base,
        rep_idx=rep_idx,
        seeds=seeds,
        rep_metadata_path=rep_metadata_path,
    )
    if rep_idx == 0:
        _write_nucleolus_mesh_if_needed(ptc, outdir)
    _write_lattice_frame(frame, lattice_path)
    info("build", f"{label} lattice -> {os.path.basename(lattice_path)}")

    if loops:
        loops_mod.write_loops_metadata(
            traj_path=traj_path,
            seed=int(seeds["loops"]),
            params=loops_mod.LoopParams.from_protocol(ptc),
            loops=loops,
        )

    do_fire = bool(ptc.force_fire) or not os.path.exists(calib_path)
    fire_ran, fire_elapsed = _run_fire_for_replicate(
        device=device,
        ptc=ptc,
        rep_idx=rep_idx,
        lattice_path=lattice_path,
        calib_traj_path=calib_path,
        n_particles=int(frame.particles.N),
        spb_idx=int(spb_idx),
        telo_ids=telo_ids,
        fire_seed=int(seeds["fire"]),
        loops=loops,
        do_fire=do_fire,
    )

    production_elapsed = 0.0
    production_status = "skipped"
    if int(ptc.n_run_steps) > 0:
        _, production_elapsed, production_status = _run_production_for_replicate(
            device=device,
            ptc=ptc,
            rep_idx=rep_idx,
            calib_traj_path=calib_path,
            traj_path=traj_path,
            spb_idx=int(spb_idx),
            telo_ids=telo_ids,
            production_seed=int(seeds["production"]),
            loops=loops,
        )
    else:
        info("prod", f"{label} skipped | n_run_steps=0")

    total_elapsed = time.time() - rep_t0
    info(
        "rep",
        f"{label} done in {_fmt_seconds(total_elapsed)} | "
        f"build={_fmt_seconds(build_elapsed)} | "
        f"FIRE={'ran' if fire_ran else 'cached'}:{_fmt_seconds(fire_elapsed)} | "
        f"production={production_status}:{_fmt_seconds(production_elapsed)}",
    )

    seed_payload = {
        "replicate": int(rep_idx),
        "trajectory": os.path.basename(traj_path),
        "lattice": os.path.basename(lattice_path),
        "calibration": os.path.basename(calib_path),
        "metadata": os.path.basename(shared_meta_path),
        "seeds": seeds,
        "n_loops": int(len(loops)),
        "loop_stats": stats,
        "nucleus_phi": float(ptc.nucleus_phi),
        "nucleus_radius_sigma": float(ptc.nucleus_radius),
        "sigma_nm": float(ptc.sigma_nm) if ptc.sigma_nm is not None else None,
        "timings_seconds": {
            "build": float(build_elapsed),
            "fire": float(fire_elapsed),
            "production": float(production_elapsed),
            "total": float(total_elapsed),
        },
        "fire_ran": bool(fire_ran),
        "production_status": production_status,
    }
    return seed_payload


# --- MPI master / worker ---------------------------------------------------

def _barrier():
    """Block until all ranks reach this point. No-op without MPI."""
    if COMM is not None and SIZE > 1:
        COMM.Barrier()


def _run_sequential(device, ptc, out: str, n_reps: int) -> list[dict]:
    """Sequential driver: replicates are processed in order on rank 0."""
    manifest = []
    for rep_idx in range(n_reps):
        manifest.append(_run_one_replicate(
            device=device, ptc_base=ptc, outdir=out, rep_idx=rep_idx,
        ))
    return manifest


def _run_master(n_reps: int) -> list[dict]:
    """Dynamic dispatcher running on rank 0.

    Hands one replicate at a time to whichever worker asks for work next, and
    sends a ``None`` "stop" payload to each worker once the queue is drained.
    Returns the collected manifest (unsorted; sorted by replicate index here
    before returning to the caller).
    """
    pending = deque(range(int(n_reps)))
    n_workers = SIZE - 1
    workers_remaining = n_workers
    in_flight = 0
    manifest: list[dict] = []

    info("mpi", f"master rank 0 dispatching {n_reps} replicate(s) "
                f"to {n_workers} worker rank(s)")

    from mpi4py import MPI as _MPI  # local import: only reached when MPI active
    status = _MPI.Status()
    while workers_remaining > 0:
        msg = COMM.recv(source=_MPI.ANY_SOURCE, tag=_MPI.ANY_TAG, status=status)
        src = status.Get_source()
        tag = status.Get_tag()

        if tag == _TAG_REQUEST:
            if pending:
                rep_idx = pending.popleft()
                COMM.send(int(rep_idx), dest=src, tag=_TAG_WORK)
                in_flight += 1
                info("mpi", f"-> rank {src:>2} assigned rep {rep_idx + 1:>3}/{n_reps} "
                            f"(remaining queue: {len(pending)}, in-flight: {in_flight})")
            else:
                COMM.send(None, dest=src, tag=_TAG_WORK)
                workers_remaining -= 1
                info("mpi", f"-> rank {src:>2} stop signal "
                            f"(workers still busy: {workers_remaining})")

        elif tag == _TAG_RESULT:
            in_flight -= 1
            manifest.append(msg)
            done = len(manifest)
            info("mpi", f"<- rank {src:>2} finished rep {int(msg['replicate']) + 1:>3}/{n_reps} "
                        f"(completed: {done}/{n_reps}, in-flight: {in_flight})")
        else:
            warn("mpi", f"unexpected tag {tag} from rank {src}, ignoring")

    manifest.sort(key=lambda r: int(r["replicate"]))
    return manifest


def _run_worker(device, ptc, out: str):
    """Worker loop: ask for a replicate, run it, return the payload, repeat.

    Exits cleanly when the master answers a request with ``None``.
    """
    info("mpi", f"worker rank {RANK} ready")
    while True:
        COMM.send(None, dest=0, tag=_TAG_REQUEST)
        rep_idx = COMM.recv(source=0, tag=_TAG_WORK)
        if rep_idx is None:
            info("mpi", f"worker rank {RANK} stop")
            return
        payload = _run_one_replicate(
            device=device, ptc_base=ptc, outdir=out, rep_idx=int(rep_idx),
        )
        COMM.send(payload, dest=0, tag=_TAG_RESULT)


# --- Public driver ---------------------------------------------------------

def run(config_path: str, outdir: str = None):
    """Run independent build -> loops -> FIRE -> production for each replicate.

    Parallelism model (same as genomatch):
        - One MPI rank per CPU core, no threading.
        - SIZE == 1   -> plain sequential loop.
        - SIZE  > 1   -> rank 0 is a *dynamic* master that hands one
                          replicate at a time to whichever worker asks for
                          work; ranks 1..SIZE-1 run replicates independently.

    Each replicate is fully independent: separate build, FIRE, production,
    and seeds derived deterministically from ``base_seed + rep_idx``.
    """
    ptc = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    # --- phi jitter setup ---------------------------------------------------
    # When jitter is enabled, lock nucleolar_copies_count to the value
    # computed at the central nucleus_phi so that all replicates produce a
    # particle frame of the same shape (n_chrom + n_copies). Required for
    # shared bead_to_matrix / Hi-C aggregation. Each replicate's actual
    # ellipsoid volume scales with its own phi, so the per-rep effective
    # occupancy varies — this is the biological intent (smaller nucleus =
    # higher rDNA/chromatin density).
    if bool(ptc.phi_jitter_enable):
        if isinstance(ptc.nucleolar_copies_count, str) and ptc.nucleolar_copies_count.lower() == "auto":
            n_c12 = gn.chr_n_beads(gn.RDNA_CHR_IDX, int(ptc.bin_size))
            n_rdna_chain_central = sum(
                1 for i in range(n_c12)
                if gn.bead_type_of(gn.RDNA_CHR_IDX, i, n_c12, int(ptc.bin_size)) == "rdna"
            )
            if bool(ptc.nucleolus_auto_axes):
                _, axes_central, _ = build._auto_nucleolus_axes(ptc)
            else:
                axes_central = (float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c))
            n_copies_central = build._resolve_rdna_copies_count(
                ptc, n_rdna_chain_central, axes_central, float(ptc.nucleus_radius),
            )
            ptc.nucleolar_copies_count = int(n_copies_central)
            info("run", f"phi_jitter: locked nucleolar_copies_count={n_copies_central} "
                        f"(computed at central phi={float(ptc.nucleus_phi):.3f})")
        # Disable blender automatically: each rep would need a different sphere.
        if bool(ptc.blender):
            warn("run", "phi_jitter active -> disabling blender mesh export "
                        "(per-replicate nucleus radius varies)")
            ptc.blender = False

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, "data") if outdir else os.path.join(project_dir, "data")
    out = os.path.join(data, barcode)

    # --- Setup phase: shared filesystem state, rank 0 only --------------
    if RANK == 0:
        os.makedirs(out, exist_ok=True)
        md.check_barcode(barcode, data, config_path)
        if bool(ptc.production_overwrite):
            _remove_old_replicate_outputs(out)

        if SIZE > 1:
            info("mpi", f"MPI active: {SIZE} ranks (1 master + {SIZE - 1} workers)")
        else:
            info("mpi", "sequential mode (SIZE=1)")

        _log_protocol_summary(ptc, out)

        if bool(ptc.blender):
            obj_path = os.path.join(out, f"sphere_R{ptc.nucleus_radius}.obj")
            if not os.path.exists(obj_path):
                info("mesh", f"writing nucleus sphere -> {os.path.basename(obj_path)}")
                md.make_blender_sphere(float(ptc.nucleus_radius), obj_path)
            else:
                info("mesh", f"reusing nucleus sphere -> {os.path.basename(obj_path)}")

    # All ranks wait until rank 0 has set up the output directory and
    # potentially wiped stale outputs before any worker starts touching it.
    _barrier()

    n_reps = int(ptc.production_replicates)
    run_t0 = time.time()

    # --- Replicate execution -------------------------------------------
    if SIZE == 1:
        device = md.get_device(int(ptc.notice_level), device=str(ptc.device))
        manifest = _run_sequential(device, ptc, out, n_reps)
    elif RANK == 0:
        # Master does no HOOMD work; it only dispatches and collects.
        manifest = _run_master(n_reps)
    else:
        device = md.get_device(int(ptc.notice_level), device=str(ptc.device))
        _run_worker(device, ptc, out)
        manifest = None  # workers contribute via TAG_RESULT messages

    # --- Manifest + Hi-C: rank 0 only after all workers finish ---------
    _barrier()

    if RANK == 0:
        manifest_path = os.path.join(out, "replicate_seeds.json")
        _write_json(manifest_path, manifest or [])
        elapsed = _fmt_seconds(time.time() - run_t0)
        scope = f"{SIZE} ranks" if SIZE > 1 else "sequential"
        info("run", f"all {n_reps} independent replicate(s) done in {elapsed} ({scope})")
        info("run", f"manifest -> {manifest_path}")

        if bool(ptc.hic_enable):
            info("hic", "start from completed trajectories")
            hic.make_hic_from_directory(out)

    _barrier()
