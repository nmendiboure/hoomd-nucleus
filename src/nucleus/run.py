from __future__ import annotations

import glob
import os
import time

import gsd.hoomd
import hoomd
import numpy as np

import nucleus.build as build
import nucleus.custom as custom
import nucleus.genome as gn
import nucleus.hic as hic
import nucleus.loops as loops_mod
import nucleus.methods as md
import nucleus.protocol as protocol
from nucleus._log import info, warn

# Internal constants for the loop k-ramp.
_LOOPS_BOND_R0 = 1.0
_LOOPS_RAMP_CHUNKS = 20


# --- Force factories -------------------------------------------------------

def _make_bond_forces(ptc):
    sigma = float(ptc.lj_sigma)

    fene_bonds = hoomd.md.bond.FENEWCA()
    fene_bonds.params["backbone"] = dict(
        k=float(ptc.k_fene), r0=float(ptc.r0_fene),
        epsilon=0.0, sigma=sigma, delta=0.0,
    )
    inactive_fene = dict(k=0.0, r0=10.0 * float(ptc.nucleus_radius),
                         epsilon=0.0, sigma=sigma, delta=0.0)
    fene_bonds.params["cen_spb"] = inactive_fene
    fene_bonds.params["cohesin"] = inactive_fene

    harmonic_bonds = hoomd.md.bond.Harmonic()
    harmonic_bonds.params["backbone"] = dict(k=0.0, r0=1.0)
    harmonic_bonds.params["cen_spb"] = dict(k=float(ptc.k_cen_spb), r0=float(ptc.r0_cen_spb))
    # Cohesin starts inert; production runs ramp this up.
    harmonic_bonds.params["cohesin"] = dict(k=0.0, r0=_LOOPS_BOND_R0)

    harmonic_angles = hoomd.md.angle.Harmonic()
    harmonic_angles.params["backbone"] = dict(k=float(ptc.k_angle), t0=float(ptc.r0_angle))

    return fene_bonds, harmonic_bonds, harmonic_angles


def _make_pair_force(ptc, include_nucleolus_attraction: bool):
    sigma = float(ptc.lj_sigma)
    eps = float(ptc.lj_epsilon)
    r_wca = float(ptc.lj_r_cut) if float(ptc.lj_r_cut) > 0.0 else 2 ** (1 / 6) * sigma

    nlist = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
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
    fields = []
    if float(ptc.nucleolar_field_k) > 0.0:
        nuc_typeids = [gn.BEAD_TYPES.index(t) for t in gn.NUCLEOLAR_TYPES]
        fields.append(custom.NucleolarField(
            k=float(ptc.nucleolar_field_k),
            center=ptc.nucleolus_center,
            axes=(float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c)),
            target_typeids=nuc_typeids,
        ))
    if float(ptc.telomere_peripheral_k) > 0.0:
        fields.append(custom.TelomerePeripheralField(
            k=float(ptc.telomere_peripheral_k),
            target_radius=float(ptc.telomere_target_radius_fraction) * float(ptc.nucleus_radius),
            target_typeids=[gn.BEAD_TYPES.index("telo")],
        ))
    return fields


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


# --- Path / seed helpers ---------------------------------------------------

def _trajectory_path(outdir: str, rep_idx: int) -> str:
    return os.path.join(outdir, f"trajectory_{int(rep_idx):03d}.gsd")


def _replicate_seed(ptc, rep_idx: int) -> int:
    return int(ptc.seed) + int(ptc.production_seed_offset) + int(rep_idx) * int(ptc.production_seed_stride)


def _remove_old_trajectories(outdir: str):
    for path in glob.glob(os.path.join(outdir, "trajectory_*.gsd")):
        os.remove(path)


def _write_lattice_frame(frame, path: str):
    if os.path.exists(path):
        os.remove(path)
    with gsd.hoomd.open(name=path, mode="x") as f:
        f.append(frame)


# --- FIRE -------------------------------------------------------------------

def _run_fire_if_needed(simulation, ptc, calib_traj_path, lattice_init_path,
                         group_all, thermo, core_forces, full_forces,
                         n_particles, spb_idx, do_fire: bool):
    if not do_fire and os.path.exists(calib_traj_path):
        info("fire", "calibration cached, loading last frame")
        simulation.create_state_from_gsd(calib_traj_path)
        return

    if os.path.exists(calib_traj_path):
        os.remove(calib_traj_path)
    simulation.create_state_from_gsd(lattice_init_path)

    def make_fire_writer(mode: str):
        return hoomd.write.GSD(
            filename=calib_traj_path,
            trigger=hoomd.trigger.Periodic(int(ptc.fire_dump_period)),
            dynamic=["property"], filter=group_all, mode=mode,
        )

    build.fire_calibration(
        simulation=simulation, ptc=ptc, gsd_writer=make_fire_writer("xb"),
        n_particles=n_particles, thermo=thermo, forces=core_forces, spb_idx=spb_idx,
        n_blocks=int(ptc.n_fire_core_blocks), n_steps=int(ptc.n_fire_steps),
        label="core",
    )
    build.fire_calibration(
        simulation=simulation, ptc=ptc, gsd_writer=make_fire_writer("ab"),
        n_particles=n_particles, thermo=thermo, forces=full_forces, spb_idx=spb_idx,
        n_blocks=int(ptc.n_fire_full_blocks), n_steps=int(ptc.n_fire_steps),
        label="full",
    )


# --- Loops ------------------------------------------------------------------

def _resolve_loops(ptc, rep_idx: int, l_poly, starts):
    """Sample loops for one replicate (or reuse the shared ensemble)."""
    if not bool(ptc.loops_enable):
        return [], None, None
    base = int(ptc.seed)
    seed = (loops_mod.derive_loop_seed(base, rep_idx)
            if bool(ptc.loops_resample_per_replicate)
            else loops_mod.derive_loop_seed(base, -1))
    params = loops_mod.LoopParams.from_protocol(ptc)
    loops, stats = loops_mod.sample_loops(
        seed=seed, l_poly=l_poly, starts=starts,
        bin_size=int(ptc.bin_size), params=params,
    )
    return loops, seed, stats


def _inject_loop_bonds(simulation, loops, cohesin_typeid: int):
    """Append cohesin loop bonds to the live state via a snapshot."""
    snap = simulation.state.get_snapshot()
    n0 = int(snap.bonds.N)
    # Snapshot bond storage MUST be read before resizing.
    full_groups = np.vstack([
        np.asarray(snap.bonds.group, dtype=np.int32),
        np.array([[int(a), int(b)] for (a, b, _) in loops], dtype=np.int32),
    ])
    full_typeids = np.concatenate([
        np.asarray(snap.bonds.typeid, dtype=np.uint32),
        np.full(len(loops), int(cohesin_typeid), dtype=np.uint32),
    ])
    snap.bonds.N = n0 + len(loops)
    snap.bonds.group[:] = full_groups
    snap.bonds.typeid[:] = full_typeids
    simulation.state.set_snapshot(snap)


def _ramp_loop_k(simulation, harmonic_bonds, ptc):
    n_steps_total = max(0, int(ptc.loops_ramp_steps))
    k_target = float(ptc.loops_bond_k)
    if n_steps_total == 0:
        harmonic_bonds.params["cohesin"] = dict(k=k_target, r0=_LOOPS_BOND_R0)
        return
    n_chunks = _LOOPS_RAMP_CHUNKS
    n_per_chunk = max(1, n_steps_total // n_chunks)
    for i in range(1, n_chunks + 1):
        harmonic_bonds.params["cohesin"] = dict(k=k_target * (i / n_chunks), r0=_LOOPS_BOND_R0)
        simulation.run(n_per_chunk)
    harmonic_bonds.params["cohesin"] = dict(k=k_target, r0=_LOOPS_BOND_R0)


# --- Production -------------------------------------------------------------

def _make_production_simulation(device, ptc, calib_traj_path: str, spb_idx: int, rep_seed: int):
    simulation = hoomd.Simulation(device=device, seed=int(rep_seed))
    simulation.create_state_from_gsd(calib_traj_path)

    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    fene_bonds, harmonic_bonds, harmonic_angles = _make_bond_forces(ptc)
    full_forces = ([fene_bonds, harmonic_bonds, harmonic_angles,
                    _make_pair_force(ptc, include_nucleolus_attraction=True),
                    _make_wall_force(ptc)] + _make_custom_fields(ptc))

    langevin = hoomd.md.methods.Langevin(filter=group_mobile, kT=float(ptc.lj_kt))
    _set_langevin_gamma(langevin, gn.BEAD_TYPES, float(ptc.langevin_gamma))

    simulation.operations.integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin), methods=[langevin], forces=full_forces,
    )
    simulation.state.thermalize_particle_momenta(filter=group_mobile, kT=float(ptc.lj_kt))
    return simulation, group_all, harmonic_bonds


def _run_one_production(device, ptc, calib_traj_path, spb_idx, rep_idx, outdir, l_poly, starts):
    rep_seed = _replicate_seed(ptc, rep_idx)
    traj_path = _trajectory_path(outdir, rep_idx)
    n_reps = int(ptc.production_replicates)

    if os.path.exists(traj_path):
        if bool(ptc.production_overwrite):
            os.remove(traj_path)
        else:
            info("run", f"rep {rep_idx + 1:>3}/{n_reps}  skipped (file exists)")
            return traj_path

    sim, group_all, harmonic_bonds = _make_production_simulation(
        device=device, ptc=ptc, calib_traj_path=calib_traj_path,
        spb_idx=spb_idx, rep_seed=rep_seed,
    )

    loops, loop_seed, stats = _resolve_loops(ptc, rep_idx, l_poly, starts)
    if loops:
        snap = sim.state.get_snapshot()
        cohesin_typeid = list(snap.bonds.types).index("cohesin")
        _inject_loop_bonds(sim, loops, cohesin_typeid)
        deficit_str = f", {stats['deficit_pct']:.0f}% deficit" if stats and stats["deficit_pct"] >= 1 else ""
        info("loops",
             f"rep {rep_idx + 1:>3}/{n_reps}  "
             f"{stats['placed']:>4} placed (target {stats['target']}{deficit_str})  "
             f"k 0→{ptc.loops_bond_k:g} over {ptc.loops_ramp_steps} steps  "
             f"seed={loop_seed:x}")
        _ramp_loop_k(sim, harmonic_bonds, ptc)
        loops_mod.write_loops_metadata(
            traj_path=traj_path, seed=loop_seed,
            params=loops_mod.LoopParams.from_protocol(ptc), loops=loops,
        )
        if stats and stats["deficit_pct"] >= 20.0:
            warn("loops", f"rep {rep_idx + 1}: deficit {stats['deficit_pct']:.0f}% — raise loops_mean_spacing_kb")
    elif bool(ptc.loops_enable):
        warn("loops", f"rep {rep_idx + 1}: 0 loops sampled (check density and bounds)")

    update_every = min(5000, max(1, int(ptc.n_run_steps)))
    sim.operations.updaters.append(hoomd.update.CustomUpdater(
        action=custom.DisplayBar(n=int(ptc.n_run_steps), update_period=update_every),
        trigger=update_every,
    ))
    sim.operations.writers.append(hoomd.write.GSD(
        filename=traj_path,
        trigger=hoomd.trigger.Periodic(int(ptc.run_dump_period)),
        dynamic=["property"], filter=group_all, mode="xb",
    ))

    t0 = time.time()
    sim.run(int(ptc.n_run_steps))
    dt = time.time() - t0
    time.sleep(0.2)

    extra = f"  ({len(loops)} loops)" if loops else ""
    info("run", f"rep {rep_idx + 1:>3}/{n_reps}  seed={rep_seed}  {dt:5.1f}s{extra}")
    return traj_path


# --- Driver -----------------------------------------------------------------

def _log_run_metadata(ptc):
    reduced = float(ptc.dt_langevin) * int(ptc.n_run_steps)
    if float(ptc.seconds_per_tau) > 0.0:
        secs = float(ptc.seconds_per_tau) * reduced
        info("run", f"reduced t = {reduced:.3g} tau  ({secs:.2e} s via seconds_per_tau)")
    else:
        info("run", f"reduced t = {reduced:.3g} tau  (no MSD calibration)")


def run(config_path: str, outdir: str = None):
    """Driver: build → FIRE → production replicates → optional Hi-C."""
    ptc = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, "data") if outdir else os.path.join(project_dir, "data")
    out = os.path.join(data, barcode)
    os.makedirs(out, exist_ok=True)

    lattice_init_path = os.path.join(out, "lattice_init.gsd")
    calib_traj_path = os.path.join(out, "calibration.gsd")
    metadata_path = os.path.join(out, "configuration.npz")

    new_barcode = md.check_barcode(barcode, data, config_path)
    do_fire = new_barcode or bool(ptc.force_fire) or not os.path.exists(calib_traj_path)

    if bool(ptc.production_overwrite):
        _remove_old_trajectories(out)

    device = md.get_device(int(ptc.notice_level))
    fire_simulation = hoomd.Simulation(device=device, seed=int(ptc.seed))

    if bool(ptc.blender):
        obj_path = os.path.join(out, f"sphere_R{ptc.nucleus_radius}.obj")
        if not os.path.exists(obj_path):
            md.make_blender_sphere(float(ptc.nucleus_radius), obj_path)

    frame, _, _, _, spb_idx, l_poly = build.set_chromosomes(protocol=ptc, npz_path=metadata_path)
    n_particles = frame.particles.N
    _write_lattice_frame(frame, lattice_init_path)

    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    fene_bonds, harmonic_bonds, harmonic_angles = _make_bond_forces(ptc)
    wall_force = _make_wall_force(ptc)
    custom_fields = _make_custom_fields(ptc)
    pair_core = _make_pair_force(ptc, include_nucleolus_attraction=False)
    pair_full = _make_pair_force(ptc, include_nucleolus_attraction=True)
    core_forces = [fene_bonds, harmonic_bonds, harmonic_angles, pair_core, wall_force] + custom_fields
    full_forces = [fene_bonds, harmonic_bonds, harmonic_angles, pair_full, wall_force] + custom_fields

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=group_mobile)
    fire_simulation.operations.computes.append(thermo)

    _run_fire_if_needed(
        simulation=fire_simulation, ptc=ptc,
        calib_traj_path=calib_traj_path, lattice_init_path=lattice_init_path,
        group_all=group_all, thermo=thermo,
        core_forces=core_forces, full_forces=full_forces,
        n_particles=n_particles, spb_idx=spb_idx, do_fire=do_fire,
    )

    if int(ptc.n_run_steps) <= 0:
        info("run", "n_run_steps = 0, skipped")
        return

    _log_run_metadata(ptc)
    starts = np.concatenate([[0], np.cumsum(np.asarray(l_poly[:-1], dtype=np.int64))]).astype(np.int64)

    n_reps = int(ptc.production_replicates)
    info("run", f"{n_reps} replicate(s) x {int(ptc.n_run_steps)} steps  dt={ptc.dt_langevin}")
    t0 = time.time()
    for rep_idx in range(n_reps):
        _run_one_production(
            device=device, ptc=ptc, calib_traj_path=calib_traj_path,
            spb_idx=spb_idx, rep_idx=rep_idx, outdir=out,
            l_poly=l_poly, starts=starts,
        )
    info("run", f"all {n_reps} replicate(s) done in {time.time() - t0:.1f}s -> {out}")

    if bool(ptc.hic_enable):
        hic.make_hic_from_directory(out)
