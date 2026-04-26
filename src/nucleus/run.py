from __future__ import annotations

import os
import time

import gsd.hoomd
import hoomd

import nucleus.build as build
import nucleus.custom as custom
import nucleus.genome as gn
import nucleus.methods as md
import nucleus.protocol as protocol


def _make_bond_forces(ptc):
    sigma = float(ptc.lj_sigma)

    fene_bonds = hoomd.md.bond.FENEWCA()
    fene_bonds.params["backbone"] = dict(
        k=float(ptc.k_fene),
        r0=float(ptc.r0_fene),
        epsilon=0.0,
        sigma=sigma,
        delta=0.0,
    )
    fene_bonds.params["cen_spb"] = dict(
        k=0.0,
        r0=10.0 * float(ptc.nucleus_radius),
        epsilon=0.0,
        sigma=sigma,
        delta=0.0,
    )

    harmonic_bonds = hoomd.md.bond.Harmonic()
    harmonic_bonds.params["backbone"] = dict(k=0.0, r0=1.0)
    harmonic_bonds.params["cen_spb"] = dict(k=float(ptc.k_cen_spb), r0=float(ptc.r0_cen_spb))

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
                    epsilon=float(ptc.epsilon_chromatin_nucleolus),
                    sigma=sigma,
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
        fields.append(
            custom.NucleolarField(
                k=float(ptc.nucleolar_field_k),
                center=ptc.nucleolus_center,
                axes=(float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c)),
                target_typeids=nuc_typeids,
            )
        )
        print(
            f"  [run] nucleolar field active: k={ptc.nucleolar_field_k}, "
            f"axes=({ptc.nucleolus_a:.2f},{ptc.nucleolus_b:.2f},{ptc.nucleolus_c:.2f})"
        )

    if float(ptc.telomere_peripheral_k) > 0.0:
        fields.append(
            custom.TelomerePeripheralField(
                k=float(ptc.telomere_peripheral_k),
                target_radius=float(ptc.telomere_target_radius_fraction) * float(ptc.nucleus_radius),
                target_typeids=[gn.BEAD_TYPES.index("telo")],
            )
        )
        print(
            f"  [run] telomere peripheral field active: k={ptc.telomere_peripheral_k}, "
            f"target_r={float(ptc.telomere_target_radius_fraction) * float(ptc.nucleus_radius):.2f}"
        )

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


def run(config_path: str, outdir: str = None):
    """Main simulation driver: build initial config → staged FIRE → Langevin."""

    # ── I. Load configuration ─────────────────────────────────────────────
    ptc = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, "data") if outdir else os.path.join(project_dir, "data")
    out = os.path.join(data, barcode)
    os.makedirs(data, exist_ok=True)

    lattice_init_path = os.path.join(out, "lattice_init.gsd")
    calib_traj_path = os.path.join(out, "calibration.gsd")
    traj_gsd_path = os.path.join(out, "trajectory.gsd")

    new_barcode = md.check_barcode(barcode, data, config_path)
    do_fire = new_barcode or bool(ptc.force_fire) or not os.path.exists(calib_traj_path)

    for path in [lattice_init_path, traj_gsd_path]:
        if os.path.exists(path):
            os.remove(path)

    # ── II. Build initial frame ───────────────────────────────────────────
    device = md.get_device(int(ptc.notice_level))
    simulation = hoomd.Simulation(device=device, seed=int(ptc.seed))

    if bool(ptc.blender):
        obj_path = os.path.join(out, f"sphere_R{ptc.nucleus_radius}.obj")
        if not os.path.exists(obj_path):
            md.make_blender_sphere(float(ptc.nucleus_radius), obj_path)

    frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly = build.set_chromosomes(
        protocol=ptc,
        npz_path=os.path.join(out, "configuration.npz"),
    )
    n_particles = frame.particles.N

    with gsd.hoomd.open(name=lattice_init_path, mode="x") as f:
        f.append(frame)

    # ── III. Particle filters ─────────────────────────────────────────────
    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_mobile = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    # ── IV. Forces ────────────────────────────────────────────────────────
    fene_bonds, harmonic_bonds, harmonic_angles = _make_bond_forces(ptc)
    wall_force = _make_wall_force(ptc)
    custom_fields = _make_custom_fields(ptc)

    pair_core = _make_pair_force(ptc, include_nucleolus_attraction=False)
    pair_full = _make_pair_force(ptc, include_nucleolus_attraction=True)

    core_forces = [fene_bonds, harmonic_bonds, harmonic_angles, pair_core, wall_force] + custom_fields
    full_forces = [fene_bonds, harmonic_bonds, harmonic_angles, pair_full, wall_force] + custom_fields

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=group_mobile)
    simulation.operations.computes.append(thermo)

    # ── V. Staged FIRE calibration ────────────────────────────────────────
    if not do_fire and os.path.exists(calib_traj_path):
        print("Calibration already done — loading last frame.")
        simulation.create_state_from_gsd(calib_traj_path)
    else:
        if os.path.exists(calib_traj_path):
            os.remove(calib_traj_path)
        simulation.create_state_from_gsd(lattice_init_path)

        def make_fire_writer(mode: str):
            """Create a fresh GSD writer for one FIRE stage.

            HOOMD writers cannot safely be reused after they have been
            attached/detached from a simulation. The first FIRE stage creates
            the calibration trajectory; the second appends to it.
            """
            return hoomd.write.GSD(
                filename=calib_traj_path,
                trigger=hoomd.trigger.Periodic(int(ptc.fire_dump_period)),
                dynamic=["property"],
                filter=group_all,
                mode=mode,
            )

        build.fire_calibration(
            simulation=simulation,
            ptc=ptc,
            gsd_writer=make_fire_writer("xb"),
            n_particles=n_particles,
            thermo=thermo,
            forces=core_forces,
            spb_idx=spb_idx,
            n_blocks=int(ptc.n_fire_core_blocks),
            n_steps=int(ptc.n_fire_steps),
            label="FIRE core-WCA",
        )

        build.fire_calibration(
            simulation=simulation,
            ptc=ptc,
            gsd_writer=make_fire_writer("ab"),
            n_particles=n_particles,
            thermo=thermo,
            forces=full_forces,
            spb_idx=spb_idx,
            n_blocks=int(ptc.n_fire_full_blocks),
            n_steps=int(ptc.n_fire_steps),
            label="FIRE full",
        )

    simulation.state.thermalize_particle_momenta(filter=group_mobile, kT=float(ptc.lj_kt))

    # ── VI. Production run ────────────────────────────────────────────────
    if int(ptc.n_run_steps) <= 0:
        print("n_run_steps = 0 — skipping production run.")
        return

    langevin = hoomd.md.methods.Langevin(filter=group_mobile, kT=float(ptc.lj_kt))
    _set_langevin_gamma(langevin, gn.BEAD_TYPES, float(ptc.langevin_gamma))

    run_integrator = hoomd.md.Integrator(
        dt=float(ptc.dt_langevin),
        methods=[langevin],
        forces=full_forces,
    )
    simulation.operations.integrator = run_integrator

    update_every = min(5000, max(1, int(ptc.n_run_steps)))
    print_action = custom.DisplayBar(n=int(ptc.n_run_steps), update_period=update_every)
    print_updater = hoomd.update.CustomUpdater(action=print_action, trigger=update_every)
    simulation.operations.updaters.append(print_updater)

    gsd_writer = hoomd.write.GSD(
        filename=traj_gsd_path,
        trigger=hoomd.trigger.Periodic(int(ptc.run_dump_period)),
        dynamic=["property", "momentum", "topology", "attribute"],
        filter=group_all,
        mode="xb",
    )
    simulation.operations.writers.append(gsd_writer)

    reduced_time = float(ptc.dt_langevin) * int(ptc.n_run_steps)
    inertial_tau = md.get_tau_inertial(
        float(ptc.bead_length),
        float(ptc.bead_mass),
        float(ptc.temp),
        float(ptc.lj_mass),
        float(ptc.lj_sigma),
        float(ptc.lj_kt),
    )
    print(f"reduced time = {reduced_time:.3g} tau | dt = {ptc.dt_langevin} tau")
    print(f"metadata inertial tau = {inertial_tau:.3e} s (not a calibrated chromatin clock)")
    if float(ptc.seconds_per_tau) > 0.0:
        t_sim = md.get_total_simu_time(float(ptc.seconds_per_tau), float(ptc.dt_langevin), int(ptc.n_run_steps))
        print(f"MSD-calibrated time = {t_sim:.3e} s using seconds_per_tau={ptc.seconds_per_tau}")
    else:
        print("physical contact times disabled: set seconds_per_tau after MSD calibration")

    simulation.run(int(ptc.n_run_steps))
    time.sleep(1)
    print("Simulation done.")