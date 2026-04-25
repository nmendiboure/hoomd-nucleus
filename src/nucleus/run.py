import math
import os
import time

import gsd.hoomd
import hoomd

import nucleus.build as build
import nucleus.custom as custom
import nucleus.genome as gn
import nucleus.methods as md
import nucleus.protocol as protocol


def run(config_path: str, outdir: str = None):
    """Main simulation driver: build initial config → FIRE → Langevin."""

    # ── I.  Load configuration ────────────────────────────────────────────
    ptc     = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, "data") if outdir else os.path.join(project_dir, "data")
    out  = os.path.join(data, barcode)
    os.makedirs(data, exist_ok=True)

    lattice_init_path = os.path.join(out, "lattice_init.gsd")
    calib_traj_path   = os.path.join(out, "calibration.gsd")
    traj_gsd_path     = os.path.join(out, "trajectory.gsd")
    traj_h5_path      = os.path.join(out, "trajectory.h5")

    new_barcode = md.check_barcode(barcode, data, config_path)
    do_fire     = new_barcode or ptc.force_fire

    for path in [lattice_init_path, traj_gsd_path]:
        if os.path.exists(path):
            os.remove(path)

    # ── II.  Build initial frame ──────────────────────────────────────────
    device     = md.get_device(ptc.notice_level)
    simulation = hoomd.Simulation(device=device, seed=ptc.seed)

    if ptc.blender:
        obj_path = os.path.join(out, f"sphere{ptc.nucleus_radius}.obj")
        if not os.path.exists(obj_path):
            md.make_blender_sphere(ptc.nucleus_radius, obj_path)

    frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly = build.set_chromosomes(
        protocol=ptc, npz_path=os.path.join(out, "configuration.npz"),
    )
    n_particles = frame.particles.N

    with gsd.hoomd.open(name=lattice_init_path, mode="x") as f:
        f.append(frame)

    # ── III.  Particle filters ────────────────────────────────────────────
    group_all      = hoomd.filter.All()
    group_spb      = hoomd.filter.Tags([int(spb_idx)])
    group_chromatin = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    # ── IV.  Forces ───────────────────────────────────────────────────────
    eps   = ptc.lj_epsilon
    sigma = ptc.lj_sigma
    kt    = ptc.lj_kt
    r_wca = 2 ** (1 / 6) * sigma      # = lj_r_cut = 1.12246

    # --- Backbone: FENE+WCA (no WCA within the bond, handled by FENEWCA) --
    fene_bonds = hoomd.md.bond.FENEWCA()
    fene_bonds.params["backbone"] = dict(
        k=ptc.k_fene, r0=ptc.r0_fene, epsilon=0.0, sigma=sigma, delta=0.0
    )
    # cen_spb tether is harmonic; disable FENE for that bond type
    fene_bonds.params["cen_spb"] = dict(
        k=0.0, r0=10.0 * ptc.nucleus_radius, epsilon=0.0, sigma=sigma, delta=0.0
    )

    # --- Centromere–SPB tether: harmonic ------------------------------------
    harmonic_bonds = hoomd.md.bond.Harmonic()
    harmonic_bonds.params["backbone"] = dict(k=0.0, r0=1.0)
    harmonic_bonds.params["cen_spb"]  = dict(k=ptc.k_cen_spb, r0=ptc.r0_cen_spb)

    # --- Bending stiffness: harmonic angle ---------------------------------
    harmonic_angles = hoomd.md.angle.Harmonic()
    harmonic_angles.params["backbone"] = dict(k=ptc.k_angle, t0=ptc.r0_angle)

    # --- Pair interactions: WCA for all, LJ well for rdna–rdna -------------
    nlist = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    slj   = hoomd.md.pair.ForceShiftedLJ(nlist=nlist, default_r_cut=r_wca)

    for i, t1 in enumerate(gn.BEAD_TYPES):
        for t2 in gn.BEAD_TYPES[i:]:
            slj.params[(t1, t2)] = dict(epsilon=eps, sigma=sigma)
            slj.r_cut[(t1, t2)]  = r_wca

    # rDNA self-attraction: deeper well → nucleolus compaction
    slj.params[("rdna", "rdna")] = dict(epsilon=ptc.epsilon_rdna, sigma=sigma)
    slj.r_cut[("rdna", "rdna")]  = ptc.r_cut_rdna

    # Weak dna ↔ rdna cross-attraction: surface contacts only.
    # Applied uniformly to dna/cen/telo paired with rdna so the chromatin
    # types remain interchangeable for non-rDNA chromatin behaviour.
    for non_rdna in ("dna", "cen", "telo"):
        slj.params[(non_rdna, "rdna")] = dict(
            epsilon=ptc.epsilon_dna_rdna, sigma=sigma
        )
        slj.r_cut[(non_rdna, "rdna")] = ptc.r_cut_dna_rdna

    # Note: extra (non-genomic) rDNA filler beads share the "rdna" type and
    # therefore inherit (rdna, rdna) strong attraction and (rdna, *) cross
    # interactions automatically. No separate type is needed; Hi-C exclusion
    # of these extra beads is purely positional (idx ≥ n_chrom).

    # --- Nuclear envelope wall: WCA (disabled for SPB) --------------------
    walls    = [hoomd.wall.Sphere(radius=ptc.nucleus_radius, inside=True, open=False)]
    slj_wall = hoomd.md.external.wall.ForceShiftedLJ(walls=walls)
    slj_wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
    slj_wall.params["spb"]  = dict(epsilon=0.0,  sigma=sigma, r_cut=0.0)

    # FIRE and production share the same force set. The nucleolus is
    # pre-formed at initialisation (chr XII rDNA snake-filled in the
    # ellipsoidal region + nuc_scaffold filler, see build.py); strong
    # cross-attraction maintains it as a single attractive phase, weak
    # dna-rdna attraction allows surface contacts, and an optional soft
    # field anchors the phase to the target ellipsoidal shape.
    fire_forces = [fene_bonds, harmonic_bonds, harmonic_angles, slj, slj_wall]

    # --- Optional soft nucleolar field on ALL rDNA beads -------------------
    # Acts on chain rDNA + extra rDNA filler (same typeid). U = (k/2)(q-1)^2
    # outside the ellipsoid, zero inside. Anchors the nucleolar phase to the
    # target geometry against isotropic LJ relaxation.
    if ptc.nucleolar_field_k > 0.0:
        nuc_field = custom.NucleolarField(
            k              = ptc.nucleolar_field_k,
            center         = ptc.nucleolus_center,
            axes           = (ptc.nucleolus_a, ptc.nucleolus_b, ptc.nucleolus_c),
            target_typeids = (gn.BEAD_TYPES.index("rdna"),),
        )
        fire_forces.append(nuc_field)
        print(
            f"  [run] nucleolar field active: k={ptc.nucleolar_field_k}, "
            f"axes=({ptc.nucleolus_a},{ptc.nucleolus_b},{ptc.nucleolus_c})"
        )

    run_forces  = fire_forces

    # --- Thermodynamic observables -----------------------------------------
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=group_chromatin)
    simulation.operations.computes.append(thermo)

    # ── V.  FIRE calibration ──────────────────────────────────────────────
    if not do_fire and os.path.exists(calib_traj_path):
        print("Calibration already done — loading last frame.")
        simulation.create_state_from_gsd(calib_traj_path)
    else:
        if os.path.exists(calib_traj_path):
            os.remove(calib_traj_path)
        simulation.create_state_from_gsd(lattice_init_path)

        gsd_fire_writer = hoomd.write.GSD(
            filename=calib_traj_path,
            trigger=hoomd.trigger.Periodic(ptc.fire_dump_period),
            dynamic=["property", "momentum", "topology", "attribute"],
            filter=group_all,
            mode="xb",
        )
        build.fire_calibration(
            simulation   = simulation,
            ptc          = ptc,
            gsd_writer   = gsd_fire_writer,
            n_particles  = n_particles,
            thermo       = thermo,
            forces       = fire_forces,
            tol          = 1e-2,
            spb_idx      = spb_idx,
        )

    simulation.state.thermalize_particle_momenta(filter=group_chromatin, kT=kt)

    # ── VI.  Production run (Langevin) ─────────────────────────────────────
    if ptc.n_run_steps <= 0:
        print("n_run_steps = 0 — skipping production run.")
        return

    langevin       = hoomd.md.methods.Langevin(filter=group_chromatin, kT=kt)
    run_integrator = hoomd.md.Integrator(
        dt      = ptc.dt_langevin,
        methods = [langevin],
        forces  = run_forces,
    )
    simulation.operations.integrator = run_integrator

    update_every  = 5000
    print_action  = custom.DisplayBar(n=ptc.n_run_steps, update_period=update_every)
    print_updater = hoomd.update.CustomUpdater(action=print_action, trigger=update_every)
    simulation.operations.updaters.append(print_updater)

    gsd_writer = hoomd.write.GSD(
        filename = traj_gsd_path,
        trigger  = hoomd.trigger.Periodic(ptc.run_dump_period),
        dynamic  = ["property", "momentum", "topology", "attribute"],
        filter   = group_all,
        mode     = "xb",
    )
    simulation.operations.writers.append(gsd_writer)

    h5_action = custom.HDF5Writer(
        hdf5_path  = traj_h5_path,
        mode       = "w",
        properties = [("particles", "position")],
    )
    h5_action.add_force(
        bond_fene       = fene_bonds,
        bond_harmonic   = harmonic_bonds,
        angle_harmonic  = harmonic_angles,
        pair_lj         = slj,
        wall_lj         = slj_wall,
    )
    h5_writer = hoomd.write.CustomWriter(
        action  = h5_action,
        trigger = hoomd.trigger.Periodic(ptc.run_dump_period),
    )
    simulation.operations.writers.append(h5_writer)

    tau   = md.get_tau(ptc.bead_length, ptc.bead_mass, ptc.temp,
                       ptc.lj_sigma, ptc.lj_mass, ptc.lj_kt)
    t_sim = md.get_total_simu_time(tau, ptc.dt_langevin, ptc.n_run_steps)
    print(f"tau = {tau} s | dt = {ptc.dt_langevin * tau:.3e} s | "
          f"total = {t_sim:.3e} s")

    simulation.run(ptc.n_run_steps)
    time.sleep(1)
    print("Simulation done.")