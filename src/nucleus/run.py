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
    """Main simulation driver: build + FIRE + (optional) Langevin."""

    """--------------------------------------------
    I - Initialization
    --------------------------------------------"""
    ptc = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, 'data') if outdir else os.path.join(project_dir, 'data')
    out = os.path.join(data, barcode)

    lattice_init_path = os.path.join(out, "lattice_init.gsd")
    calib_traj_path = os.path.join(out, "calibration.gsd")
    trajectory_gsd_path = os.path.join(out, "trajectory.gsd")
    trajectory_hdf5_path = os.path.join(out, "trajectory.h5")

    new_barcode = md.check_barcode(barcode, data, config_path)
    do_fire = new_barcode or ptc.force_fire

    os.makedirs(data, exist_ok=True)
    for path in [lattice_init_path, trajectory_gsd_path]:
        if os.path.exists(path):
            os.remove(path)

    device = md.get_device(ptc.notice_level)
    simulation = hoomd.Simulation(device=device, seed=ptc.seed)

    """--------------------------------------------
    II - Build the environment
    --------------------------------------------"""

    radius = ptc.nucleus_radius

    if ptc.blender and not os.path.exists(os.path.join(out, f"sphere{radius}.obj")):
        md.make_blender_sphere(radius, os.path.join(out, f"sphere{radius}.obj"))

    frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly = build.set_chromosomes(
        protocol=ptc, npz_path=os.path.join(out, "configuration.npz"),
    )
    n_particles = frame.particles.N

    with gsd.hoomd.open(name=lattice_init_path, mode='x') as f:
        f.append(frame)

    """-------------------
    II - Groups
    -------------------"""
    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_chromatin = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    """--------------------------------------------
    III - Forces
    --------------------------------------------"""
    eps = ptc.lj_epsilon
    sigma = ptc.lj_sigma
    kt = ptc.lj_kt
    r_wca = 2 ** (1 / 6) * sigma

    """--------------------------------------
    III_1 - Bonds and angles
    --------------------------------------"""
    fene_bonds = hoomd.md.bond.FENEWCA()
    fene_bonds.params['backbone'] = dict(
        k=ptc.k_fene, r0=ptc.r0_fene, epsilon=0., sigma=sigma, delta=0.0,
    )
    # cen_spb bond handled by harmonic; FENE disabled but must be declared
    fene_bonds.params['cen_spb'] = dict(
        k=0., r0=10. * radius, epsilon=0., sigma=sigma, delta=0.0,
    )

    harmonic_bonds = hoomd.md.bond.Harmonic()
    harmonic_bonds.params['backbone'] = dict(k=0., r0=1.0)
    harmonic_bonds.params['cen_spb'] = dict(k=ptc.k_cen_spb, r0=ptc.r0_cen_spb)

    harmonic_angles = hoomd.md.angle.Harmonic()
    harmonic_angles.params['backbone'] = dict(k=ptc.k_angle_harmonic, t0=ptc.r0_angle_harmonic)

    """--------------------------------------
    III_2 - Pair interactions (shifted, repulsive)
    --------------------------------------"""
    nlist = hoomd.md.nlist.Cell(buffer=0.4, exclusions=[])
    slj = hoomd.md.pair.ForceShiftedLJ(nlist=nlist, default_r_cut=r_wca)

    # Default pair: WCA repulsive for every type combination
    for i, t1 in enumerate(gn.BEAD_TYPES):
        for t2 in gn.BEAD_TYPES[i:]:
            slj.params[(t1, t2)] = dict(epsilon=eps, sigma=sigma)
            slj.r_cut[(t1, t2)] = r_wca

    # Optional rDNA self-attraction (nucleolus)
    slj.params[('rdna', 'rdna')] = dict(epsilon=ptc.epsilon_rdna, sigma=sigma)
    slj.r_cut[('rdna', 'rdna')] = ptc.r_cut_rdna

    """--------------------------------------
    III_3 - Spherical nuclear envelope wall
    --------------------------------------"""
    walls = [hoomd.wall.Sphere(radius=radius, inside=True, open=False)]
    slj_wall = hoomd.md.external.wall.ForceShiftedLJ(walls=walls)
    slj_wall.params.default = dict(epsilon=eps, sigma=sigma, r_cut=r_wca)
    # SPB is already on the wall by construction, disable wall force on it
    slj_wall.params['spb'] = dict(epsilon=0.0, sigma=sigma, r_cut=0.0)

    forces_list = [fene_bonds, harmonic_bonds, harmonic_angles, slj, slj_wall]

    """--------------------------------------
    III_4 - Thermodynamics
    --------------------------------------"""
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=group_chromatin)
    simulation.operations.computes.append(thermo)

    """--------------------------------------------
    IV - FIRE Calibration
    --------------------------------------------"""
    if not do_fire and os.path.exists(calib_traj_path):
        print("o------------------------o")
        print("Calibration already done. Loading the calibration trajectory...")
        simulation.create_state_from_gsd(calib_traj_path)
        print(f"Calibration {calib_traj_path} loaded. \n")
        print("o------------------------o")
    else:
        if os.path.exists(calib_traj_path):
            os.remove(calib_traj_path)
        simulation.create_state_from_gsd(lattice_init_path)

        gsd_optimized_writer = hoomd.write.GSD(
            filename=calib_traj_path,
            trigger=hoomd.trigger.Periodic(ptc.fire_dump_period),
            dynamic=['property', 'momentum', 'topology', 'attribute'],
            filter=group_all,
            mode='xb',
        )

        build.fire_calibration(
            simulation=simulation,
            ptc=ptc,
            gsd_optimized_writer=gsd_optimized_writer,
            n_particles=n_particles,
            thermodynamic_properties=thermo,
            forces=forces_list,
            tol=1e-2,
            spb_idx=spb_idx,
        )

    simulation.state.thermalize_particle_momenta(filter=group_chromatin, kT=kt)

    """--------------------------------------------
    V - Production run (Langevin)
    --------------------------------------------"""
    if ptc.n_run_steps <= 0:
        print("n_run_steps <= 0, skipping production run.")
        return

    langevin = hoomd.md.methods.Langevin(filter=group_chromatin, kT=kt)
    run_integrator = hoomd.md.Integrator(
        dt=ptc.dt_langevin,
        methods=[langevin],
        forces=forces_list,
    )
    simulation.operations.integrator = run_integrator

    update_every = 5000
    print_action = custom.DisplayBar(n=ptc.n_run_steps, update_period=update_every)
    print_updater = hoomd.update.CustomUpdater(action=print_action, trigger=update_every)
    simulation.operations.updaters.append(print_updater)

    gsd_writer = hoomd.write.GSD(
        filename=trajectory_gsd_path,
        trigger=hoomd.trigger.Periodic(ptc.run_dump_period),
        dynamic=['property', 'momentum', 'topology', 'attribute'],
        filter=group_all,
        mode='xb',
    )
    simulation.operations.writers.append(gsd_writer)

    h5_props = [('particles', 'position')]
    h5_action = custom.HDF5Writer(
        hdf5_path=trajectory_hdf5_path,
        mode='w',
        properties=h5_props,
    )
    h5_action.add_force(
        bond_fene_force=fene_bonds,
        bond_harmonic_force=harmonic_bonds,
        angle_harmonic_force=harmonic_angles,
        pairwise_force=slj,
        wall_force=slj_wall,
    )
    h5_writer = hoomd.write.CustomWriter(
        action=h5_action,
        trigger=hoomd.trigger.Periodic(ptc.run_dump_period),
    )
    simulation.operations.writers.append(h5_writer)

    one_step_in_second = md.get_tau(
        bead_length=ptc.bead_length,
        bead_mass=ptc.bead_mass,
        T=ptc.temp,
        lj_sigma=ptc.lj_sigma,
        lj_mass=ptc.lj_mass,
        lj_kt=ptc.lj_kt,
    )

    total_seconds = one_step_in_second * ptc.n_run_steps * ptc.dt_langevin
    print("\no------------------------o")
    print(f"One timestep = {one_step_in_second} s")
    print(f"One Langevin dt = {ptc.dt_langevin * one_step_in_second} s")
    print(f"Total simulation time = {total_seconds} s")
    print("o------------------------o")

    print("Running the simulation...")
    simulation.run(ptc.n_run_steps)
    time.sleep(1)
    print("Simulation done.\n")
