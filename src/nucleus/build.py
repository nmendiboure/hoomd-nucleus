import gsd.hoomd
import hoomd
import numpy as np

import nucleus.genome as gn
import nucleus.methods as md
import nucleus.protocol as pt


def set_chromosomes(protocol: pt.Protocol, npz_path: str = None):
    """
    Build a robust Rabl-like initial state.

    Design goals:
    - centromeres clustered near the SPB,
    - telomeres biased to the periphery,
    - chr XII rDNA enriched inside the nucleolar compartment,
    - all remaining chromosomes still fill the non-nucleolar volume broadly,
    - every backbone bond starts close to the target bond length,
    - no dependence on FIRE to fix impossible geometry.
    """
    R = protocol.nucleus_radius
    spb = protocol.spb_position.copy()
    bin_size = protocol.bin_size

    typeid, chr_id, l_poly, cen_ids, telo_ids, rdna_ids = gn.build_chromatin_arrays(bin_size)
    n_chromatin = int(np.sum(l_poly))
    n_total = n_chromatin + 1
    spb_idx = n_chromatin

    particles_typeid = np.concatenate([typeid, [gn.BEAD_TYPES.index("spb")]]).astype(np.uint32)
    particles_mass = np.ones(n_total, dtype=np.float64) * protocol.lj_mass
    particles_mass[spb_idx] = 1.0e4 * protocol.lj_mass

    positions = np.zeros((n_total, 3), dtype=np.float64)
    positions[spb_idx] = spb

    start_indices = np.cumsum([0] + l_poly[:-1])
    placed = [spb]

    for c in range(gn.N_CHR):
        n = l_poly[c]
        start = start_indices[c]
        chr_positions = np.zeros((n, 3), dtype=np.float64)

        cen_global = int(cen_ids[c])
        cen_local = cen_global - start
        n_left = cen_local
        n_right = (n - 1) - cen_local

        cen_pos = md.sample_centromere_position(
            spb=spb,
            shell_radius=protocol.rabl_cen_shell,
            nucleus_radius=R,
            margin=protocol.backbone_margin,
            placed=placed,
            min_dist=0.8 * protocol.min_initial_separation,
            max_tries=max(500, protocol.init_max_tries),
        )
        chr_positions[cen_local] = cen_pos
        placed.append(cen_pos)

        avoid_direction = spb
        prefer_left_nucleolus = False
        prefer_right_nucleolus = (c == gn.RDNA_CHR_IDX)

        if n_left > 0:
            tel5_pos = md.sample_telomere_position(
                cen_pos=cen_pos,
                arm_len=n_left,
                nucleus_radius=R,
                shell_thickness=protocol.telomere_shell_thickness,
                margin=protocol.backbone_margin,
                avoid_direction=avoid_direction,
                bias_away_from_spb=protocol.telomere_bias_away_from_spb,
                nucleolus_center=protocol.nucleolus_center,
                nucleolus_radius=protocol.nucleolus_radius,
                prefer_nucleolus=prefer_left_nucleolus,
                placed=placed,
                min_dist=protocol.min_initial_separation,
                max_tries=max(1000, protocol.init_max_tries),
            )
            arm = md.place_chromosome_arm(
                start=cen_pos,
                end=tel5_pos,
                n_bonds=n_left,
                bond_length=protocol.backbone_bond_length,
                nucleus_radius=R,
                margin=protocol.backbone_margin,
                placed=placed,
                min_dist=protocol.min_initial_separation,
                nucleolus_center=protocol.nucleolus_center,
                nucleolus_radius=protocol.nucleolus_radius,
                allow_nucleolus=prefer_left_nucleolus,
                noise=protocol.bridge_noise,
            )
            for k in range(n_left + 1):
                chr_positions[cen_local - k] = arm[k]
            placed.extend(arm[1:])

        if n_right > 0:
            tel3_pos = md.sample_telomere_position(
                cen_pos=cen_pos,
                arm_len=n_right,
                nucleus_radius=R,
                shell_thickness=protocol.telomere_shell_thickness,
                margin=protocol.backbone_margin,
                avoid_direction=avoid_direction,
                bias_away_from_spb=protocol.telomere_bias_away_from_spb,
                nucleolus_center=protocol.nucleolus_center,
                nucleolus_radius=protocol.nucleolus_radius,
                prefer_nucleolus=prefer_right_nucleolus,
                placed=placed,
                min_dist=protocol.min_initial_separation,
                max_tries=max(1000, protocol.init_max_tries),
            )
            arm = md.place_chromosome_arm(
                start=cen_pos,
                end=tel3_pos,
                n_bonds=n_right,
                bond_length=protocol.backbone_bond_length,
                nucleus_radius=R,
                margin=protocol.backbone_margin,
                placed=placed,
                min_dist=protocol.min_initial_separation,
                nucleolus_center=protocol.nucleolus_center,
                nucleolus_radius=protocol.nucleolus_radius,
                allow_nucleolus=prefer_right_nucleolus,
                noise=protocol.bridge_noise,
            )
            for k in range(n_right + 1):
                chr_positions[cen_local + k] = arm[k]
            placed.extend(arm[1:])

        positions[start:start + n] = chr_positions

    bonds_types = ["backbone", "cen_spb"]
    backbone_bonds = []
    for c in range(gn.N_CHR):
        start = start_indices[c]
        n = l_poly[c]
        for i in range(n - 1):
            backbone_bonds.append([start + i, start + i + 1])
    backbone_bonds = np.array(backbone_bonds, dtype=np.int32)

    cen_spb_bonds = np.array([[int(cen), spb_idx] for cen in cen_ids], dtype=np.int32)

    bonds_group = np.vstack([backbone_bonds, cen_spb_bonds])
    bonds_typeid = np.concatenate([
        np.zeros(len(backbone_bonds), dtype=np.uint32),
        np.ones(len(cen_spb_bonds), dtype=np.uint32),
    ])

    angles_types = ["backbone"]
    angles_group = []
    for c in range(gn.N_CHR):
        start = start_indices[c]
        n = l_poly[c]
        for i in range(n - 2):
            angles_group.append([start + i, start + i + 1, start + i + 2])
    angles_group = np.array(angles_group, dtype=np.int32)
    angles_typeid = np.zeros(len(angles_group), dtype=np.uint32)

    box_size = 4 * R

    frame = gsd.hoomd.Frame()
    frame.configuration.box = [box_size] * 3 + [0] * 3
    frame.configuration.dimensions = 3

    frame.particles.N = n_total
    frame.particles.types = gn.BEAD_TYPES
    frame.particles.typeid = particles_typeid
    frame.particles.position = positions
    frame.particles.mass = particles_mass

    frame.bonds.N = len(bonds_group)
    frame.bonds.types = bonds_types
    frame.bonds.typeid = bonds_typeid
    frame.bonds.group = bonds_group

    frame.angles.N = len(angles_group)
    frame.angles.types = angles_types
    frame.angles.typeid = angles_typeid
    frame.angles.group = angles_group

    frame.pairs.N = 0
    frame.pairs.group = []
    frame.pairs.typeid = []
    frame.pairs.types = []

    n_overlaps = md.count_overlaps(positions[:-1], 0.7 * protocol.lj_sigma)
    print("\n")
    print(f"{gn.N_CHR} chromosomes, bin_size = {bin_size} bp/bead")
    print(f"{n_chromatin} chromatin beads (+ 1 SPB)")
    print(f"{len(bonds_group)} bonds, {len(angles_group)} angles")
    print(f"box_size = {box_size} sigma, R = {R} sigma")
    print(f"telomeres: {len(telo_ids)}, rDNA beads: {len(rdna_ids)}")
    print(f"nucleolus radius = {protocol.nucleolus_radius:.3f} sigma")
    print(f"initial close contacts (<0.7 sigma): {n_overlaps}")
    print("\n")

    if npz_path:
        np.savez(
            npz_path,
            typeid=particles_typeid,
            chr_id=chr_id,
            l_poly=np.array(l_poly, dtype=np.int32),
            cen_ids=cen_ids,
            telo_ids=telo_ids,
            rdna_ids=rdna_ids,
            spb_idx=np.int32(spb_idx),
            bonds_group=bonds_group,
            bonds_typeid=bonds_typeid,
            bonds_types=np.array(bonds_types),
            angles_group=angles_group,
            angles_typeid=angles_typeid,
            angles_types=np.array(angles_types),
        )
        print(f"Configuration saved to {npz_path}")

    return frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly


def _run_fire_blocks(simulation, fire_integrator, thermo, n_particles, n_blocks, n_steps, label):
    print(f"{label}...")
    simulation.run(0)
    print(
        f"kin temp = {thermo.kinetic_temperature:.3g}, "
        f"E_P/N = {thermo.potential_energy / n_particles:.3g}"
    )

    for i in range(n_blocks):
        simulation.run(n_steps)
        print(
            f"{label} block #{i + 1}, "
            f"kin temp = {thermo.kinetic_temperature:.3g}, "
            f"E_P/N = {thermo.potential_energy / n_particles:.3g}"
        )
        if fire_integrator.converged:
            print(f"{label} converged at block {i + 1}")
            break


def fire_calibration(
        simulation,
        ptc,
        gsd_optimized_writer,
        n_particles,
        thermodynamic_properties,
        soft_forces,
        full_forces,
        tol,
        spb_idx,
):
    """
    Actual two-stage FIRE.

    Stage 1
    -------
    harmonic backbone + soft pair repulsion + wall + soft cen-SPB tether

    Stage 2
    -------
    final FENEWCA backbone + angle rigidity + full repulsive interactions
    """
    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_integ = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    simulation.operations.writers.append(gsd_optimized_writer)

    fire_soft = hoomd.md.minimize.FIRE(
        dt=ptc.dt_fire,
        force_tol=tol,
        angmom_tol=tol,
        energy_tol=tol,
        forces=soft_forces,
        methods=[hoomd.md.methods.DisplacementCapped(
            filter=group_integ,
            maximum_displacement=ptc.displacement_cap,
        )],
    )
    simulation.operations.integrator = fire_soft
    _run_fire_blocks(
        simulation=simulation,
        fire_integrator=fire_soft,
        thermo=thermodynamic_properties,
        n_particles=n_particles,
        n_blocks=max(1, ptc.pre_relax_steps // max(ptc.n_fire_steps, 1)),
        n_steps=ptc.n_fire_steps,
        label="Pre-relaxation FIRE",
    )

    fire_full = hoomd.md.minimize.FIRE(
        dt=ptc.dt_fire,
        force_tol=tol,
        angmom_tol=tol,
        energy_tol=tol,
        forces=full_forces,
        methods=[hoomd.md.methods.DisplacementCapped(
            filter=group_integ,
            maximum_displacement=ptc.displacement_cap,
        )],
    )
    simulation.operations.integrator = fire_full
    _run_fire_blocks(
        simulation=simulation,
        fire_integrator=fire_full,
        thermo=thermodynamic_properties,
        n_particles=n_particles,
        n_blocks=ptc.n_fire_blocks,
        n_steps=ptc.n_fire_steps,
        label="Full FIRE",
    )

    simulation.operations.writers.pop()
    print("Calibration completed")
