import gsd.hoomd
import hoomd
import numpy as np

import nucleus.genome as gn
import nucleus.methods as md
import nucleus.protocol as pt


def set_chromosomes(protocol: pt.Protocol, npz_path: str = None):
    """
    Build the HOOMD initial frame for the yeast nucleus in Rabl conformation.

    Strategy
    --------
    - One SPB particle fixed at (-spb_wall_fraction * R, 0, 0).
    - Each centromere is placed in a small shell of radius `rabl_cen_shell`
      around the SPB.
    - Each telomere is placed near the envelope (r = R-0.5) but NOT stuck to it,
      biased away from the SPB hemisphere. For chr XII, both telomeres are biased
      towards the nucleolus region (opposite side of the SPB) so that the rDNA
      segment occupies ~1/3 of the nucleus on that side.
    - Every chromosome arm (cen -> telo) is traced by a constrained bridge
      random walk of bond length 1 sigma, confined inside the sphere of
      radius R-0.5.
    """

    R = protocol.nucleus_radius
    spb = protocol.spb_position.copy()
    bin_size = protocol.bin_size

    # ── Genome-based arrays ──────────────────────────────────────────────────
    typeid, chr_id, l_poly, cen_ids, telo_ids, rdna_ids = gn.build_chromatin_arrays(bin_size)
    n_chromatin = int(np.sum(l_poly))
    n_total = n_chromatin + 1                        # +1 for SPB
    spb_idx = n_chromatin                            # last particle

    # Full particle arrays (chromatin + SPB)
    particles_typeid = np.concatenate([typeid, [gn.BEAD_TYPES.index("spb")]]).astype(np.uint32)
    particles_mass = np.ones(n_total, dtype=np.float64) * protocol.lj_mass
    particles_mass[spb_idx] = 1e4 * protocol.lj_mass  # effectively frozen

    positions = np.zeros((n_total, 3), dtype=np.float64)
    positions[spb_idx] = spb

    # ── Place each chromosome arm ────────────────────────────────────────────
    start_indices = np.cumsum([0] + l_poly[:-1])

    for c in range(gn.N_CHR):
        n = l_poly[c]
        start = start_indices[c]
        chr_positions = np.zeros((n, 3))

        # Centromere placement near the SPB
        cen_pos = md.random_point_in_ball(spb, protocol.rabl_cen_shell)
        cen_pos *= min(1.0, (R - 1.0) / max(np.linalg.norm(cen_pos), 1e-9))

        # Find centromere local index
        cen_local = int(cen_ids[c] - start)
        chr_positions[cen_local] = cen_pos

        n_left = cen_local                 # bonds in left arm (cen -> tel 5')
        n_right = (n - 1) - cen_local      # bonds in right arm (cen -> tel 3')

        # Telomere placement
        # Chr XII right arm holds the rDNA -> nucleolus: bias to +X (opposite SPB).
        avoid = spb
        avoid_cos_left = 0.3
        avoid_cos_right = 0.3
        if c == gn.RDNA_CHR_IDX:
            avoid_cos_right = -0.3   # strongly biased to +X (opposite SPB)

        tel5_pos = md.random_telomere_position(
            radius=R - 0.5, near_cen=cen_pos,
            max_chord=0.95 * n_left if n_left > 0 else R,
            avoid=avoid, avoid_cos=avoid_cos_left,
        )
        tel3_pos = md.random_telomere_position(
            radius=R - 0.5, near_cen=cen_pos,
            max_chord=0.95 * n_right if n_right > 0 else R,
            avoid=avoid, avoid_cos=avoid_cos_right,
        )

        if n_left > 0:
            chr_positions[0] = tel5_pos
            arm = md.bridge_random_walk(
                start=cen_pos, end=tel5_pos, n_bonds=n_left, step=1.0, R_sphere=R,
            )
            # arm ordered cen -> tel5'; write back reversed on the left of cen
            for k in range(n_left + 1):
                chr_positions[cen_local - k] = arm[k]

        if n_right > 0:
            chr_positions[n - 1] = tel3_pos
            arm = md.bridge_random_walk(
                start=cen_pos, end=tel3_pos, n_bonds=n_right, step=1.0, R_sphere=R,
            )
            for k in range(n_right + 1):
                chr_positions[cen_local + k] = arm[k]

        positions[start:start + n] = chr_positions

    # ── Bonds ────────────────────────────────────────────────────────────────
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

    # ── Angles ───────────────────────────────────────────────────────────────
    angles_types = ["backbone"]
    angles_group = []
    for c in range(gn.N_CHR):
        start = start_indices[c]
        n = l_poly[c]
        for i in range(n - 2):
            angles_group.append([start + i, start + i + 1, start + i + 2])
    angles_group = np.array(angles_group, dtype=np.int32)
    angles_typeid = np.zeros(len(angles_group), dtype=np.uint32)

    # ── GSD frame ────────────────────────────────────────────────────────────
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

    print("\n")
    print(f"{gn.N_CHR} chromosomes, bin_size = {bin_size} bp/bead")
    print(f"{n_chromatin} chromatin beads (+ 1 SPB)")
    print(f"{len(bonds_group)} bonds, {len(angles_group)} angles")
    print(f"box_size = {box_size} sigma, R = {R} sigma")
    print(f"telomeres: {len(telo_ids)}, rDNA beads: {len(rdna_ids)}")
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


def fire_calibration(
        simulation,
        ptc,
        gsd_optimized_writer,
        n_particles,
        thermodynamic_properties,
        forces,
        tol,
        spb_idx,
):
    """
    Two-pass FIRE minimization:
      - Pass 1: soft DPD-conservative pair force to resolve initial overlaps
                without blowing up FENE bonds.
      - Pass 2: full LJ + FENE forces to reach the actual energy minimum.

    The SPB is excluded from the integration (filtered out) so it stays at
    its initial position at the nuclear envelope.
    """
    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_integ = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    fire_integrator = hoomd.md.minimize.FIRE(
        dt=ptc.dt_fire,
        force_tol=tol,
        angmom_tol=tol,
        energy_tol=tol,
        forces=forces,
        methods=[hoomd.md.methods.DisplacementCapped(
            filter=group_integ, maximum_displacement=0.05
        )],
    )

    simulation.operations.integrator = fire_integrator
    simulation.operations.writers.append(gsd_optimized_writer)

    print("Calibrating the system (FIRE)...")
    simulation.run(0)
    print(
        f'kin temp = {thermodynamic_properties.kinetic_temperature:.3g}, '
        f'E_P/N = {thermodynamic_properties.potential_energy / n_particles:.3g}'
    )

    for i in range(ptc.n_fire_blocks):
        simulation.run(ptc.n_fire_steps)
        print(
            f'FIRE block #{i + 1}, '
            f'kin temp = {thermodynamic_properties.kinetic_temperature:.3g}, '
            f'E_P/N = {thermodynamic_properties.potential_energy / n_particles:.3g}'
        )
        if fire_integrator.converged:
            print(f"FIRE converged at block {i + 1}")
            break

    for _ in range(len(fire_integrator.forces)):
        fire_integrator.forces.pop()
    for _ in range(len(fire_integrator.methods)):
        fire_integrator.methods.pop()
    simulation.operations.writers.pop(0)
    print("Calibration completed")
