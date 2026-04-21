"""
Build the initial HOOMD snapshot for the mitotic yeast nucleus.

Strategy
--------
1. Place the SPB at (-R × spb_wall_fraction, 0, 0).
2. For each chromosome, start a random walk from a position near the SPB
   (mimicking the Rabl configuration where centromeres are SPB-proximal).
3. Walk the left arm (5'→CEN) and right arm (CEN→3') as constrained random walks
   confined inside the sphere.
4. Force the telomere beads to the sphere surface.
5. Run FIRE energy minimization to remove all steric overlaps.

The snapshot is a gsd.hoomd.Frame compatible with HOOMD-blue 3.x / 6.x.
"""

from __future__ import annotations

import numpy as np
import gsd.hoomd

from .genome import (
    BEAD_TYPES, N_CHROMOSOMES,
    build_bead_table, chrom_n_beads, get_centromere_indices, get_index_groups,
    total_n_beads, BeadMetadata,
)
from .protocol import Protocol


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_snapshot(ptc: Protocol):
    """
    Construct the initial HOOMD GSD frame + metadata for the mitotic nucleus.

    Returns
    -------
    frame    : gsd.hoomd.Frame   ready to pass to sim.create_state_from_snapshot()
    table    : list[BeadMetadata]
    groups   : dict[str, np.ndarray]  bead type → global index array
    n_bins   : int   total number of genomic bins (= total chromatin beads)
    """
    rng = np.random.default_rng(ptc.seed)
    table = build_bead_table(ptc.bin_size)
    groups = get_index_groups(table)

    N_chrom = total_n_beads(ptc.bin_size)
    N_total = N_chrom + 1  # +1 for the SPB particle

    # ── Positions ─────────────────────────────────────────────────────────────
    positions = np.zeros((N_total, 3), dtype=np.float64)
    _place_chromosomes(positions, table, ptc, rng)

    # SPB: fixed at the -X pole, slightly inside the nuclear envelope
    spb_idx = N_chrom
    positions[spb_idx] = ptc.spb_position

    # ── Particle types ─────────────────────────────────────────────────────────
    type_ids = np.array([BEAD_TYPES.index(b.bead_type) for b in table], dtype=np.int32)
    # SPB gets its own type
    type_ids = np.append(type_ids, BEAD_TYPES.index("spb"))

    # ── Masses ────────────────────────────────────────────────────────────────
    masses = np.ones(N_total, dtype=np.float64)
    # SPB is ~10 000× heavier → effectively immobile without an explicit freeze.
    # In reality the SPB is embedded in the nuclear envelope (not free to diffuse).
    masses[spb_idx] = 10_000.0

    # ── Bonds ─────────────────────────────────────────────────────────────────
    backbone_bonds, cen_spb_bonds = _build_bonds(table, spb_idx, ptc)

    # ── Angles ────────────────────────────────────────────────────────────────
    angles = _build_angles(table)

    # ── Assemble GSD frame ────────────────────────────────────────────────────
    frame = gsd.hoomd.Frame()

    box_L = 2.5 * ptc.nucleus_radius  # cubic simulation box, much larger than nucleus
    frame.configuration.box = [box_L, box_L, box_L, 0, 0, 0]

    frame.particles.N          = N_total
    frame.particles.types      = BEAD_TYPES
    frame.particles.typeid     = type_ids
    frame.particles.position   = positions
    frame.particles.mass       = masses

    # Combine bond types: "backbone" (FENE) and "cen_spb" (harmonic tether)
    all_bonds     = np.vstack([backbone_bonds, cen_spb_bonds])
    bond_typeids  = np.array(
        [0] * len(backbone_bonds) + [1] * len(cen_spb_bonds),
        dtype=np.int32,
    )
    frame.bonds.N      = len(all_bonds)
    frame.bonds.types  = ["backbone", "cen_spb"]
    frame.bonds.typeid = bond_typeids
    frame.bonds.group  = all_bonds

    frame.angles.N      = len(angles)
    frame.angles.types  = ["backbone_angle"]
    frame.angles.typeid = np.zeros(len(angles), dtype=np.int32)
    frame.angles.group  = angles

    return frame, table, groups, N_chrom


# ──────────────────────────────────────────────────────────────────────────────
# Chromosome placement
# ──────────────────────────────────────────────────────────────────────────────

def _place_chromosomes(
    positions: np.ndarray,
    table: list[BeadMetadata],
    ptc: Protocol,
    rng: np.random.Generator,
):
    """
    Place all chromosomes as biased random walks inside the sphere.

    The centromere bead of each chromosome is placed near the SPB
    (Rabl configuration). Both arms are walked outward from there.
    """
    R = ptc.nucleus_radius
    spb = ptc.spb_position  # (-R×frac, 0, 0)

    # Group table by chromosome
    chrom_beads: list[list[BeadMetadata]] = [[] for _ in range(N_CHROMOSOMES)]
    for b in table:
        chrom_beads[b.chrom_idx].append(b)

    for chrom_idx, beads in enumerate(chrom_beads):
        n = len(beads)
        # Find centromere index within this chromosome's bead list
        cen_local = next(
            (i for i, b in enumerate(beads) if b.bead_type == "centromere"),
            n // 2,  # fallback: middle bead
        )

        # Centromere starts within 3σ of SPB (Rabl configuration)
        cen_pos = _random_point_near(spb, radius=3.0, R_sphere=R, rng=rng)
        chr_positions = np.zeros((n, 3))
        chr_positions[cen_local] = cen_pos

        # Walk the left arm (centromere → telomere 5')
        _walk_arm(chr_positions, from_idx=cen_local, direction=-1, R=R, rng=rng)

        # Walk the right arm (centromere → telomere 3')
        _walk_arm(chr_positions, from_idx=cen_local, direction=+1, R=R, rng=rng)

        # Project telomere beads onto the sphere surface
        for endpoint in [0, n - 1]:
            v = chr_positions[endpoint]
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                chr_positions[endpoint] = v / norm * (R - 0.5)

        # Write into the global positions array
        for local_i, b in enumerate(beads):
            positions[b.global_idx] = chr_positions[local_i]


def _walk_arm(
    positions: np.ndarray,
    from_idx: int,
    direction: int,  # +1 for right arm, -1 for left arm
    R: float,
    rng: np.random.Generator,
    step: float = 1.0,
):
    """
    Random walk from `from_idx` along one arm (±1 direction in local index).
    Stays inside sphere of radius R.  Uses a soft reflection at the wall.
    """
    n = len(positions)
    indices = range(from_idx + direction, (n if direction > 0 else -1), direction)

    current = positions[from_idx].copy()
    for idx in indices:
        # Attempt a random step
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        candidate = current + step * d

        # Reflect off sphere wall: if outside, reverse the radial component
        if np.linalg.norm(candidate) >= R - 0.5:
            radial = candidate / np.linalg.norm(candidate)
            candidate = candidate - 2 * np.dot(candidate - current, radial) * radial
            # If still outside (edge case), just move inward
            if np.linalg.norm(candidate) >= R - 0.5:
                candidate = current - step * d
            if np.linalg.norm(candidate) >= R - 0.5:
                candidate = current * 0.95  # fallback: nudge toward center

        positions[idx] = candidate
        current = candidate


def _random_point_near(
    center: np.ndarray,
    radius: float,
    R_sphere: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample a random point within `radius` of `center`, clipped inside the sphere.
    """
    for _ in range(100):
        offset = rng.standard_normal(3)
        offset /= np.linalg.norm(offset)
        offset *= rng.uniform(0, radius)
        point = center + offset
        if np.linalg.norm(point) < R_sphere - 1.0:
            return point
    # Fallback: return a point slightly inside the sphere surface near center
    v = center / (np.linalg.norm(center) + 1e-9)
    return v * (R_sphere * 0.8)


# ──────────────────────────────────────────────────────────────────────────────
# Bond and angle construction
# ──────────────────────────────────────────────────────────────────────────────

def _build_bonds(
    table: list[BeadMetadata],
    spb_idx: int,
    ptc: Protocol,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build two sets of bonds:
    1. backbone bonds  : sequential pairs along each chromosome (FENE)
    2. cen_spb bonds   : one harmonic bond per centromere → SPB

    Returns arrays of shape (N_bonds, 2) for each type.
    """
    # Group by chromosome (table is already ordered chrom 0→15, bead 0→n-1)
    backbone: list[tuple[int, int]] = []
    chrom_beads: list[list[BeadMetadata]] = [[] for _ in range(N_CHROMOSOMES)]
    for b in table:
        chrom_beads[b.chrom_idx].append(b)

    for beads in chrom_beads:
        for i in range(len(beads) - 1):
            backbone.append((beads[i].global_idx, beads[i + 1].global_idx))

    # Centromere → SPB bonds (16 bonds, one per chromosome)
    cen_spb: list[tuple[int, int]] = [
        (b.global_idx, spb_idx)
        for b in table
        if b.bead_type == "centromere"
    ]

    return np.array(backbone, dtype=np.int32), np.array(cen_spb, dtype=np.int32)


def _build_angles(table: list[BeadMetadata]) -> np.ndarray:
    """
    Build backbone angle triplets (i-1, i, i+1) for every internal bead
    within each chromosome. Angles span chromosome boundaries are excluded.

    Returns array of shape (N_angles, 3).
    """
    angles: list[tuple[int, int, int]] = []
    chrom_beads: list[list[BeadMetadata]] = [[] for _ in range(N_CHROMOSOMES)]
    for b in table:
        chrom_beads[b.chrom_idx].append(b)

    for beads in chrom_beads:
        for i in range(1, len(beads) - 1):
            angles.append((
                beads[i - 1].global_idx,
                beads[i].global_idx,
                beads[i + 1].global_idx,
            ))

    return np.array(angles, dtype=np.int32)
