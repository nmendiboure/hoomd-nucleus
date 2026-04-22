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
    Place all chromosomes using a constrained "bridge" random walk.

    Anchor points are fixed first to avoid bond-length violations:
      - Centromere : near the SPB (Rabl configuration, within ~3σ)
      - Telomere 5': random point on the nuclear envelope (R-0.5)
      - Telomere 3': random point on the nuclear envelope (R-0.5)

    Each arm is then filled with a constrained random walk from centromere to
    telomere, with bond length exactly equal to `step` (=1σ). The walk is
    biased toward the telomere just enough to guarantee arrival, while staying
    inside the sphere.

    This guarantees that ALL backbone bonds satisfy r < r0_fene at t=0,
    so FIRE can run without "bond out of bounds" errors.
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

        chr_positions = np.zeros((n, 3))

        # Anchor points
        cen_pos = _random_point_near(spb, radius=3.0, R_sphere=R, rng=rng)
        chr_positions[cen_local] = cen_pos

        # Each telomere must be placeable within the arm's reach.
        # Max chord = 0.9 × n_arm × step (10% slack so the walk has freedom).
        n_left  = cen_local              # bonds in left arm  (cen → telo 5')
        n_right = (n - 1) - cen_local    # bonds in right arm (cen → telo 3')

        chr_positions[0]     = _random_point_on_sphere_near(
            R - 0.5, rng=rng, near=cen_pos, max_chord=0.9 * n_left,  avoid=spb,
        )
        chr_positions[n - 1] = _random_point_on_sphere_near(
            R - 0.5, rng=rng, near=cen_pos, max_chord=0.9 * n_right, avoid=spb,
        )

        # Left arm: centromere → telomere 5' (indices cen_local-1 down to 1)
        if cen_local >= 2:
            _bridge_walk(chr_positions, from_idx=cen_local, to_idx=0, R=R, rng=rng)

        # Right arm: centromere → telomere 3' (indices cen_local+1 up to n-2)
        if cen_local <= n - 3:
            _bridge_walk(chr_positions, from_idx=cen_local, to_idx=n - 1, R=R, rng=rng)

        # Write into the global positions array
        for local_i, b in enumerate(beads):
            positions[b.global_idx] = chr_positions[local_i]


def _bridge_walk(
    positions: np.ndarray,
    from_idx: int,
    to_idx: int,
    R: float,
    rng: np.random.Generator,
    step: float = 1.0,
):
    """
    Constrained random walk that bridges positions[from_idx] → positions[to_idx]
    with each bond of length `step`. The walk:

      • biases toward the target with strength proportional to (d/d_max)²,
        where d is current distance to target and d_max is the max distance
        still reachable in the remaining steps;
      • stays inside the sphere of radius R-0.5 (soft reflection toward center);
      • degenerates to a straight line if there are not enough beads to bridge.

    Both endpoints are assumed to be already set in the `positions` array.
    """
    n_steps = abs(to_idx - from_idx)        # number of bonds to traverse
    direction_sign = 1 if to_idx > from_idx else -1
    start  = positions[from_idx].copy()
    target = positions[to_idx].copy()

    direct_dist = np.linalg.norm(target - start)

    # If the chord is longer than the chain can span, fall back to a straight line.
    # (Bonds will be shorter than `step`; FENE only complains when r > r0.)
    if direct_dist >= n_steps * step:
        for i in range(1, n_steps):
            t = i / n_steps
            positions[from_idx + direction_sign * i] = start + t * (target - start)
        return

    current = start.copy()
    for i in range(1, n_steps):
        idx       = from_idx + direction_sign * i
        remaining = n_steps - i               # bonds left AFTER placing this bead

        to_target   = target - current
        d_to_target = np.linalg.norm(to_target)
        target_dir  = to_target / max(d_to_target, 1e-9)

        # Bias factor: how strongly to pull toward target.
        max_reach = remaining * step          # max distance still reachable after this step
        if max_reach <= 0:
            bias = 1.0
        else:
            bias = (d_to_target / max_reach) ** 2
        bias = min(bias, 0.95)

        random_dir = rng.standard_normal(3)
        random_dir /= np.linalg.norm(random_dir)
        step_dir = bias * target_dir + (1.0 - bias) * random_dir
        norm = np.linalg.norm(step_dir)
        step_dir = step_dir / norm if norm > 1e-9 else target_dir

        candidate = current + step * step_dir

        # Hard reachability check: after this step we must remain within
        # `remaining * step` of the target so the rest of the chain can bridge.
        # This guarantees the final bond (last placed bead → target) is ≤ step.
        if np.linalg.norm(target - candidate) > max_reach:
            step_dir  = target_dir
            candidate = current + step * step_dir

        # Sphere constraint: stay inside R-0.5
        if np.linalg.norm(candidate) > R - 0.5:
            inward_dir = -current / max(np.linalg.norm(current), 1e-9)
            step_dir   = 0.5 * target_dir + 0.5 * inward_dir
            norm       = np.linalg.norm(step_dir)
            step_dir   = step_dir / norm if norm > 1e-9 else inward_dir
            candidate  = current + step * step_dir
            # Re-check reachability after the inward push
            if np.linalg.norm(target - candidate) > max_reach:
                step_dir  = target_dir
                candidate = current + step * step_dir

        positions[idx] = candidate
        current = candidate


def _random_point_on_sphere_near(
    radius: float,
    rng: np.random.Generator,
    near: np.ndarray,
    max_chord: float,
    avoid: np.ndarray | None = None,
    avoid_cos: float = 0.5,
) -> np.ndarray:
    """
    Sample a random point on the sphere of given radius, within `max_chord`
    of the reference point `near`. Optional `avoid` rejects points too close
    to a given direction (e.g. the SPB pole).

    If no acceptable point is found, falls back to the closest valid point
    along the line from origin through `near` (clamped to the surface).
    """
    avoid_unit = None
    if avoid is not None and np.linalg.norm(avoid) > 1e-9:
        avoid_unit = avoid / np.linalg.norm(avoid)

    for _ in range(500):
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        if avoid_unit is not None and np.dot(d, avoid_unit) > avoid_cos:
            continue
        candidate = d * radius
        if np.linalg.norm(candidate - near) <= max_chord:
            return candidate

    # Fallback: project `near` onto the sphere (closest possible point)
    norm = np.linalg.norm(near)
    if norm > 1e-9:
        return near / norm * radius
    d = rng.standard_normal(3)
    d /= np.linalg.norm(d)
    return d * radius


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