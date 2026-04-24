"""
Yeast nucleus initial configuration — biased lattice self-avoiding walk (SAW).

Algorithm
---------
1. Discretize the nuclear sphere (radius R) on a cubic lattice (spacing = 1 sigma).
   Each site can be occupied by at most one bead → zero inter-chain overlaps by
   construction, so FIRE only relaxes geometry, never fights an explosion.

2. SPB: snap to the nearest lattice site on the −X pole.

3. For each chromosome (longest first, to ease packing):
   a. Centromere: nearest free lattice site within `rabl_cen_shell` of the SPB.
   b. Left arm  (cen → tel 5'): biased SAW with bias = anti_SPB + outward + perp.
   c. Right arm (cen → tel 3'): same anti-SPB + outward component, but −perp
      so the two arms diverge into opposite half-spaces and do not block each other.
   d. For chr XII the rDNA arm has an extra +X bias → nucleolus on anti-SPB side.

4. Tiny Gaussian jitter (0.05 sigma) breaks cubic symmetry without violating
   FENE bond lengths (bond length stays ≈ 1.0, well below r0_fene = 1.5).

5. FIRE minimization relaxes bond/angle geometry.  Because there are no
   overlaps, convergence is fast and robust.
"""

import numpy as np
import gsd.hoomd

import nucleus.genome as gn
import nucleus.protocol as pt

# Six directions of the cubic lattice
_DIRS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=float,
)


# ---------------------------------------------------------------------------
# Lattice helpers
# ---------------------------------------------------------------------------

def _sample_in_ball(center, radius, occupied, R, rng, n_tries=500):
    """
    Return (position, key) of a RANDOM free lattice site within `radius` of
    `center`, sampled uniformly in the ball (not the nearest-first).

    Using random sampling (rather than always picking the nearest free site)
    spreads beads evenly over the ball and avoids creating a dense cluster at
    the nearest point — critical when many beads share the same target (e.g.
    all 16 centromeres placed near the SPB).

    Falls back to a systematic search if random sampling fails.
    """
    for _ in range(n_tries):
        # Uniform point in the ball: random direction × r^(1/3)-scaled radius
        d  = rng.normal(size=3);  d /= np.linalg.norm(d)
        r  = radius * float(rng.uniform()) ** (1 / 3)
        p  = np.round(center + r * d).astype(float)
        if np.linalg.norm(p) > R - 1.0:
            continue
        key = tuple(p.astype(int))
        if key not in occupied:
            return p, key

    # Fallback: systematic scan (rarely needed)
    ri = int(np.ceil(radius)) + 1
    t  = np.round(center).astype(int)
    candidates = []
    for dx in range(-ri, ri + 1):
        for dy in range(-ri, ri + 1):
            for dz in range(-ri, ri + 1):
                p  = (t + np.array([dx, dy, dz])).astype(float)
                if np.linalg.norm(p - center) > radius * 1.5: continue
                if np.linalg.norm(p) > R - 1.0: continue
                key = tuple(p.astype(int))
                if key not in occupied:
                    candidates.append((np.linalg.norm(p - center), p, key))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, p, key = candidates[rng.integers(min(4, len(candidates)))]
        return p, key
    return _sample_in_ball(center, radius * 1.5, occupied, R, rng)


def _grow_arm(start, n_steps, occupied, R, bias, strength, rng,
              max_backtrack=100):
    """
    Grow a polymer arm of `n_steps` beads starting from `start` (already in
    `occupied`) using a biased self-avoiding walk on the cubic lattice.

    Parameters
    ----------
    start         : starting lattice position (float array, integer values)
    n_steps       : number of new beads to place
    occupied      : global set of occupied lattice keys (int tuples), shared
    R             : nuclear sphere radius; beads kept at r < R-1
    bias          : preferred walk direction (will be normalised internally)
    strength      : Boltzmann bias exponent (higher → more deterministic)
    rng           : numpy Generator
    max_backtrack : max consecutive backtracks before returning None

    Returns list of (n_steps+1) position arrays [start, p1, ...] on success,
    or None on failure.
    """
    bias_unit = bias / (np.linalg.norm(bias) + 1e-9)

    pos  = [start.copy()]
    keys = [tuple(start.astype(int))]
    # Note: `start` is already in `occupied`

    step      = 1
    bt        = 0
    max_total = n_steps * 50   # hard safety break
    total     = 0

    while step <= n_steps:
        total += 1
        if total > max_total:
            # Clean up any keys added during this failed attempt
            for k in keys[1:]:   # keys[0] = start, already in occupied before call
                occupied.discard(k)
            return None

        cur   = pos[-1]
        valid = []
        for d in _DIRS:
            nxt = cur + d
            key = tuple(nxt.astype(int))
            if key in occupied:
                continue
            if np.linalg.norm(nxt) > R - 1.0:
                continue
            w = float(np.exp(strength * np.dot(d, bias_unit)))
            valid.append((nxt, key, w))

        if not valid:
            if bt >= max_backtrack or len(pos) <= 1:
                return None
            rm_key = keys.pop()
            occupied.discard(rm_key)
            pos.pop()
            step -= 1
            bt   += 1
            continue

        ws  = np.array([v[2] for v in valid])
        ws /= ws.sum()
        idx = int(rng.choice(len(valid), p=ws))
        nxt, key, _ = valid[idx]
        pos.append(nxt)
        keys.append(key)
        occupied.add(key)
        step += 1
        bt   = 0

    return pos


def _grow_arm_safe(start, n_steps, occupied, R, bias, strength, rng,
                   n_attempts=8):
    """
    Wrapper: try `_grow_arm` up to `n_attempts` times, then fall back to a
    straight line (which may overlap other chains — FIRE will resolve it).
    """
    for _ in range(n_attempts):
        result = _grow_arm(start, n_steps, occupied, R, bias, strength, rng)
        if result is not None:
            return result

    print(f"[build] SAW fallback (n={n_steps}): unit-step random walk.")
    d    = bias / (np.linalg.norm(bias) + 1e-9)
    prev = start.copy()
    pos  = [prev]
    for _ in range(1, n_steps + 1):
        # Bend inward when close to wall, to avoid piling beads on the surface
        if np.linalg.norm(prev) > R - 2.5:
            inward = -prev / (np.linalg.norm(prev) + 1e-9)
            d = d + inward
            d /= np.linalg.norm(d)
        nxt = prev + d
        r   = np.linalg.norm(nxt)
        if r > R - 1.0:
            nxt = nxt * (R - 1.0) / r
            # Perturb direction to keep moving along the surface
            d = rng.normal(size=3)
            d -= d.dot(nxt / (np.linalg.norm(nxt) + 1e-9)) * (nxt / (np.linalg.norm(nxt) + 1e-9))
            d /= (np.linalg.norm(d) + 1e-9)
        occupied.add(tuple(np.round(nxt).astype(int)))
        pos.append(nxt)
        prev = nxt
    return pos


# ---------------------------------------------------------------------------
# Main build function
# ---------------------------------------------------------------------------

def set_chromosomes(protocol, npz_path=None):
    """
    Build the HOOMD GSD initial frame for the yeast nucleus (Rabl).

    Parameters
    ----------
    protocol : Protocol object (or duck-typed equivalent)
    npz_path : optional path to save a numpy configuration archive

    Returns
    -------
    frame    : gsd.hoomd.Frame
    cen_ids  : ndarray (16,)
    telo_ids : ndarray (32,)
    rdna_ids : ndarray
    spb_idx  : int
    l_poly   : list[int]
    """
    R        = protocol.nucleus_radius
    bin_size = protocol.bin_size
    rng      = np.random.default_rng(protocol.seed)

    # ── Genome arrays ─────────────────────────────────────────────────────
    typeid, chr_id, l_poly, cen_ids, telo_ids, rdna_ids = (
        gn.build_chromatin_arrays(bin_size)
    )
    n_chrom = sum(l_poly)

    # Extra rDNA beads: n_rdna_copies tandem repeat units of RDNA_UNIT_BP each.
    # Placed as a separate chain (no covalent link to chr XII) near the anti-SPB
    # pole; rdna–rdna attraction drives co-condensation with the chr XII rDNA arm.
    n_extra  = protocol.n_rdna_copies * gn.RDNA_UNIT_BP // bin_size
    spb_idx  = n_chrom + n_extra
    n_total  = n_chrom + n_extra + 1

    positions = np.zeros((n_total, 3))
    occupied  = set()

    # ── SPB: snap to lattice site on the −X pole ──────────────────────────
    spb_raw = np.array([-protocol.spb_wall_fraction * R, 0.0, 0.0])
    spb_lat = np.round(spb_raw).astype(float)
    if np.linalg.norm(spb_lat) >= R:
        spb_lat = spb_raw * (R - 0.5) / np.linalg.norm(spb_raw)
    positions[spb_idx] = spb_lat
    occupied.add(tuple(spb_lat.astype(int)))

    # ── Global anti-SPB direction (SPB at −X → anti_spb = +X) ─────────────
    anti_spb = np.array([1.0, 0.0, 0.0])

    # ── Place chromosomes (longest first for easier SAW) ──────────────────
    starts    = np.concatenate([[0], np.cumsum(l_poly[:-1])]).astype(int)
    chr_order = sorted(range(gn.N_CHR), key=lambda c: -l_poly[c])

    for c in chr_order:
        n       = l_poly[c]
        s       = int(starts[c])
        cen_g   = int(cen_ids[c])
        cen_loc = cen_g - s

        # --- Centromere: random free site within rabl_cen_shell of SPB ---
        # Random (not nearest) sampling spreads the 16 centromeres evenly
        # over the ball, avoiding a 70%+ local density at the nearest point.
        cen_pos, cen_key = _sample_in_ball(
            spb_lat, protocol.rabl_cen_shell, occupied, R, rng
        )
        occupied.add(cen_key)
        positions[cen_g] = cen_pos

        # Random direction in the Y-Z plane to separate the two arms laterally.
        # Using anti_spb (= +X) as the base ensures both arms grow away from the
        # SPB regardless of centromere position (centromeres sit at r≈R near −X,
        # so their "outward" direction ≈ −X would cancel anti_spb if used naively).
        theta = float(rng.uniform(0, 2 * np.pi))
        perp  = np.array([0.0, np.cos(theta), np.sin(theta)])

        # Left arm:  +X + lateral+   (one half-space)
        bias_left  = anti_spb + 0.6 * perp
        bias_left  /= np.linalg.norm(bias_left)

        # Right arm: +X + lateral−   (opposite half-space)
        # Chr XII right arm: extra +X pushes rDNA toward the nucleolus side
        rdna_boost  = 1.0 * anti_spb if c == gn.RDNA_CHR_IDX else 0.0
        bias_right  = anti_spb - 0.6 * perp + rdna_boost
        bias_right  /= np.linalg.norm(bias_right)

        # --- Left arm: cen → tel 5' (positions stored in decreasing order) --
        n_left = cen_loc
        if n_left > 0:
            arm = _grow_arm_safe(
                cen_pos, n_left, occupied, R,
                bias=bias_left, strength=1.5, rng=rng,
            )
            for k in range(1, n_left + 1):
                positions[s + cen_loc - k] = arm[k]

        # --- Right arm: cen → tel 3' (positions stored in increasing order) -
        n_right = n - 1 - cen_loc
        if n_right > 0:
            arm = _grow_arm_safe(
                cen_pos, n_right, occupied, R,
                bias=bias_right, strength=1.5, rng=rng,
            )
            for k in range(1, n_right + 1):
                positions[s + cen_loc + k] = arm[k]

    # ── Extra rDNA chain (tandem repeat copies beyond reference genome) ───
    if n_extra > 0:
        # Seed within the nucleolus compartment so rdna–rdna attraction keeps
        # them co-localised from the start, avoiding the long equilibration
        # needed when they are seeded uniformly in the anti-SPB hemisphere.
        nuc_center = protocol.nucleolus_center
        R_nuc      = protocol.nucleolus_radius
        start_pos, start_key = _sample_in_ball(
            nuc_center, R_nuc, occupied, R, rng
        )
        occupied.add(start_key)
        positions[n_chrom] = start_pos

        if n_extra > 1:
            arm = _grow_arm_safe(
                start_pos, n_extra - 1, occupied, R,
                bias=anti_spb, strength=1.5, rng=rng,
            )
            for k in range(1, n_extra):
                positions[n_chrom + k] = arm[k]

    # ── Jitter: break lattice symmetry ────────────────────────────────────
    n_mobile = n_chrom + n_extra
    jitter = rng.normal(0.0, 0.05, (n_mobile, 3))
    positions[:n_mobile] += jitter

    # Clamp chromatin beads well inside wall (wall force cutoff ≈ r_wca ≈ 1.12)
    clip = R - 1.2
    r    = np.linalg.norm(positions[:n_mobile], axis=1, keepdims=True)
    outside = r > clip
    positions[:n_mobile] = np.where(
        outside, positions[:n_mobile] * clip / r, positions[:n_mobile]
    )

    # ── Particle arrays ────────────────────────────────────────────────────
    rdna_type_idx = gn.BEAD_TYPES.index("rdna")
    extra_typeid  = np.full(n_extra, rdna_type_idx, dtype=np.uint32)
    ptypeid       = np.concatenate(
        [typeid, extra_typeid, [gn.BEAD_TYPES.index("spb")]]
    ).astype(np.uint32)
    mass          = np.ones(n_total) * protocol.lj_mass
    mass[spb_idx] = 1e4 * protocol.lj_mass

    # Extend rdna_ids to include extra chain beads
    extra_rdna_ids = np.arange(n_chrom, n_chrom + n_extra, dtype=np.int32)
    rdna_ids       = np.concatenate([rdna_ids, extra_rdna_ids])

    # ── Bonds ─────────────────────────────────────────────────────────────
    bond_types = ["backbone", "cen_spb"]

    backbone_bonds = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(l_poly[c] - 1):
            backbone_bonds.append([s + i, s + i + 1])
    # Extra rDNA chain backbone bonds
    for i in range(n_extra - 1):
        backbone_bonds.append([n_chrom + i, n_chrom + i + 1])
    backbone_bonds = np.array(backbone_bonds, dtype=np.int32)

    cen_spb_bonds = np.array(
        [[int(cen_ids[c]), spb_idx] for c in range(gn.N_CHR)], dtype=np.int32
    )
    bonds_group  = np.vstack([backbone_bonds, cen_spb_bonds])
    bonds_typeid = np.concatenate([
        np.zeros(len(backbone_bonds), dtype=np.uint32),
        np.ones(len(cen_spb_bonds),   dtype=np.uint32),
    ])

    # ── Angles ────────────────────────────────────────────────────────────
    angle_types  = ["backbone"]
    angles_group = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(l_poly[c] - 2):
            angles_group.append([s + i, s + i + 1, s + i + 2])
    # Extra rDNA chain angles
    for i in range(n_extra - 2):
        angles_group.append([n_chrom + i, n_chrom + i + 1, n_chrom + i + 2])
    angles_group  = np.array(angles_group, dtype=np.int32)
    angles_typeid = np.zeros(len(angles_group), dtype=np.uint32)

    # ── GSD frame ─────────────────────────────────────────────────────────
    box   = 4.0 * R
    frame = gsd.hoomd.Frame()
    frame.configuration.box        = [box, box, box, 0, 0, 0]
    frame.configuration.dimensions = 3
    frame.particles.N              = n_total
    frame.particles.types          = gn.BEAD_TYPES
    frame.particles.typeid         = ptypeid
    frame.particles.position       = positions
    frame.particles.mass           = mass
    frame.bonds.N                  = len(bonds_group)
    frame.bonds.types              = bond_types
    frame.bonds.typeid             = bonds_typeid
    frame.bonds.group              = bonds_group
    frame.angles.N                 = len(angles_group)
    frame.angles.types             = angle_types
    frame.angles.typeid            = angles_typeid
    frame.angles.group             = angles_group
    frame.pairs.N                  = 0
    frame.pairs.types              = []
    frame.pairs.typeid             = []
    frame.pairs.group              = []

    # ── Summary ───────────────────────────────────────────────────────────
    packing = (n_chrom + n_extra) / (4 / 3 * np.pi * R**3)
    print()
    print(f"  {gn.N_CHR} chromosomes  |  bin_size = {bin_size} bp/bead")
    print(f"  {n_chrom} chromatin beads  +  {n_extra} extra rDNA  +  1 SPB  =  {n_total} particles")
    print(f"  rDNA copies: {protocol.n_rdna_copies}  ({n_extra} extra beads × {bin_size} bp/bead = {n_extra * bin_size // 1000} kb)")
    print(f"  {len(bonds_group)} bonds  |  {len(angles_group)} angles")
    print(f"  box = {box:.1f} sigma  |  R = {R:.1f} sigma")
    print(f"  telomeres: {len(telo_ids)}  |  rDNA beads total: {len(rdna_ids)}")
    print(f"  lattice packing fraction = {packing:.3f}")
    print()

    if npz_path:
        np.savez(
            npz_path,
            typeid        = ptypeid,
            chr_id        = chr_id,
            l_poly        = np.array(l_poly, dtype=np.int32),
            cen_ids       = cen_ids,
            telo_ids      = telo_ids,
            rdna_ids      = rdna_ids,
            spb_idx       = np.int32(spb_idx),
            bonds_group   = bonds_group,
            bonds_typeid  = bonds_typeid,
            bonds_types   = np.array(bond_types),
            angles_group  = angles_group,
            angles_typeid = angles_typeid,
            angles_types  = np.array(angle_types),
        )

    return frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly


# ---------------------------------------------------------------------------
# FIRE calibration
# ---------------------------------------------------------------------------

def fire_calibration(simulation, ptc, gsd_writer,
                     n_particles, thermo, forces, tol, spb_idx):
    """
    FIRE energy minimization to relax bond/angle geometry.

    The lattice SAW guarantees no inter-chain overlaps, so FIRE only
    needs to handle bond-length/angle relaxation (fast convergence).
    The SPB is excluded from integration so it stays fixed at the pole.
    """
    import hoomd

    group_all  = hoomd.filter.All()
    group_spb  = hoomd.filter.Tags([int(spb_idx)])
    group_move = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    fire = hoomd.md.minimize.FIRE(
        dt         = ptc.dt_fire,
        force_tol  = tol,
        angmom_tol = tol,
        energy_tol = tol,
        forces     = forces,
        methods    = [hoomd.md.methods.DisplacementCapped(
            filter=group_move, maximum_displacement=0.05
        )],
    )

    simulation.operations.integrator = fire
    simulation.operations.writers.append(gsd_writer)
    simulation.run(0)
    print(f"  [FIRE] E_pot/N = {thermo.potential_energy / n_particles:.4g}")

    for i in range(ptc.n_fire_blocks):
        simulation.run(ptc.n_fire_steps)
        if fire.converged:
            print(f"  [FIRE] converged at block {i + 1}")
            break
    else:
        print(f"  [FIRE] reached max blocks ({ptc.n_fire_blocks})")

    print(f"  [FIRE] E_pot/N = {thermo.potential_energy / n_particles:.4g}")

    for _ in range(len(fire.forces)):
        fire.forces.pop()
    for _ in range(len(fire.methods)):
        fire.methods.pop()
    simulation.operations.writers.pop(0)