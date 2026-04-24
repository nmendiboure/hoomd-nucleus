"""
Yeast nucleus initial configuration — biased lattice self-avoiding walk (SAW).

Algorithm
---------
1. Discretize the nuclear sphere (radius R) on a cubic lattice (spacing = 1 sigma).
   Each site can be occupied by at most one bead → zero inter-chain overlaps by
   construction, so FIRE only relaxes geometry, never fights an explosion.

2. SPB: snap to the nearest lattice site on the −X pole.

3. For each chromosome (longest first), wrapped in a 32-attempt retry loop
   that resamples cen + arm orientation if any segment SAW fails:
   a. Centromere: random free site within `rabl_cen_shell` of the SPB,
      requiring ≥ 2 free neighbours so arms can exit.
   b. Left arm  (cen → tel 5'): biased SAW (anti-SPB + lateral perp).
   c. Right arm (cen → tel 3'): biased SAW (anti-SPB − lateral perp), or
      the chr XII 3-segment placer for the rDNA-bearing chromosome.

4. Chr XII (right arm contains the rDNA tandem array):
   a. DNA approach (cen → first rDNA bead): SAW biased toward
      `nucleolus_center`.
   b. rDNA fill: PURE (unbiased) SAW confined to the nucleolus sphere.
      Started from a free in-sphere neighbour of the approach endpoint.
      Density inside the nucleolus is low (~2–5 %), so the SAW almost
      never blocks; if it does, a clear error is raised (no silent fallback).
   c. Exit (last rDNA bead → telomere): SAW biased radially outward.

5. Gaussian jitter (0.05 σ) breaks cubic symmetry without violating FENE bonds.

6. FIRE relaxes bond/angle geometry. No overlaps by construction → fast.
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

def _sample_in_ball(center, radius, occupied, R, rng, n_tries=500,
                    min_free_neighbors=0):
    """
    Return (position, key) of a RANDOM free lattice site within `radius` of
    `center`, sampled uniformly in the ball (not the nearest-first).

    `min_free_neighbors` (0–6): require the chosen site to have at least this
    many of its 6 cubic neighbours free. Used for centromere placement so
    chromosome arms can grow out of the dense SPB cluster.

    Falls back to a systematic search if random sampling fails.
    """
    def _free_neigh(key):
        kx, ky, kz = key
        return sum(
            1 for d in _DIRS
            if (kx + int(d[0]), ky + int(d[1]), kz + int(d[2])) not in occupied
        )

    for _ in range(n_tries):
        # Uniform point in the ball: random direction × r^(1/3)-scaled radius
        d  = rng.normal(size=3);  d /= np.linalg.norm(d)
        r  = radius * float(rng.uniform()) ** (1 / 3)
        p  = np.round(center + r * d).astype(float)
        if np.linalg.norm(p) > R - 1.0:
            continue
        key = tuple(p.astype(int))
        if key in occupied:
            continue
        if min_free_neighbors > 0 and _free_neigh(key) < min_free_neighbors:
            continue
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
              max_backtrack=2000):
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
                   n_attempts=64, label="arm"):
    """
    Wrapper: try `_grow_arm` up to `n_attempts` times. Raise on failure so
    callers cannot silently produce a bad configuration (no straight-line
    fallback, which used to create overlapping chains and FENE explosions).
    """
    for _ in range(n_attempts):
        result = _grow_arm(start, n_steps, occupied, R, bias, strength, rng)
        if result is not None:
            return result
    raise RuntimeError(
        f"[build] biased SAW failed for '{label}' (n={n_steps}). "
        "Lattice too crowded — try larger nucleus_radius, smaller bin_size, "
        "or fewer rDNA copies."
    )


# ---------------------------------------------------------------------------
# Nucleolus compartment helpers
# ---------------------------------------------------------------------------

def _nucleolus_sites(center, R_nuc, R_outer):
    """
    Enumerate integer lattice sites inside the nucleolus sphere
    (||p - center|| < R_nuc - 0.5) AND inside the nuclear sphere
    (||p|| < R_outer - 1.0).

    Returns a set of integer 3-tuples (lattice keys).
    """
    cx, cy, cz = np.round(center).astype(int)
    R_int = int(np.ceil(R_nuc)) + 1
    sites = set()
    R_nuc_eff = R_nuc - 0.5
    R_out_eff = R_outer - 1.0
    for dx in range(-R_int, R_int + 1):
        for dy in range(-R_int, R_int + 1):
            for dz in range(-R_int, R_int + 1):
                key = (cx + dx, cy + dy, cz + dz)
                p = np.array(key, dtype=float)
                if np.linalg.norm(p - center) > R_nuc_eff:
                    continue
                if np.linalg.norm(p) > R_out_eff:
                    continue
                sites.add(key)
    return sites


def _grow_in_sphere(start, n_steps, occupied, sphere_center, sphere_radius,
                    rng, max_backtrack=2000, label="rdna_fill"):
    """
    Pure (unbiased) self-avoiding walk constrained to a sphere.

    Used for the rDNA fill inside the nucleolus: density is low (~2–5 %), so
    no directional bias is needed, and a uniform random walk fills the
    compartment naturally.

    Raises RuntimeError on failure (no silent fallback).
    """
    pos  = [start.copy()]
    keys = [tuple(start.astype(int))]
    bt   = 0
    total     = 0
    max_total = (n_steps + 1) * 500
    R_eff     = sphere_radius - 0.5

    while len(pos) - 1 < n_steps:
        total += 1
        if total > max_total:
            raise RuntimeError(
                f"[build] '{label}' exceeded {max_total} steps. "
                "Nucleolus too small — increase nucleolus_volume_fraction."
            )

        cur   = pos[-1]
        valid = []
        for d in _DIRS:
            nxt = cur + d
            key = tuple(nxt.astype(int))
            if key in occupied:
                continue
            if np.linalg.norm(nxt - sphere_center) > R_eff:
                continue
            valid.append((nxt, key))

        if not valid:
            if bt >= max_backtrack or len(pos) <= 1:
                raise RuntimeError(
                    f"[build] '{label}' blocked after {bt} backtracks "
                    f"({len(pos) - 1}/{n_steps} beads placed). "
                    "Nucleolus saturated — reduce n_rdna_copies or increase "
                    "nucleolus_volume_fraction."
                )
            occupied.discard(keys.pop())
            pos.pop()
            bt += 1
            continue

        nxt, key = valid[int(rng.integers(len(valid)))]
        pos.append(nxt)
        keys.append(key)
        occupied.add(key)
        bt = 0
    return pos




# ---------------------------------------------------------------------------
# Chr XII right-arm placer (3-segment: approach + rDNA fill + exit)
# ---------------------------------------------------------------------------

def _place_chr_xii_right_arm(cen_pos, s, cen_loc, n,
                             rdna_first, rdna_last, n_fill,
                             nuc_center, R_nuc,
                             occupied, R, positions,
                             bias_right, anti_spb, rng):
    """
    Place the chr XII right arm in three segments:

      A. Approach (DNA, cen+1 → first rDNA bead): biased SAW toward
         `nuc_center`. Allowed to traverse nucleolus volume freely.
      B. rDNA fill: pure SAW confined to the nucleolus sphere
         (`_grow_in_sphere`). Seeded at a free site adjacent to the
         approach endpoint that is INSIDE the nucleolus sphere.
      C. Exit (last rDNA bead → telomere): biased SAW, radial outward.
    """
    # ── A. Approach ───────────────────────────────────────────────────────
    n_approach   = max(0, rdna_first - cen_loc - 1) if rdna_first >= 0 else (n - 1 - cen_loc)
    approach_end = cen_pos
    if n_approach > 0:
        bias_app = nuc_center - cen_pos
        nrm      = float(np.linalg.norm(bias_app))
        bias_app = bias_app / nrm if nrm > 1e-9 else bias_right
        arm = _grow_arm_safe(
            cen_pos, n_approach, occupied, R,
            bias=bias_app, strength=1.5, rng=rng,
            label="chrXII_approach",
        )
        for k in range(1, n_approach + 1):
            positions[s + cen_loc + k] = arm[k]
        approach_end = arm[-1]

    if n_fill <= 0:
        return

    # ── B. rDNA fill ───────────────────────────────────────────────────────
    # Find a free entry site INSIDE the nucleolus sphere within 1.5 σ of
    # `approach_end`. Try direct neighbours first, then a small local scan.
    R_nuc_eff = R_nuc - 0.5
    entry_pos = entry_key = None
    for d in _DIRS:
        cand = approach_end + d
        key  = tuple(cand.astype(int))
        if key in occupied:
            continue
        if np.linalg.norm(cand - nuc_center) > R_nuc_eff:
            continue
        entry_pos, entry_key = cand, key
        break
    if entry_key is None:
        # Local scan: any free in-sphere site within 1.5 σ of approach_end.
        best_d = 1.5 + 1e-9
        ae_int = np.round(approach_end).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    key  = (int(ae_int[0]+dx), int(ae_int[1]+dy), int(ae_int[2]+dz))
                    cand = np.array(key, dtype=float)
                    if key in occupied:
                        continue
                    if np.linalg.norm(cand - nuc_center) > R_nuc_eff:
                        continue
                    d_a = float(np.linalg.norm(cand - approach_end))
                    if d_a < best_d:
                        best_d, entry_pos, entry_key = d_a, cand, key
    if entry_key is None:
        raise RuntimeError(
            "[build] chr XII approach endpoint has no free in-nucleolus "
            "neighbour within 1.5 σ. Try a different seed or increase "
            "nucleolus_volume_fraction."
        )

    occupied.add(entry_key)
    positions[s + rdna_first] = entry_pos

    if n_fill > 1:
        fill = _grow_in_sphere(
            entry_pos, n_fill - 1, occupied, nuc_center, R_nuc, rng,
            label="chrXII_rdna_fill",
        )
        for k in range(1, n_fill):
            positions[s + rdna_first + k] = fill[k]
        fill_end = fill[-1]
    else:
        fill_end = entry_pos

    # ── C. Exit, biased radially outward ───────────────────────────────────
    n_exit = n - 1 - rdna_last
    if n_exit > 0:
        nrm = float(np.linalg.norm(fill_end))
        bias_out = (fill_end / nrm) if nrm > 1e-9 else anti_spb
        arm = _grow_arm_safe(
            fill_end, n_exit, occupied, R,
            bias=bias_out, strength=1.5, rng=rng,
            label="chrXII_exit",
        )
        for k in range(1, n_exit + 1):
            positions[s + rdna_last + k] = arm[k]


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
    # Extra rDNA tandem repeats are inserted directly into the chr XII chain
    # (one contiguous backbone), so no separate floating chain is needed.
    n_extra  = protocol.n_rdna_copies * gn.RDNA_UNIT_BP // bin_size
    typeid, chr_id, l_poly, cen_ids, telo_ids, rdna_ids = (
        gn.build_chromatin_arrays(bin_size, n_extra_rdna=n_extra)
    )
    n_chrom = sum(l_poly)
    spb_idx = n_chrom
    n_total = n_chrom + 1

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

    # ── Nucleolus geometry ────────────────────────────────────────────────
    # The nucleolus is NOT reserved against other chromosomes: their +X bias
    # rarely lands them in a small +0.25R-centred sphere, and forcing strict
    # exclusion creates blocked SAWs around the boundary. The chr XII rDNA
    # segment uses _grow_in_sphere so it stays inside the nucleolus by
    # construction; any non-rDNA bead that happens to drift inside is
    # cosmetic and is fixed by Langevin equilibration.
    nuc_center = protocol.nucleolus_center
    R_nuc      = protocol.nucleolus_radius

    # Find the rDNA bead range on chr XII to size the fill segment.
    typeid_arr = np.asarray(typeid)
    rdna_type  = gn.BEAD_TYPES.index("rdna")
    s_xii      = int(np.concatenate([[0], np.cumsum(l_poly[:-1])])[gn.RDNA_CHR_IDX])
    n_xii      = l_poly[gn.RDNA_CHR_IDX]
    chr_xii_types = typeid_arr[s_xii : s_xii + n_xii]
    rdna_locals   = np.where(chr_xii_types == rdna_type)[0]
    if len(rdna_locals) == 0:
        rdna_first_local = rdna_last_local = -1
        n_fill = 0
    else:
        rdna_first_local = int(rdna_locals[0])
        rdna_last_local  = int(rdna_locals[-1])
        n_fill           = rdna_last_local - rdna_first_local + 1

    nuc_capacity = len(_nucleolus_sites(nuc_center, R_nuc, R))
    if n_fill > nuc_capacity:
        raise RuntimeError(
            f"[build] Nucleolus has {nuc_capacity} lattice sites but rDNA "
            f"segment needs {n_fill}. Increase nucleolus_volume_fraction or "
            "decrease n_rdna_copies / bin_size."
        )

    # ── Place chromosomes (longest first for easier SAW) ──────────────────
    starts    = np.concatenate([[0], np.cumsum(l_poly[:-1])]).astype(int)
    chr_order = sorted(range(gn.N_CHR), key=lambda c: -l_poly[c])

    for c in chr_order:
        n       = l_poly[c]
        s       = int(starts[c])
        cen_g   = int(cen_ids[c])
        cen_loc = cen_g - s
        n_left  = cen_loc
        n_right = n - 1 - cen_loc

        # Try up to 32 (cen position, perp orientation) combinations before
        # giving up. Each failed attempt rolls back any beads written for
        # this chromosome and resamples cen + lateral axis.
        for attempt in range(32):
            snap_occupied = set(occupied)
            try:
                # --- Centromere: free site within rabl_cen_shell of SPB ----
                cen_pos, cen_key = _sample_in_ball(
                    spb_lat, protocol.rabl_cen_shell, occupied, R, rng,
                    min_free_neighbors=2,
                )
                occupied.add(cen_key)
                positions[cen_g] = cen_pos

                # Lateral perp axis (Y-Z plane) to separate the two arms.
                theta = float(rng.uniform(0, 2 * np.pi))
                perp  = np.array([0.0, np.cos(theta), np.sin(theta)])
                bias_left  = anti_spb + 0.6 * perp
                bias_left  /= np.linalg.norm(bias_left)
                bias_right = anti_spb - 0.6 * perp
                bias_right /= np.linalg.norm(bias_right)

                # --- Left arm ---
                if n_left > 0:
                    arm = _grow_arm_safe(
                        cen_pos, n_left, occupied, R,
                        bias=bias_left, strength=1.0, rng=rng,
                        label=f"chr{c}_left",
                    )
                    for k in range(1, n_left + 1):
                        positions[s + cen_loc - k] = arm[k]

                # --- Right arm ---
                if c == gn.RDNA_CHR_IDX:
                    _place_chr_xii_right_arm(
                        cen_pos, s, cen_loc, n,
                        rdna_first_local, rdna_last_local, n_fill,
                        nuc_center, R_nuc, occupied, R,
                        positions, bias_right, anti_spb, rng,
                    )
                elif n_right > 0:
                    arm = _grow_arm_safe(
                        cen_pos, n_right, occupied, R,
                        bias=bias_right, strength=1.0, rng=rng,
                        label=f"chr{c}_right",
                    )
                    for k in range(1, n_right + 1):
                        positions[s + cen_loc + k] = arm[k]
                break  # success
            except RuntimeError:
                # Roll back any beads added during this failed attempt.
                occupied.clear()
                occupied.update(snap_occupied)
                if attempt == 31:
                    raise

    # ── Jitter: break lattice symmetry ────────────────────────────────────
    n_mobile = n_chrom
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
    ptypeid       = np.concatenate(
        [typeid, [gn.BEAD_TYPES.index("spb")]]
    ).astype(np.uint32)
    mass          = np.ones(n_total) * protocol.lj_mass
    mass[spb_idx] = 1e4 * protocol.lj_mass

    # ── Bonds ─────────────────────────────────────────────────────────────
    bond_types = ["backbone", "cen_spb"]

    backbone_bonds = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(l_poly[c] - 1):
            backbone_bonds.append([s + i, s + i + 1])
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
    packing = n_chrom / (4 / 3 * np.pi * R**3)
    print()
    print(f"  {gn.N_CHR} chromosomes  |  bin_size = {bin_size} bp/bead")
    print(f"  {n_chrom} chromatin beads (incl. {n_extra} inserted rDNA) + 1 SPB = {n_total} particles")
    print(f"  rDNA copies: {protocol.n_rdna_copies}  ({n_extra} extra beads × {bin_size} bp/bead = {n_extra * bin_size // 1000} kb, fused into chr XII)")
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