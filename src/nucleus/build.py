"""
Yeast nucleus initial configuration — biased lattice SAW + explicit nucleolus.

Strategy
--------
1. Discretize the nuclear sphere (radius R) on a cubic lattice (spacing = 1).
2. Define an EXPLICIT nucleolar region as an ellipsoid centred at +X (anti-SPB
   pole). Sites inside the ellipsoid AND inside the nucleus form `S_nuc`;
   the remainder forms `S_out`.
3. Pre-flight check that S_nuc has enough sites for the rDNA chain and S_out
   has enough sites for the rest of the chromatin (margin = pack_margin). On
   failure → RuntimeError with an actionable message (no silent fallback).
4. Place chr XII rDNA beads inside `S_nuc` via a deterministic snake-like SAW
   (priority +Z, -Z, +Y, -Y, +X, -X with backtracking). Entry point = lattice
   site of S_nuc with minimum x (closest to SPB side).
5. Place SPB at -X pole.
6. For each chromosome (longest first):
   - Centromere: random free site within `rabl_cen_shell` of the SPB.
   - Other chromosomes use a biased SAW that FORBIDS S_nuc (cannot enter
     the nucleolus).
   - Chr XII: bridge from cen to first rDNA bead with a target-aware SAW
     (forbid S_nuc, ends adjacent to the snake start). The rDNA segment is
     already placed; the rightmost telomere is appended after the snake end.
7. FIRE relaxes bond/angle geometry.

Result: a clean Rabl configuration with a pre-formed nucleolar compartment,
no mass of artificial rDNA copies, homogeneous sigma, homogeneous resolution,
and a clean genomic↔bead correspondence for downstream Hi-C.
"""

import numpy as np
import gsd.hoomd

import nucleus.genome as gn
import nucleus.protocol as pt

# Six axis-aligned directions of the cubic lattice
_DIRS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=float,
)

# Snake-fill direction priority: long Z runs flipped between Y rows, then X.
# Order encoded as integer index tuples.
_SNAKE_DIRS = [
    (0, 0,  1),
    (0, 0, -1),
    (0,  1, 0),
    (0, -1, 0),
    ( 1, 0, 0),
    (-1, 0, 0),
]


# ---------------------------------------------------------------------------
# Nucleolar region helpers
# ---------------------------------------------------------------------------

def _q_value(p, center, axes):
    """
    Normalised ellipsoid quadratic. q < 1 ⇒ p is inside the ellipsoid.

    p      : 3-vector
    center : (x0, y0, z0)
    axes   : (a, b, c) — half-axes along X, Y, Z
    """
    return (
        ((p[0] - center[0]) / axes[0]) ** 2
        + ((p[1] - center[1]) / axes[1]) ** 2
        + ((p[2] - center[2]) / axes[2]) ** 2
    )


def _enumerate_lattice_sites(R, center, axes):
    """
    Build (S_nuc, S_out): sets of integer-tuple lattice keys strictly inside
    the nuclear sphere (|p| < R - 1), partitioned by ellipsoid membership.

    Sites with q(p) < 1 → S_nuc. Sites with q(p) ≥ 1 → S_out.
    The ellipsoid is implicitly clipped by the spherical envelope.
    """
    R_clip = R - 1.0
    Ri     = int(np.ceil(R_clip))
    Rsq    = R_clip * R_clip
    s_nuc  = set()
    s_out  = set()
    for x in range(-Ri, Ri + 1):
        for y in range(-Ri, Ri + 1):
            for z in range(-Ri, Ri + 1):
                if x * x + y * y + z * z > Rsq:
                    continue
                q = (
                    ((x - center[0]) / axes[0]) ** 2
                    + ((y - center[1]) / axes[1]) ** 2
                    + ((z - center[2]) / axes[2]) ** 2
                )
                key = (x, y, z)
                if q < 1.0:
                    s_nuc.add(key)
                else:
                    s_out.add(key)
    return s_nuc, s_out


def _select_snake_start(s_nuc):
    """
    Choose the lattice entry point for the rDNA snake fill: the site of S_nuc
    with minimum x (closest to the SPB side), ties broken by |y| + |z| then y, z.
    The chr XII bridge will end adjacent to this site.
    """
    if not s_nuc:
        raise RuntimeError("[build] nucleolar lattice set S_nuc is empty")
    return min(s_nuc, key=lambda k: (k[0], abs(k[1]) + abs(k[2]), k[1], k[2]))


def _fill_nucleolus_snake(start_key, n_beads, s_nuc, occupied):
    """
    Deterministic snake-like SAW filling `n_beads` sites within `s_nuc`,
    starting at `start_key`. Direction priority cycles +Z, -Z, +Y, -Y, +X, -X
    so the path forms long Z-runs flipped between Y rows, slowly advancing
    along +X. Backtracks on dead ends.

    Mutates `occupied` in place. Raises if S_nuc cannot accommodate the chain.

    Returns the ordered list of lattice keys placed (length n_beads).
    """
    if start_key not in s_nuc:
        raise RuntimeError(
            f"[build] nucleolus snake start {start_key} not in S_nuc"
        )
    if start_key in occupied:
        raise RuntimeError(
            f"[build] nucleolus snake start {start_key} already occupied"
        )

    chain     = [start_key]
    dir_state = [0]   # next direction index to try at each chain index
    occupied.add(start_key)

    safety = max(10_000, n_beads * 200)
    iters  = 0

    while len(chain) < n_beads:
        iters += 1
        if iters > safety:
            raise RuntimeError(
                f"[build] nucleolus snake fill exceeded {safety} iterations "
                f"({len(chain)}/{n_beads} placed) — region too constricted"
            )
        cur     = chain[-1]
        idx     = dir_state[-1]
        placed  = False
        for try_idx in range(idx, 6):
            dx, dy, dz = _SNAKE_DIRS[try_idx]
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if nxt in s_nuc and nxt not in occupied:
                chain.append(nxt)
                occupied.add(nxt)
                dir_state[-1] = try_idx + 1
                dir_state.append(0)
                placed = True
                break
        if not placed:
            # Backtrack
            if len(chain) == 1:
                raise RuntimeError(
                    f"[build] nucleolus snake stuck at start "
                    f"(placed 1/{n_beads})"
                )
            removed = chain.pop()
            occupied.discard(removed)
            dir_state.pop()
    return chain


# ---------------------------------------------------------------------------
# SAW helpers (chromosome arms + bridge)
# ---------------------------------------------------------------------------

def _sample_in_ball(center, radius, occupied, R, rng, n_tries=500,
                    min_free_neighbors=0, forbidden=None):
    """
    Random free lattice site within `radius` of `center`, sampled uniformly
    in the ball. `min_free_neighbors`: require ≥ N free 6-neighbours (so
    chromosome arms can grow out of the dense SPB cluster).

    `forbidden`: optional set of forbidden keys (e.g., S_nuc for cen placement).
    Falls back to a systematic search if random sampling fails.
    """
    forbidden = forbidden or set()

    def _free_neigh(key):
        kx, ky, kz = key
        return sum(
            1 for d in _DIRS
            if (
                (kx + int(d[0]), ky + int(d[1]), kz + int(d[2]))
                not in occupied
            )
        )

    for _ in range(n_tries):
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        r = radius * float(rng.uniform()) ** (1 / 3)
        p = np.round(center + r * d).astype(float)
        if np.linalg.norm(p) > R - 1.0:
            continue
        key = tuple(p.astype(int))
        if key in occupied or key in forbidden:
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
                p = (t + np.array([dx, dy, dz])).astype(float)
                if np.linalg.norm(p - center) > radius * 1.5: continue
                if np.linalg.norm(p) > R - 1.0: continue
                key = tuple(p.astype(int))
                if key in occupied or key in forbidden: continue
                candidates.append((np.linalg.norm(p - center), p, key))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, p, key = candidates[rng.integers(min(4, len(candidates)))]
        return p, key
    return _sample_in_ball(center, radius * 1.5, occupied, R, rng,
                           forbidden=forbidden)


def _grow_arm(start, n_steps, occupied, R, bias, strength, rng,
              max_backtrack=2000, forbidden=None, target=None):
    """
    Grow `n_steps` new beads from `start` via a biased lattice SAW.

    Parameters
    ----------
    start         : starting lattice position (float array, integer-valued)
    n_steps       : number of new beads to add
    occupied      : shared occupied-key set (mutated in place)
    R             : nuclear sphere radius; beads kept at r < R - 1
    bias          : preferred direction (will be normalised)
    strength      : Boltzmann bias exponent (higher → more deterministic)
    rng           : numpy Generator
    max_backtrack : max consecutive backtracks before failing
    forbidden     : optional set of lattice keys this walk cannot enter
                    (e.g. S_nuc for non-rDNA chromosomes)
    target        : optional 3-vector. When set, the bias unit vector is
                    recomputed at every step as (target - cur), normalised,
                    AND a Manhattan-feasibility cut enforces that the walk
                    lands exactly on `target` at step n_steps. The caller
                    must ensure `target` is NOT in `occupied` and is reachable
                    (Manhattan(start, target) ≤ n_steps with same parity).

    Returns the list of (n_steps + 1) positions [start, p1, ...] on success,
    or None on failure (occupied is left in a clean state on failure).
    """
    if bias is None:
        bias_unit = None
    else:
        nrm = float(np.linalg.norm(bias))
        bias_unit = bias / nrm if nrm > 1e-9 else None

    pos  = [start.copy()]
    keys = [tuple(start.astype(int))]
    # `start` must already be in `occupied` before calling this function.

    step       = 1
    bt         = 0
    max_total  = max(50, n_steps) * 50
    total      = 0

    # Pre-check feasibility when target is set (parity + reachability)
    if target is not None:
        target_int = (int(round(float(target[0]))),
                      int(round(float(target[1]))),
                      int(round(float(target[2]))))
        s0 = (int(round(float(start[0]))),
              int(round(float(start[1]))),
              int(round(float(start[2]))))
        man0 = (abs(target_int[0] - s0[0])
              + abs(target_int[1] - s0[1])
              + abs(target_int[2] - s0[2]))
        if man0 > n_steps or ((n_steps - man0) % 2) != 0:
            return None
    else:
        target_int = None

    while step <= n_steps:
        total += 1
        if total > max_total:
            for k in keys[1:]:
                occupied.discard(k)
            return None

        cur = pos[-1]

        if target is not None:
            v = target - cur
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                bias_unit = v / n

        # Steps remaining AFTER the move we're about to take
        remaining_after = n_steps - step
        is_last_step    = (step == n_steps)

        valid = []
        for d in _DIRS:
            nxt = cur + d
            key = tuple(nxt.astype(int))
            if key in occupied:
                continue
            if forbidden is not None and key in forbidden:
                continue
            if np.linalg.norm(nxt) > R - 1.0:
                continue
            if target_int is not None:
                man = (abs(target_int[0] - key[0])
                     + abs(target_int[1] - key[1])
                     + abs(target_int[2] - key[2]))
                if is_last_step:
                    # Must land exactly on target
                    if man != 0:
                        continue
                else:
                    # Don't land on target before the last step,
                    # and stay reachable in the remaining steps.
                    if man == 0:
                        continue
                    if man > remaining_after:
                        continue
                    if ((remaining_after - man) % 2) != 0:
                        continue   # parity mismatch — unreachable
            if bias_unit is not None:
                w = float(np.exp(strength * np.dot(d, bias_unit)))
            else:
                w = 1.0
            valid.append((nxt, key, w))

        if not valid:
            if bt >= max_backtrack or len(pos) <= 1:
                for k in keys[1:]:
                    occupied.discard(k)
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
                   n_attempts=64, label="arm", forbidden=None, target=None):
    """
    Wrapper: try `_grow_arm` up to `n_attempts` times. When `target` is set,
    success means the walk lands exactly on `target` (enforced inside
    `_grow_arm` via Manhattan-feasibility cut). Raises on failure — no silent
    fallback.
    """
    for _ in range(n_attempts):
        snap   = set(occupied)
        result = _grow_arm(start, n_steps, occupied, R, bias, strength, rng,
                           forbidden=forbidden, target=target)
        if result is not None:
            return result
        # Restore in case _grow_arm partially mutated occupied before failing
        occupied.clear()
        occupied.update(snap)
    raise RuntimeError(
        f"[build] biased SAW failed for '{label}' (n={n_steps}). "
        "Lattice too crowded or target unreachable — try larger "
        "nucleus_radius, smaller bin_size, relax nucleolus axes, "
        "or shrink rabl_cen_shell."
    )


# ---------------------------------------------------------------------------
# Main build function
# ---------------------------------------------------------------------------

def set_chromosomes(protocol, npz_path=None):
    """
    Build the HOOMD GSD initial frame for the yeast nucleus (Rabl + nucleolus).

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
    n_chrom       = sum(l_poly)
    n_rdna_extra  = int(getattr(protocol, "n_rdna_extra", 0))
    if n_rdna_extra < 0:
        raise RuntimeError(
            f"[build] n_rdna_extra must be ≥ 0, got {n_rdna_extra}"
        )
    spb_idx = n_chrom + n_rdna_extra
    n_total = spb_idx + 1

    positions = np.zeros((n_total, 3))
    occupied  = set()

    # ── SPB: snap to lattice site on the −X pole ──────────────────────────
    spb_raw = np.array([-protocol.spb_wall_fraction * R, 0.0, 0.0])
    spb_lat = np.round(spb_raw).astype(float)
    if np.linalg.norm(spb_lat) >= R:
        spb_lat = spb_raw * (R - 0.5) / np.linalg.norm(spb_raw)
    positions[spb_idx] = spb_lat
    occupied.add(tuple(spb_lat.astype(int)))

    # ── Nucleolar region: explicit ellipsoid at +X pole ───────────────────
    nuc_center = np.array(
        [protocol.nucleolus_center_fraction * R, 0.0, 0.0]
    )
    nuc_axes = (protocol.nucleolus_a, protocol.nucleolus_b, protocol.nucleolus_c)
    if min(nuc_axes) <= 0.0:
        raise RuntimeError(
            "[build] nucleolus_a/b/c must be > 0; got "
            f"{nuc_axes}"
        )
    s_nuc, s_out = _enumerate_lattice_sites(R, nuc_center, nuc_axes)

    # The SPB site must not collide with S_nuc (it shouldn't, but be strict).
    spb_key = tuple(spb_lat.astype(int))
    if spb_key in s_nuc:
        raise RuntimeError(
            "[build] SPB lattice site lies inside the nucleolar ellipsoid — "
            "increase nucleolus_center_fraction or shrink nucleolus_a."
        )
    s_out.discard(spb_key)  # SPB has consumed this site

    # ── rDNA local indices on chr XII ─────────────────────────────────────
    c12        = gn.RDNA_CHR_IDX
    s_c12      = int(np.concatenate([[0], np.cumsum(l_poly[:-1])]).astype(int)[c12])
    n_c12      = l_poly[c12]
    rdna_local_indices = [
        i for i in range(n_c12)
        if gn.bead_type_of(c12, i, n_c12, bin_size) == "rdna"
    ]
    n_rdna_chain = len(rdna_local_indices)
    if n_rdna_chain == 0:
        raise RuntimeError(
            "[build] no rDNA beads found on chr XII — check genome.py "
            "(RDNA_START_BP / RDNA_FULL_END_BP) versus bin_size."
        )

    # ── Pre-flight strict checks ──────────────────────────────────────────
    margin           = protocol.nucleolus_pack_margin
    n_chrom_non_rdna = n_chrom - n_rdna_chain
    n_inside         = n_rdna_chain + n_rdna_extra
    if len(s_nuc) < margin * n_inside:
        raise RuntimeError(
            f"[build] nucleolar region too small: |S_nuc| = {len(s_nuc)} "
            f"sites for {n_rdna_chain} rDNA chain + {n_rdna_extra} rDNA extra "
            f"= {n_inside} beads (need ≥ {int(np.ceil(margin * n_inside))} "
            f"with margin {margin}). Increase nucleus_radius, nucleolus_a/b/c, "
            "or reduce n_rdna_extra."
        )
    if len(s_out) < margin * n_chrom_non_rdna:
        raise RuntimeError(
            f"[build] non-nucleolar region too small: |S_out| = {len(s_out)} "
            f"sites for {n_chrom_non_rdna} non-rDNA beads (need ≥ "
            f"{int(np.ceil(margin * n_chrom_non_rdna))} with margin {margin}). "
            "Increase nucleus_radius or shrink nucleolus_a/b/c."
        )

    # ── Pre-place chr XII rDNA via deterministic snake fill ───────────────
    snake_start = _select_snake_start(s_nuc)
    snake_chain = _fill_nucleolus_snake(snake_start, n_rdna_chain,
                                         s_nuc, occupied)
    rdna_first_local = rdna_local_indices[0]
    rdna_last_local  = rdna_local_indices[-1]
    for k, key in enumerate(snake_chain):
        positions[s_c12 + rdna_first_local + k] = np.array(key, dtype=float)
    rdna_first_pos = positions[s_c12 + rdna_first_local].copy()
    rdna_last_pos  = positions[s_c12 + rdna_last_local].copy()

    # ── Pre-reserve a bridge endpoint adjacent to the snake start ─────────
    # The chr XII bridge SAW (cen → rDNA start) must land exactly on a
    # 6-neighbour of rdna_first_pos. We pick that neighbour up-front, on the
    # SPB side (lowest x), in S_out, and reserve it in `occupied` so other
    # chromosomes do not steal it. The bridge SAW temporarily releases it.
    bridge_endpoint_key = None
    cand = []
    for d in _DIRS:
        p   = rdna_first_pos + d
        key = tuple(p.astype(int))
        if key in occupied:
            continue
        if key in s_nuc:
            continue
        if np.linalg.norm(p) > R - 1.0:
            continue
        cand.append((float(p[0]), tuple(p.astype(int))))   # lower x = SPB side
    if not cand:
        raise RuntimeError(
            "[build] no free 6-neighbour of rDNA start in S_out — "
            "cannot place chr XII bridge endpoint. Check ellipsoid clipping."
        )
    cand.sort(key=lambda c: c[0])
    bridge_endpoint_key = cand[0][1]
    bridge_endpoint     = np.array(bridge_endpoint_key, dtype=float)
    occupied.add(bridge_endpoint_key)

    # ── Extra rDNA beads: random fill of remaining S_nuc sites ────────────
    # Non-genomic rDNA copies representing the ~150 tandem repeats not
    # encoded in the linear chr XII chain. Same bead type as chain rDNA
    # (BEAD_TYPES.index("rdna")) → identical interactions and field. Stored
    # at indices [n_chrom, n_chrom + n_rdna_extra), excluded from Hi-C by
    # index range (chr_id mapping covers only [0, n_chrom)).
    rdna_extra_keys = []
    if n_rdna_extra > 0:
        free_in_s_nuc = list(s_nuc - occupied)
        if len(free_in_s_nuc) < n_rdna_extra:
            raise RuntimeError(
                f"[build] extra rDNA fill: only {len(free_in_s_nuc)} free "
                f"sites left in S_nuc for {n_rdna_extra} extra rDNA beads "
                "(rDNA snake + bridge endpoint already consumed some). "
                "Reduce n_rdna_extra or enlarge nucleolus_a/b/c."
            )
        free_in_s_nuc.sort()
        idx_perm = rng.permutation(len(free_in_s_nuc))
        for i in idx_perm[:n_rdna_extra]:
            key = free_in_s_nuc[i]
            rdna_extra_keys.append(key)
            occupied.add(key)
        for k, key in enumerate(rdna_extra_keys):
            positions[n_chrom + k] = np.array(key, dtype=float)

    # ── Place chromosomes (longest first for easier SAW) ──────────────────
    starts    = np.concatenate([[0], np.cumsum(l_poly[:-1])]).astype(int)
    chr_order = sorted(range(gn.N_CHR), key=lambda c: -l_poly[c])

    anti_spb = np.array([1.0, 0.0, 0.0])

    for c in chr_order:
        n        = l_poly[c]
        s        = int(starts[c])
        cen_g    = int(cen_ids[c])
        cen_loc  = cen_g - s
        n_left   = cen_loc
        n_right  = n - 1 - cen_loc
        is_xii   = (c == c12)

        # Non-XII chromosomes are forbidden from entering S_nuc.
        # Chr XII left arm and bridge are also forbidden (only the rDNA
        # beads, already pre-placed, live in S_nuc).
        forbid_arms = s_nuc

        # 32 retries on (cen position, perp orientation) for robustness.
        for attempt in range(32):
            snap_occupied = set(occupied)
            try:
                # --- Centromere: free site within rabl_cen_shell of SPB ----
                # Forbid S_nuc to keep cen on the SPB side.
                cen_pos, cen_key = _sample_in_ball(
                    spb_lat, protocol.rabl_cen_shell, occupied, R, rng,
                    min_free_neighbors=2, forbidden=s_nuc,
                )
                occupied.add(cen_key)
                positions[cen_g] = cen_pos

                # Lateral perp axis (Y-Z plane) to separate the two arms.
                theta = float(rng.uniform(0, 2 * np.pi))
                perp  = np.array([0.0, np.cos(theta), np.sin(theta)])
                bias_left  = anti_spb + 0.6 * perp
                bias_left /= np.linalg.norm(bias_left)
                bias_right = anti_spb - 0.6 * perp
                bias_right /= np.linalg.norm(bias_right)

                # --- Left arm ---
                if n_left > 0:
                    arm = _grow_arm_safe(
                        cen_pos, n_left, occupied, R,
                        bias=bias_left, strength=1.0, rng=rng,
                        label=f"chr{c}_left", forbidden=forbid_arms,
                    )
                    for k in range(1, n_left + 1):
                        positions[s + cen_loc - k] = arm[k]

                # --- Right arm ---
                if is_xii:
                    # Bridge: cen → bridge_endpoint (6-neighbour of rDNA start).
                    # The endpoint is pre-reserved in `occupied`; we release
                    # it for the duration of this SAW so it can land there.
                    # Beads occupy indices s+cen_loc+1 .. s+rdna_first_local-1.
                    n_bridge = rdna_first_local - cen_loc - 1
                    if n_bridge < 1:
                        raise RuntimeError(
                            f"[build] chr XII layout error: cannot bridge cen "
                            f"(local {cen_loc}) to rDNA start (local "
                            f"{rdna_first_local}) — n_bridge={n_bridge}. "
                            "Increase bin_size or genome layout mismatch."
                        )
                    occupied.discard(bridge_endpoint_key)
                    try:
                        arm = _grow_arm_safe(
                            cen_pos, n_bridge, occupied, R,
                            bias=bridge_endpoint - cen_pos, strength=2.0,
                            rng=rng, label=f"chr{c}_bridge",
                            forbidden=s_nuc, target=bridge_endpoint,
                        )
                    except RuntimeError:
                        # Re-reserve before propagating
                        occupied.add(bridge_endpoint_key)
                        raise
                    # arm[-1] == bridge_endpoint (added to occupied by SAW)
                    # Place bridge beads on the chain
                    for k in range(1, n_bridge + 1):
                        positions[s + cen_loc + k] = arm[k]
                    # The next bead on the chain (rdna_first_local) is the
                    # snake start; FENE bond bridge_endpoint↔snake_start has
                    # length exactly 1 by construction.

                    # --- Right tail (telomere(s) after rDNA) ---
                    n_tail = n - 1 - rdna_last_local
                    if n_tail > 0:
                        bias_tail = anti_spb
                        arm = _grow_arm_safe(
                            rdna_last_pos, n_tail, occupied, R,
                            bias=bias_tail, strength=1.0, rng=rng,
                            label=f"chr{c}_tail",
                            forbidden=None,  # tail can sit anywhere free
                        )
                        for k in range(1, n_tail + 1):
                            positions[s + rdna_last_local + k] = arm[k]
                else:
                    if n_right > 0:
                        arm = _grow_arm_safe(
                            cen_pos, n_right, occupied, R,
                            bias=bias_right, strength=1.0, rng=rng,
                            label=f"chr{c}_right", forbidden=forbid_arms,
                        )
                        for k in range(1, n_right + 1):
                            positions[s + cen_loc + k] = arm[k]
                break  # success
            except RuntimeError:
                # Roll back any beads added during this failed attempt.
                # (Pre-placed rDNA snake stays in snap_occupied — safe.)
                occupied.clear()
                occupied.update(snap_occupied)
                if attempt == 31:
                    raise

    # ── Jitter: break lattice symmetry (chromatin + extra rDNA) ───────────
    n_mobile = n_chrom + n_rdna_extra
    jitter   = rng.normal(0.0, 0.05, (n_mobile, 3))
    positions[:n_mobile] += jitter

    # Clamp mobile beads well inside the spherical wall
    clip = R - 1.2
    r    = np.linalg.norm(positions[:n_mobile], axis=1, keepdims=True)
    outside = r > clip
    positions[:n_mobile] = np.where(
        outside, positions[:n_mobile] * clip / r, positions[:n_mobile]
    )

    # ── Particle arrays ────────────────────────────────────────────────────
    rdna_typeid   = gn.BEAD_TYPES.index("rdna")
    spb_typeid    = gn.BEAD_TYPES.index("spb")
    ptypeid       = np.concatenate([
        typeid,
        np.full(n_rdna_extra, rdna_typeid, dtype=np.int32),
        [spb_typeid],
    ]).astype(np.uint32)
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

    # ── Diagnostics ───────────────────────────────────────────────────────
    V_nuc_target  = (4 / 3) * np.pi * nuc_axes[0] * nuc_axes[1] * nuc_axes[2]
    V_nuclear     = (4 / 3) * np.pi * R ** 3
    packing       = (n_chrom + n_rdna_extra) / V_nuclear
    nuc_packing   = (n_rdna_chain + n_rdna_extra) / max(1, len(s_nuc))
    rdna_pos_arr  = positions[rdna_ids]
    rdna_centroid = rdna_pos_arr.mean(axis=0)
    rdna_rg       = float(np.sqrt(((rdna_pos_arr - rdna_centroid) ** 2).sum(axis=1).mean()))
    print()
    print(f"  {gn.N_CHR} chromosomes  |  bin_size = {bin_size} bp/bead")
    print(f"  {n_chrom} chromatin + {n_rdna_extra} extra rDNA + 1 SPB = "
          f"{n_total} particles")
    print(f"  rDNA: {n_rdna_chain} chain (chr XII, in Hi-C) + "
          f"{n_rdna_extra} extra (filler, NOT in Hi-C)")
    print(f"  nucleolus: center=({nuc_center[0]:.2f},0,0) "
          f"axes=({nuc_axes[0]},{nuc_axes[1]},{nuc_axes[2]}) "
          f"V_ellipsoid≈{V_nuc_target:.1f} sigma^3 "
          f"(target {V_nuc_target / V_nuclear * 100:.1f}% of nucleus)")
    print(f"  |S_nuc| = {len(s_nuc)} "
          f"({len(s_nuc) / V_nuclear * 100:.1f}% of nucleus, after clipping)")
    print(f"  |S_out| = {len(s_out)} "
          f"  packing(all rDNA / S_nuc) = {nuc_packing:.3f}")
    print(f"  rDNA chain r_g = {rdna_rg:.2f}  "
          f"centroid_x = {rdna_centroid[0]:.2f}")
    print(f"  {len(bonds_group)} bonds  |  {len(angles_group)} angles")
    print(f"  box = {box:.1f} sigma  |  R = {R:.1f} sigma")
    print(f"  telomeres: {len(telo_ids)}  |  global lattice packing = {packing:.3f}")
    print()

    if npz_path:
        np.savez(
            npz_path,
            typeid           = ptypeid,
            chr_id           = chr_id,
            l_poly           = np.array(l_poly, dtype=np.int32),
            cen_ids          = cen_ids,
            telo_ids         = telo_ids,
            rdna_ids         = rdna_ids,
            spb_idx          = np.int32(spb_idx),
            n_chrom          = np.int32(n_chrom),
            n_rdna_extra     = np.int32(n_rdna_extra),
            bonds_group      = bonds_group,
            bonds_typeid     = bonds_typeid,
            bonds_types      = np.array(bond_types),
            angles_group     = angles_group,
            angles_typeid    = angles_typeid,
            angles_types     = np.array(angle_types),
            nucleolus_center = nuc_center,
            nucleolus_axes   = np.array(nuc_axes, dtype=float),
            n_S_nuc          = np.int32(len(s_nuc)),
            n_S_out          = np.int32(len(s_out)),
        )

    return frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly


# ---------------------------------------------------------------------------
# FIRE calibration
# ---------------------------------------------------------------------------

def fire_calibration(simulation, ptc, gsd_writer,
                     n_particles, thermo, forces, tol, spb_idx):
    """
    FIRE energy minimization to relax bond/angle geometry.

    The lattice SAW + snake fill guarantees no inter-chain overlaps, so FIRE
    only needs to handle bond-length/angle relaxation. The SPB is excluded
    from integration so it stays fixed at the pole.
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
