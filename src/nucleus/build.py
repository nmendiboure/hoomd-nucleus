"""
V1 yeast nucleus initial configuration builder.

Design goals
------------
- One effective haploid genome at homogeneous resolution.
- Rabl-like centromere clustering at a fixed SPB.
- A clipped anti-SPB nucleolar ellipsoid with automatically calibrated lattice
  volume fraction.
- Genomic chr XII rDNA beads placed inside the nucleolar compartment.
- Non-genomic nucleolar scaffold beads separated from rDNA and excluded from
  downstream Hi-C by construction.
- No hidden fallback that silently produces Saturn rings or membrane belts.
"""

from __future__ import annotations

import numpy as np
import gsd.hoomd

import nucleus.genome as gn

_DIRS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=float,
)

# rDNA starts on the SPB-facing nucleolar surface, then preferentially walks
# toward +X so the short genomic rDNA chain penetrates the anti-SPB nucleolus
# instead of forming a small knot at the entry point.
_SNAKE_DIRS = [
    (1, 0, 0),
    (0, 0, 1),
    (0, 0, -1),
    (0, 1, 0),
    (0, -1, 0),
    (-1, 0, 0),
]


# ---------------------------------------------------------------------------
# Lattice / nucleolus helpers
# ---------------------------------------------------------------------------

def _q_value(p, center, axes):
    return (
        ((p[0] - center[0]) / axes[0]) ** 2
        + ((p[1] - center[1]) / axes[1]) ** 2
        + ((p[2] - center[2]) / axes[2]) ** 2
    )


def _enumerate_lattice_sites(R, center, axes):
    """Return lattice sites inside the nucleus split into nucleolus / outside."""
    R_clip = R - 1.0
    Ri = int(np.ceil(R_clip))
    Rsq = R_clip * R_clip
    s_nuc = set()
    s_out = set()
    for x in range(-Ri, Ri + 1):
        for y in range(-Ri, Ri + 1):
            for z in range(-Ri, Ri + 1):
                if x * x + y * y + z * z > Rsq:
                    continue
                key = (x, y, z)
                if _q_value(key, center, axes) < 1.0:
                    s_nuc.add(key)
                else:
                    s_out.add(key)
    return s_nuc, s_out


def _discrete_fraction(s_nuc, s_out):
    denom = len(s_nuc) + len(s_out)
    if denom == 0:
        raise RuntimeError("[build] empty nuclear lattice; increase nucleus_radius")
    return len(s_nuc) / denom


def _auto_nucleolus_lattice(protocol):
    """Binary-search ellipsoid scale to match a discrete target volume fraction."""
    R = float(protocol.nucleus_radius)
    center = np.array([protocol.nucleolus_center_fraction * R, 0.0, 0.0], dtype=float)
    ratio = np.asarray(protocol.nucleolus_axis_ratio, dtype=float)
    ratio = ratio / np.mean(ratio)
    target = float(protocol.nucleolus_target_fraction)

    lo = 0.5
    hi = max(1.0, 0.75 * R)

    # Expand upper bound until the clipped ellipsoid reaches the target.
    for _ in range(12):
        axes = tuple(hi * ratio)
        s_nuc, s_out = _enumerate_lattice_sites(R, center, axes)
        if _discrete_fraction(s_nuc, s_out) >= target:
            break
        hi *= 1.35
    else:
        raise RuntimeError(
            f"[build] cannot reach nucleolus_target_fraction={target:.3f} with "
            f"center_fraction={protocol.nucleolus_center_fraction}. Move the "
            "nucleolus inward or lower the target fraction."
        )

    best = None
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        axes = tuple(mid * ratio)
        s_nuc, s_out = _enumerate_lattice_sites(R, center, axes)
        frac = _discrete_fraction(s_nuc, s_out)
        best = (abs(frac - target), axes, s_nuc, s_out, frac)
        if frac < target:
            lo = mid
        else:
            hi = mid

    # Re-evaluate at the final upper/lower midpoint for numerical consistency.
    mid = 0.5 * (lo + hi)
    axes = tuple(mid * ratio)
    s_nuc, s_out = _enumerate_lattice_sites(R, center, axes)
    frac = _discrete_fraction(s_nuc, s_out)
    if best is None or abs(frac - target) <= best[0]:
        return center, axes, s_nuc, s_out, frac
    _, axes, s_nuc, s_out, frac = best
    return center, axes, s_nuc, s_out, frac


def _manual_nucleolus_lattice(protocol):
    R = float(protocol.nucleus_radius)
    center = np.array([protocol.nucleolus_center_fraction * R, 0.0, 0.0], dtype=float)
    axes = (float(protocol.nucleolus_a), float(protocol.nucleolus_b), float(protocol.nucleolus_c))
    s_nuc, s_out = _enumerate_lattice_sites(R, center, axes)
    return center, axes, s_nuc, s_out, _discrete_fraction(s_nuc, s_out)


def _select_snake_start(s_nuc):
    if not s_nuc:
        raise RuntimeError("[build] nucleolar lattice set S_nuc is empty")
    return min(s_nuc, key=lambda k: (k[0], abs(k[1]) + abs(k[2]), k[1], k[2]))


def _fill_nucleolus_snake(start_key, n_beads, s_nuc, occupied):
    """Deterministic, backtracking snake-like SAW inside S_nuc."""
    if start_key not in s_nuc:
        raise RuntimeError(f"[build] nucleolus snake start {start_key} not in S_nuc")
    if start_key in occupied:
        raise RuntimeError(f"[build] nucleolus snake start {start_key} already occupied")

    chain = [start_key]
    dir_state = [0]
    occupied.add(start_key)
    safety = max(10000, n_beads * 250)
    iters = 0

    while len(chain) < n_beads:
        iters += 1
        if iters > safety:
            raise RuntimeError(
                f"[build] nucleolar snake exceeded {safety} iterations "
                f"({len(chain)}/{n_beads} placed). Enlarge or round the nucleolus."
            )

        cur = chain[-1]
        start_idx = dir_state[-1]
        placed = False
        for try_idx in range(start_idx, len(_SNAKE_DIRS)):
            dx, dy, dz = _SNAKE_DIRS[try_idx]
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if nxt in s_nuc and nxt not in occupied:
                chain.append(nxt)
                occupied.add(nxt)
                dir_state[-1] = try_idx + 1
                dir_state.append(0)
                placed = True
                break
        if placed:
            continue

        if len(chain) == 1:
            raise RuntimeError("[build] nucleolar snake stuck at first bead")
        removed = chain.pop()
        occupied.discard(removed)
        dir_state.pop()

    return chain


def _resolve_scaffold_count(protocol, n_rdna_chain, n_s_nuc):
    raw = protocol.nucleolar_scaffold_count
    if isinstance(raw, str) and raw.lower() == "auto":
        target_particles = int(round(float(protocol.nucleolar_scaffold_occupancy) * n_s_nuc))
        return max(0, target_particles - int(n_rdna_chain))
    return int(raw)


def _choose_scaffold_sites(s_nuc, occupied, n_scaffold, rng):
    if n_scaffold <= 0:
        return []
    free = np.array(sorted(s_nuc - occupied), dtype=int)
    if len(free) < n_scaffold:
        raise RuntimeError(
            f"[build] only {len(free)} free nucleolar sites remain for "
            f"{n_scaffold} scaffold beads. Lower nucleolar_scaffold_occupancy."
        )
    # Uniform sampling over lattice sites. Because occupancy is kept moderate,
    # this is robust and avoids the ordered shell/belt artefacts caused by
    # fallback placement.
    idx = rng.choice(len(free), size=n_scaffold, replace=False)
    return [tuple(map(int, free[i])) for i in idx]


# ---------------------------------------------------------------------------
# SAW helpers
# ---------------------------------------------------------------------------

def _free_neighbor_count(key, occupied, forbidden=None):
    forbidden = forbidden or set()
    kx, ky, kz = key
    n = 0
    for d in _DIRS.astype(int):
        nk = (kx + int(d[0]), ky + int(d[1]), kz + int(d[2]))
        if nk not in occupied and nk not in forbidden:
            n += 1
    return n


def _sample_in_ball(center, radius, occupied, R, rng, n_tries=1000, min_free_neighbors=0, forbidden=None):
    forbidden = forbidden or set()

    for _ in range(n_tries):
        d = rng.normal(size=3)
        norm = np.linalg.norm(d)
        if norm <= 1e-12:
            continue
        d /= norm
        r = radius * float(rng.uniform()) ** (1 / 3)
        p = np.round(center + r * d).astype(float)
        if np.linalg.norm(p) > R - 1.0:
            continue
        key = tuple(p.astype(int))
        if key in occupied or key in forbidden:
            continue
        if min_free_neighbors > 0 and _free_neighbor_count(key, occupied, forbidden) < min_free_neighbors:
            continue
        return p, key

    ri = int(np.ceil(radius * 1.8)) + 1
    t = np.round(center).astype(int)
    candidates = []
    for dx in range(-ri, ri + 1):
        for dy in range(-ri, ri + 1):
            for dz in range(-ri, ri + 1):
                p = (t + np.array([dx, dy, dz])).astype(float)
                if np.linalg.norm(p - center) > radius * 1.8:
                    continue
                if np.linalg.norm(p) > R - 1.0:
                    continue
                key = tuple(p.astype(int))
                if key in occupied or key in forbidden:
                    continue
                if min_free_neighbors > 0 and _free_neighbor_count(key, occupied, forbidden) < min_free_neighbors:
                    continue
                candidates.append((np.linalg.norm(p - center), p, key))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, p, key = candidates[int(rng.integers(min(8, len(candidates))))]
        return p, key

    raise RuntimeError(
        "[build] cannot sample a free centromere site near the SPB. "
        "Increase rabl_cen_shell or reduce nucleolar/scaffold packing."
    )


def _grow_arm(start, n_steps, occupied, R, bias, strength, rng, max_backtrack=2500, forbidden=None, target=None):
    if n_steps == 0:
        return [start.copy()]

    forbidden = forbidden or set()
    if bias is None:
        bias_unit = None
    else:
        nrm = float(np.linalg.norm(bias))
        bias_unit = bias / nrm if nrm > 1e-9 else None

    pos = [start.copy()]
    keys = [tuple(start.astype(int))]
    step = 1
    bt = 0
    total = 0
    max_total = max(200, n_steps) * 80

    if target is not None:
        target_int = tuple(np.round(target).astype(int).tolist())
        s0 = tuple(np.round(start).astype(int).tolist())
        man0 = sum(abs(target_int[i] - s0[i]) for i in range(3))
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
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-9:
                bias_unit = v / nrm

        remaining_after = n_steps - step
        is_last = step == n_steps
        valid = []
        dirs = _DIRS.copy()
        rng.shuffle(dirs)

        for d in dirs:
            nxt = cur + d
            key = tuple(nxt.astype(int))
            if key in occupied or key in forbidden:
                continue
            if np.linalg.norm(nxt) > R - 1.0:
                continue

            if target_int is not None:
                man = sum(abs(target_int[i] - key[i]) for i in range(3))
                if is_last:
                    if man != 0:
                        continue
                else:
                    if man == 0 or man > remaining_after:
                        continue
                    if ((remaining_after - man) % 2) != 0:
                        continue

            if bias_unit is None:
                w = 1.0
            else:
                w = float(np.exp(float(strength) * np.dot(d, bias_unit)))
            # Prefer locally open sites; this strongly reduces future dead ends.
            openness = 1 + _free_neighbor_count(key, occupied, forbidden)
            valid.append((nxt, key, w * openness))

        if not valid:
            if bt >= max_backtrack or len(pos) <= 1:
                for k in keys[1:]:
                    occupied.discard(k)
                return None
            rm = keys.pop()
            occupied.discard(rm)
            pos.pop()
            step -= 1
            bt += 1
            continue

        weights = np.array([v[2] for v in valid], dtype=float)
        weights /= weights.sum()
        choice = int(rng.choice(len(valid), p=weights))
        nxt, key, _ = valid[choice]
        pos.append(nxt)
        keys.append(key)
        occupied.add(key)
        step += 1
        bt = 0

    return pos


def _grow_arm_safe(start, n_steps, occupied, R, bias, strength, rng, n_attempts=96, label="arm", forbidden=None, target=None):
    for _ in range(int(n_attempts)):
        snap = set(occupied)
        result = _grow_arm(start, n_steps, occupied, R, bias, strength, rng, forbidden=forbidden, target=target)
        if result is not None:
            return result
        occupied.clear()
        occupied.update(snap)
    raise RuntimeError(
        f"[build] biased SAW failed for '{label}' (n={n_steps}). "
        "The lattice is too crowded or the target is unreachable. Try a larger "
        "nucleus_radius, lower nucleolar_scaffold_occupancy, lower "
        "nucleolus_target_fraction, or larger rabl_cen_shell."
    )


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def set_chromosomes(protocol, npz_path=None):
    R = float(protocol.nucleus_radius)
    bin_size = int(protocol.bin_size)
    rng = np.random.default_rng(int(protocol.seed))

    typeid, chr_id, l_poly, cen_ids, telo_ids, rdna_ids = gn.build_chromatin_arrays(bin_size)
    starts = np.concatenate([[0], np.cumsum(l_poly[:-1])]).astype(int)
    n_chrom = int(sum(l_poly))

    c12 = gn.RDNA_CHR_IDX
    s_c12 = int(starts[c12])
    n_c12 = int(l_poly[c12])
    rdna_local_indices = [
        i for i in range(n_c12)
        if gn.bead_type_of(c12, i, n_c12, bin_size) == "rdna"
    ]
    if not rdna_local_indices:
        raise RuntimeError(
            "[build] no rDNA beads found on chr XII. Check RDNA_START_BP and bin_size."
        )
    rdna_first_local = int(rdna_local_indices[0])
    rdna_last_local = int(rdna_local_indices[-1])
    n_rdna_chain = len(rdna_local_indices)

    if bool(protocol.nucleolus_auto_axes):
        nuc_center, nuc_axes, s_nuc, s_out, nuc_frac = _auto_nucleolus_lattice(protocol)
        # Store calibrated axes on the protocol object so run.py uses the same field.
        protocol.nucleolus_a, protocol.nucleolus_b, protocol.nucleolus_c = map(float, nuc_axes)
        protocol.nucleolus_center = nuc_center.copy()
    else:
        nuc_center, nuc_axes, s_nuc, s_out, nuc_frac = _manual_nucleolus_lattice(protocol)

    n_scaffold = _resolve_scaffold_count(protocol, n_rdna_chain, len(s_nuc))
    if n_scaffold < 0:
        raise RuntimeError(f"[build] nucleolar scaffold count must be >= 0, got {n_scaffold}")
    protocol.nucleolar_scaffold_count = int(n_scaffold)

    spb_idx = n_chrom + n_scaffold
    n_total = spb_idx + 1
    positions = np.zeros((n_total, 3), dtype=float)
    occupied = set()

    spb_raw = np.array([-float(protocol.spb_wall_fraction) * R, 0.0, 0.0])
    spb_lat = np.round(spb_raw).astype(float)
    if np.linalg.norm(spb_lat) >= R:
        spb_lat = spb_raw * (R - 0.5) / np.linalg.norm(spb_raw)
    spb_key = tuple(spb_lat.astype(int))
    positions[spb_idx] = spb_lat
    occupied.add(spb_key)
    if spb_key in s_nuc:
        raise RuntimeError(
            "[build] SPB lies inside S_nuc. Move nucleolus further anti-SPB or shrink it."
        )
    s_out.discard(spb_key)

    n_chrom_non_rdna = n_chrom - n_rdna_chain
    n_inside = n_rdna_chain + n_scaffold
    margin = float(protocol.nucleolus_pack_margin)
    if len(s_nuc) < margin * n_inside:
        raise RuntimeError(
            f"[build] nucleolus too crowded: |S_nuc|={len(s_nuc)}, inside={n_inside}, "
            f"margin={margin}. Lower nucleolar_scaffold_occupancy/count or enlarge S_nuc."
        )
    if len(s_out) < margin * n_chrom_non_rdna:
        raise RuntimeError(
            f"[build] outside region too crowded: |S_out|={len(s_out)}, non-rDNA="
            f"{n_chrom_non_rdna}, margin={margin}. Lower nucleolus_target_fraction "
            "or increase nucleus_radius."
        )

    # --- rDNA chain: pre-place chr XII rDNA inside the nucleolus -----------
    snake_start = _select_snake_start(s_nuc)
    snake_chain = _fill_nucleolus_snake(snake_start, n_rdna_chain, s_nuc, occupied)
    for k, key in enumerate(snake_chain):
        positions[s_c12 + rdna_first_local + k] = np.array(key, dtype=float)
    rdna_first_pos = positions[s_c12 + rdna_first_local].copy()
    rdna_last_pos = positions[s_c12 + rdna_last_local].copy()

    # Reserve the bridge endpoint on the SPB side of rDNA start.
    candidates = []
    for d in _DIRS:
        p = rdna_first_pos + d
        key = tuple(p.astype(int))
        if key in occupied or key in s_nuc or np.linalg.norm(p) > R - 1.0:
            continue
        candidates.append((float(p[0]), key))
    if not candidates:
        raise RuntimeError(
            "[build] no free S_out neighbour next to the rDNA start. "
            "Move the nucleolus slightly inward or reduce target fraction."
        )
    candidates.sort(key=lambda x: x[0])
    bridge_endpoint_key = candidates[0][1]
    bridge_endpoint = np.array(bridge_endpoint_key, dtype=float)
    occupied.add(bridge_endpoint_key)

    # Scaffold beads are intentionally placed AFTER the genomic chromosomes.
    # They live in S_nuc whereas non-rDNA chromatin is forbidden from S_nuc, so
    # delaying them greatly improves SAW robustness without changing the final
    # nucleolar compartment.

    # --- chromosomes -------------------------------------------------------
    chr_order = sorted(range(gn.N_CHR), key=lambda c: -l_poly[c])
    anti_spb = np.array([float(protocol.rabl_anti_spb_bias), 0.0, 0.0])
    anti_spb /= max(np.linalg.norm(anti_spb), 1.0e-12)
    attempts = int(protocol.saw_attempts)

    for c in chr_order:
        n = int(l_poly[c])
        s = int(starts[c])
        cen_g = int(cen_ids[c])
        cen_loc = int(cen_g - s)
        n_left = cen_loc
        is_xii = c == c12

        for attempt in range(48):
            snap = set(occupied)
            try:
                cen_pos, cen_key = _sample_in_ball(
                    spb_lat,
                    float(protocol.rabl_cen_shell),
                    occupied,
                    R,
                    rng,
                    min_free_neighbors=2,
                    forbidden=s_nuc,
                )
                occupied.add(cen_key)
                positions[cen_g] = cen_pos

                theta = float(rng.uniform(0, 2 * np.pi))
                perp = np.array([0.0, np.cos(theta), np.sin(theta)])
                lat = float(protocol.rabl_lateral_bias)
                bias_left = anti_spb + lat * perp
                bias_left /= np.linalg.norm(bias_left)
                bias_right = anti_spb - lat * perp
                bias_right /= np.linalg.norm(bias_right)

                if n_left > 0:
                    arm = _grow_arm_safe(
                        cen_pos,
                        n_left,
                        occupied,
                        R,
                        bias=bias_left,
                        strength=float(protocol.saw_bias_strength),
                        rng=rng,
                        n_attempts=attempts,
                        label=f"chr{c + 1}_left",
                        forbidden=s_nuc,
                    )
                    for k in range(1, n_left + 1):
                        positions[s + cen_loc - k] = arm[k]

                if is_xii:
                    n_bridge = rdna_first_local - cen_loc - 1
                    if n_bridge < 1:
                        raise RuntimeError(
                            f"[build] chr XII cannot bridge cen local {cen_loc} "
                            f"to rDNA local {rdna_first_local}; n_bridge={n_bridge}."
                        )
                    occupied.discard(bridge_endpoint_key)
                    try:
                        arm = _grow_arm_safe(
                            cen_pos,
                            n_bridge,
                            occupied,
                            R,
                            bias=bridge_endpoint - cen_pos,
                            strength=float(protocol.saw_bridge_strength),
                            rng=rng,
                            n_attempts=attempts,
                            label="chr12_bridge",
                            forbidden=s_nuc,
                            target=bridge_endpoint,
                        )
                    except RuntimeError:
                        occupied.add(bridge_endpoint_key)
                        raise
                    for k in range(1, n_bridge + 1):
                        positions[s + cen_loc + k] = arm[k]

                    n_tail = n - 1 - rdna_last_local
                    if n_tail > 0:
                        arm = _grow_arm_safe(
                            rdna_last_pos,
                            n_tail,
                            occupied,
                            R,
                            bias=anti_spb,
                            strength=float(protocol.saw_bias_strength),
                            rng=rng,
                            n_attempts=attempts,
                            label="chr12_tail",
                            forbidden=None,
                        )
                        for k in range(1, n_tail + 1):
                            positions[s + rdna_last_local + k] = arm[k]
                else:
                    n_right = n - 1 - cen_loc
                    if n_right > 0:
                        arm = _grow_arm_safe(
                            cen_pos,
                            n_right,
                            occupied,
                            R,
                            bias=bias_right,
                            strength=float(protocol.saw_bias_strength),
                            rng=rng,
                            n_attempts=attempts,
                            label=f"chr{c + 1}_right",
                            forbidden=s_nuc,
                        )
                        for k in range(1, n_right + 1):
                            positions[s + cen_loc + k] = arm[k]
                break
            except RuntimeError:
                occupied.clear()
                occupied.update(snap)
                if attempt == 47:
                    raise

    # --- non-genomic nucleolar scaffold -----------------------------------
    scaffold_keys = _choose_scaffold_sites(s_nuc, occupied, n_scaffold, rng)
    for k, key in enumerate(scaffold_keys):
        positions[n_chrom + k] = np.array(key, dtype=float)
        occupied.add(key)

    # Break lattice symmetry without creating wall hits.
    n_mobile = n_chrom + n_scaffold
    jitter = float(protocol.init_jitter)
    if jitter > 0.0:
        positions[:n_mobile] += rng.normal(0.0, jitter, size=(n_mobile, 3))

    clip = R - 1.2
    radii = np.linalg.norm(positions[:n_mobile], axis=1, keepdims=True)
    outside = radii > clip
    positions[:n_mobile] = np.where(outside, positions[:n_mobile] * clip / radii, positions[:n_mobile])

    # --- particle arrays ---------------------------------------------------
    scaffold_typeid = gn.BEAD_TYPES.index("nuc_scaffold")
    spb_typeid = gn.BEAD_TYPES.index("spb")
    ptypeid = np.concatenate([
        typeid,
        np.full(n_scaffold, scaffold_typeid, dtype=np.int32),
        np.array([spb_typeid], dtype=np.int32),
    ]).astype(np.uint32)
    mass = np.ones(n_total) * float(protocol.lj_mass)
    mass[spb_idx] = 1.0e4 * float(protocol.lj_mass)

    # --- topology ----------------------------------------------------------
    # "cohesin" is pre-registered with zero instances so production runs can
    # append loop bonds via state snapshots without altering the bond type
    # registry mid-simulation.
    bond_types = ["backbone", "cen_spb", "cohesin"]
    backbone_bonds = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(int(l_poly[c]) - 1):
            backbone_bonds.append([s + i, s + i + 1])
    backbone_bonds = np.array(backbone_bonds, dtype=np.int32)
    cen_spb_bonds = np.array([[int(cen_ids[c]), spb_idx] for c in range(gn.N_CHR)], dtype=np.int32)
    bonds_group = np.vstack([backbone_bonds, cen_spb_bonds])
    bonds_typeid = np.concatenate([
        np.zeros(len(backbone_bonds), dtype=np.uint32),
        np.ones(len(cen_spb_bonds), dtype=np.uint32),
    ])

    angle_types = ["backbone"]
    angles_group = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(int(l_poly[c]) - 2):
            angles_group.append([s + i, s + i + 1, s + i + 2])
    angles_group = np.array(angles_group, dtype=np.int32)
    angles_typeid = np.zeros(len(angles_group), dtype=np.uint32)

    # --- GSD frame ---------------------------------------------------------
    box = 4.0 * R
    frame = gsd.hoomd.Frame()
    frame.configuration.box = [box, box, box, 0, 0, 0]
    frame.configuration.dimensions = 3
    frame.particles.N = n_total
    frame.particles.types = gn.BEAD_TYPES
    frame.particles.typeid = ptypeid
    frame.particles.position = positions
    frame.particles.mass = mass
    frame.bonds.N = len(bonds_group)
    frame.bonds.types = bond_types
    frame.bonds.typeid = bonds_typeid
    frame.bonds.group = bonds_group
    frame.angles.N = len(angles_group)
    frame.angles.types = angle_types
    frame.angles.typeid = angles_typeid
    frame.angles.group = angles_group
    frame.pairs.N = 0
    frame.pairs.types = []
    frame.pairs.typeid = []
    frame.pairs.group = []

    # --- diagnostics -------------------------------------------------------
    n_sites = len(s_nuc) + len(s_out)
    scaffold_ids = np.arange(n_chrom, n_chrom + n_scaffold, dtype=np.int32)
    rdna_pos_arr = positions[rdna_ids]
    rdna_centroid = rdna_pos_arr.mean(axis=0)
    rdna_rg = float(np.sqrt(((rdna_pos_arr - rdna_centroid) ** 2).sum(axis=1).mean()))
    global_packing = n_mobile / n_sites
    nuc_occupancy = n_inside / max(1, len(s_nuc))

    print()
    print(f"  V1 yeast nucleus | {gn.N_CHR} chromosomes | bin_size = {bin_size} bp/bead")
    print(f"  genomic chromatin: {n_chrom} beads | nucleolar scaffold: {n_scaffold} | SPB: 1")
    print(f"  total particles: {n_total}")
    print(f"  nucleus: R = {R:.2f} sigma | box = {box:.2f} sigma | lattice sites = {n_sites}")
    print(
        f"  nucleolus: center=({nuc_center[0]:.2f},0,0) axes="
        f"({nuc_axes[0]:.2f},{nuc_axes[1]:.2f},{nuc_axes[2]:.2f}) "
        f"|S_nuc|={len(s_nuc)} ({100*nuc_frac:.2f}% discrete nucleus)"
    )
    print(
        f"  nucleolar occupancy: {n_inside}/{len(s_nuc)} = {nuc_occupancy:.3f} "
        f"({n_rdna_chain} chrXII rDNA + {n_scaffold} scaffold)"
    )
    print(f"  rDNA chain Rg = {rdna_rg:.2f} sigma | centroid_x = {rdna_centroid[0]:.2f}")
    print(f"  telomeres: {len(telo_ids)} | bonds: {len(bonds_group)} | angles: {len(angles_group)}")
    print(f"  global lattice occupancy: {global_packing:.3f}")
    print()

    if npz_path:
        np.savez(
            npz_path,
            typeid=ptypeid,
            chr_id=chr_id,
            bin_size=np.int32(bin_size),
            l_poly=np.array(l_poly, dtype=np.int32),
            cen_ids=cen_ids,
            telo_ids=telo_ids,
            rdna_ids=rdna_ids,
            scaffold_ids=scaffold_ids,
            spb_idx=np.int32(spb_idx),
            n_chrom=np.int32(n_chrom),
            n_nucleolar_scaffold=np.int32(n_scaffold),
            bonds_group=bonds_group,
            bonds_typeid=bonds_typeid,
            bonds_types=np.array(bond_types),
            angles_group=angles_group,
            angles_typeid=angles_typeid,
            angles_types=np.array(angle_types),
            nucleolus_center=nuc_center,
            nucleolus_axes=np.array(nuc_axes, dtype=float),
            nucleolus_fraction_discrete=np.float64(nuc_frac),
            n_S_nuc=np.int32(len(s_nuc)),
            n_S_out=np.int32(len(s_out)),
        )

    return frame, cen_ids, telo_ids, rdna_ids, spb_idx, l_poly


# ---------------------------------------------------------------------------
# FIRE calibration
# ---------------------------------------------------------------------------

def fire_calibration(
    simulation,
    ptc,
    gsd_writer,
    n_particles,
    thermo,
    forces,
    tol=None,
    spb_idx=None,
    n_blocks=None,
    n_steps=None,
    max_displacement=None,
    label="FIRE",
):
    """Run a capped FIRE minimization while keeping the SPB fixed."""
    import hoomd

    if spb_idx is None:
        raise ValueError("spb_idx is required")
    tol = float(ptc.fire_tol if tol is None else tol)
    n_blocks = int(ptc.n_fire_core_blocks if n_blocks is None else n_blocks)
    n_steps = int(ptc.n_fire_steps if n_steps is None else n_steps)
    max_displacement = float(ptc.fire_max_displacement if max_displacement is None else max_displacement)

    if n_blocks <= 0 or n_steps <= 0:
        print(f"  [{label}] skipped")
        return

    group_all = hoomd.filter.All()
    group_spb = hoomd.filter.Tags([int(spb_idx)])
    group_move = hoomd.filter.SetDifference(f=group_all, g=group_spb)

    fire = hoomd.md.minimize.FIRE(
        dt=float(ptc.dt_fire),
        force_tol=tol,
        angmom_tol=tol,
        energy_tol=tol,
        forces=forces,
        methods=[
            hoomd.md.methods.DisplacementCapped(
                filter=group_move,
                maximum_displacement=max_displacement,
            )
        ],
    )

    simulation.operations.integrator = fire
    simulation.operations.writers.append(gsd_writer)
    simulation.run(0)
    print(f"  [{label}] E_pot/N = {thermo.potential_energy / n_particles:.4g}")

    for i in range(n_blocks):
        simulation.run(n_steps)
        if fire.converged:
            print(f"  [{label}] converged at block {i + 1}/{n_blocks}")
            break
    else:
        print(f"  [{label}] reached max blocks ({n_blocks})")

    print(f"  [{label}] E_pot/N = {thermo.potential_energy / n_particles:.4g}")

    for _ in range(len(fire.forces)):
        fire.forces.pop()
    for _ in range(len(fire.methods)):
        fire.methods.pop()

    # Detach exactly the writer used by this FIRE stage. Avoid pop(0),
    # which can remove the wrong writer if another logger/writer is added
    # before the FIRE writer in the operations list.
    if gsd_writer in simulation.operations.writers:
        simulation.operations.writers.remove(gsd_writer)