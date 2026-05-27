"""
Yeast nucleus initial configuration builder (off-lattice).

Continuous Brownian-bridge arm construction. Each chromosomal arm is grown
between two pre-placed anchors (centromere in the SPB shell, telomere on a
peripheral sphere); each Gaussian step combines a deterministic drift toward
the remaining target with isotropic noise. Soft overlap avoidance is provided
by a uniform spatial hash; residual contacts are relaxed by the harmonic
backbone + WCA pair force during FIRE.

Compared to the previous SAW-on-lattice builder this is overlap-tolerant,
scales linearly with bead count and has no parity/Manhattan-distance
constraints between bridge endpoints.
"""

from __future__ import annotations

import math

import numpy as np
import gsd.hoomd

import nucleus.genome as gn
from nucleus._log import info, warn
from nucleus.custom import ProgressBar


# ---------------------------------------------------------------------------
# Spatial hash: O(1) min-distance query against already-placed beads.
# ---------------------------------------------------------------------------

class _SpatialHash:
    """Uniform-grid hash with cell size equal to the soft separation we
    want to enforce. Each query reads at most 27 cells.
    """

    __slots__ = ("h", "_cells")

    def __init__(self, cell_size: float):
        self.h = float(cell_size)
        self._cells: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}

    def _key(self, p) -> tuple[int, int, int]:
        h = self.h
        return (
            int(math.floor(float(p[0]) / h)),
            int(math.floor(float(p[1]) / h)),
            int(math.floor(float(p[2]) / h)),
        )

    def add(self, p) -> None:
        self._cells.setdefault(self._key(p), []).append(
            (float(p[0]), float(p[1]), float(p[2]))
        )

    def min_dist_sq(self, p) -> float:
        kx, ky, kz = self._key(p)
        cells = self._cells
        best = math.inf
        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        for ix in (kx - 1, kx, kx + 1):
            for iy in (ky - 1, ky, ky + 1):
                for iz in (kz - 1, kz, kz + 1):
                    bucket = cells.get((ix, iy, iz))
                    if not bucket:
                        continue
                    for qx, qy, qz in bucket:
                        dx = px - qx
                        dy = py - qy
                        dz = pz - qz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best:
                            best = d2
        return best


# ---------------------------------------------------------------------------
# Nucleolar geometry
# ---------------------------------------------------------------------------

def _ellipsoid_volume_fraction(R, center, axes):
    """Discrete clipped volume fraction of an ellipsoid inside the nucleus,
    estimated on a 1 sigma cubic grid. Vectorised; only used for axis
    calibration, not for placement.
    """
    R_clip = float(R) - 1.0
    Ri = int(np.ceil(R_clip))
    grid = np.arange(-Ri, Ri + 1, dtype=float)
    X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
    in_sphere = (X * X + Y * Y + Z * Z) <= R_clip * R_clip
    n_total = int(in_sphere.sum())
    if n_total == 0:
        raise RuntimeError("[build] empty nuclear lattice; increase nucleus_radius")
    inv = 1.0 / np.asarray(axes, dtype=float)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    DX = (X - cx) * inv[0]
    DY = (Y - cy) * inv[1]
    DZ = (Z - cz) * inv[2]
    in_ell = (DX * DX + DY * DY + DZ * DZ) < 1.0
    return int((in_sphere & in_ell).sum()) / n_total


def _auto_nucleolus_axes(protocol):
    """Binary-search the axis scale that matches nucleolus_target_fraction."""
    R = float(protocol.nucleus_radius)
    center = np.array([protocol.nucleolus_center_fraction * R, 0.0, 0.0], dtype=float)
    ratio = np.asarray(protocol.nucleolus_axis_ratio, dtype=float)
    ratio = ratio / np.mean(ratio)
    target = float(protocol.nucleolus_target_fraction)

    lo = 0.5
    hi = max(1.0, 0.75 * R)
    for _ in range(12):
        if _ellipsoid_volume_fraction(R, center, hi * ratio) >= target:
            break
        hi *= 1.35
    else:
        raise RuntimeError(
            f"[build] cannot reach nucleolus_target_fraction={target:.3f} "
            f"with center_fraction={protocol.nucleolus_center_fraction}. Move "
            "the nucleolus inward or lower the target fraction."
        )

    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _ellipsoid_volume_fraction(R, center, mid * ratio) < target:
            lo = mid
        else:
            hi = mid

    axes = tuple(0.5 * (lo + hi) * ratio)
    frac = _ellipsoid_volume_fraction(R, center, axes)
    return center, axes, frac


def _ellipsoid_q(p, center, inv_axes) -> float:
    """Return the ellipsoid quadric q = sum_i ((p - c)_i / a_i)^2."""
    dx = (p[0] - center[0]) * inv_axes[0]
    dy = (p[1] - center[1]) * inv_axes[1]
    dz = (p[2] - center[2]) * inv_axes[2]
    return dx * dx + dy * dy + dz * dz


def _place_rdna_endpoints(nuc_center, nuc_axes, spb_pos, R_clip,
                           surface_margin=0.05, bridge_offset=1.0):
    """Place rDNA chain endpoints just inside the (ellipsoid ∩ nucleus)
    intersection, plus a bridge anchor one sigma outside the ellipsoid on
    the SPB side. Endpoints are parameterised along unit-vector rays from
    the nucleolus centre so we can clip to whichever surface comes first.
    """
    c = np.asarray(nuc_center, dtype=float)
    a = np.asarray(nuc_axes, dtype=float)
    spb = np.asarray(spb_pos, dtype=float)
    R_clip_sq = R_clip * R_clip

    def s_ellipsoid(u):
        return 1.0 / np.linalg.norm(u / a)

    def s_nucleus(u):
        # Solve |c + s*u|^2 = R_clip^2  ->  s^2 + 2(c.u)s + (c.c - R^2) = 0
        B = 2.0 * float(c @ u)
        C = float(c @ c) - R_clip_sq
        disc = B * B - 4.0 * C
        if disc < 0.0:
            return math.inf
        sq = math.sqrt(disc)
        cands = [s for s in ((-B - sq) * 0.5, (-B + sq) * 0.5) if s > 0.0]
        return min(cands) if cands else math.inf

    u_in = (spb - c) / np.linalg.norm(spb - c)   # SPB-facing direction
    u_out = -u_in                                 # anti-SPB direction
    s_in_max = min(s_ellipsoid(u_in), s_nucleus(u_in))
    s_out_max = min(s_ellipsoid(u_out), s_nucleus(u_out))

    rdna_first = c + (1.0 - surface_margin) * s_in_max * u_in
    rdna_last = c + (1.0 - surface_margin) * s_out_max * u_out
    # Bridge anchor: one sigma past the ellipsoid in the SPB direction, but
    # never past the nucleus wall.
    s_bridge = min(s_ellipsoid(u_in) + bridge_offset,
                   (1.0 - surface_margin) * s_nucleus(u_in))
    bridge_endpoint = c + s_bridge * u_in
    return rdna_first, rdna_last, bridge_endpoint


# ---------------------------------------------------------------------------
# Telomere / centromere placement
# ---------------------------------------------------------------------------

def _random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def _fibonacci_sphere(n_points: int, radius: float, rng) -> np.ndarray:
    """Quasi-uniform points on a sphere via the golden-angle spiral, then a
    random SO(3) rotation so different runs get different layouts.
    """
    phi_g = (1.0 + math.sqrt(5.0)) / 2.0
    i = np.arange(n_points, dtype=float)
    z = 1.0 - 2.0 * (i + 0.5) / n_points
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = 2.0 * math.pi * i / phi_g
    pts = np.stack([r_xy * np.cos(theta), r_xy * np.sin(theta), z], axis=1) * radius
    return pts @ _random_rotation(rng).T


def _sample_in_shell(center, r_min, r_max, R_clip, hash_, min_sep, rng,
                      forbidden_ellipsoid=None, n_tries=400):
    """Uniform sample in the spherical shell around `center`, rejecting
    sphere-wall hits, ellipsoid penetration and overlaps below `min_sep`.
    """
    R_clip_sq = R_clip * R_clip
    min_sep_sq = min_sep * min_sep
    r_min3 = r_min ** 3
    r_span = r_max ** 3 - r_min ** 3
    for _ in range(n_tries):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u) + 1e-12
        r = (r_min3 + r_span * float(rng.uniform())) ** (1.0 / 3.0)
        p = center + r * u
        if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > R_clip_sq:
            continue
        if forbidden_ellipsoid is not None:
            if _ellipsoid_q(p, forbidden_ellipsoid["center"],
                            forbidden_ellipsoid["inv_axes"]) < 1.0:
                continue
        if hash_.min_dist_sq(p) < min_sep_sq:
            continue
        return p
    raise RuntimeError(
        "[build] cannot sample a free centromere site near the SPB. "
        "Increase rabl_cen_shell or lower nucleolus_target_fraction."
    )


# ---------------------------------------------------------------------------
# Brownian bridge between two pre-placed anchors
# ---------------------------------------------------------------------------

def _bridged_walk(start, end, n_steps, R_clip, hash_, min_sep, sigma_step, rng,
                   inside_ellipsoid=None, outside_ellipsoid=None,
                   n_tries=24, register=True):
    """Brownian bridge from `start` to `end` in `n_steps` Gaussian steps.

    Each candidate step is drift + Gaussian noise:
      drift = (end - cur) / remaining
    so the expected end of the walk is exactly `end` and the per-step
    variance is sigma_step^2.

    Sphere-wall hits are projected back inside the nucleus (instead of
    being rejected) so the candidate pool is never empty in dense regions.
    Ellipsoid constraints stay strict. Among the surviving candidates the
    one with the largest neighbour separation is taken; if every candidate
    overlaps below min_sep, the least-overlapping is accepted.

    Returns (n_steps + 1) positions; pts[0] == start, pts[-1] == end.
    Intermediate beads are added to `hash_` when register=True; endpoints
    are assumed to be already registered by the caller.
    """
    pts = np.empty((n_steps + 1, 3), dtype=float)
    pts[0] = np.asarray(start, dtype=float)
    pts[n_steps] = np.asarray(end, dtype=float)
    if n_steps < 2:
        return pts

    end_arr = pts[n_steps]
    cur = pts[0].copy()
    R_clip_sq = R_clip * R_clip
    min_sep_sq = min_sep * min_sep

    inside_c = inside_ellipsoid["center"] if inside_ellipsoid is not None else None
    inside_inv = inside_ellipsoid["inv_axes"] if inside_ellipsoid is not None else None
    outside_c = outside_ellipsoid["center"] if outside_ellipsoid is not None else None
    outside_inv = outside_ellipsoid["inv_axes"] if outside_ellipsoid is not None else None

    # Pre-draw all noise: one np.random.normal call is much cheaper than
    # n_steps * n_tries scalar draws.
    noise = rng.normal(0.0, sigma_step, size=(n_steps, n_tries, 3))

    for i in range(1, n_steps):
        remaining = n_steps - i + 1
        drift = (end_arr - cur) / remaining

        best = None
        best_sep_sq = -math.inf
        for t in range(n_tries):
            cand = cur + drift + noise[i - 1, t]
            # Project back inside the nucleus if needed.
            c2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2]
            if c2 > R_clip_sq:
                cand = cand * (R_clip / math.sqrt(c2))
            # Ellipsoid constraints stay strict (no clean projection back).
            if inside_c is not None and _ellipsoid_q(cand, inside_c, inside_inv) >= 1.0:
                continue
            if outside_c is not None and _ellipsoid_q(cand, outside_c, outside_inv) < 1.0:
                continue
            sep_sq = hash_.min_dist_sq(cand)
            if sep_sq >= min_sep_sq:
                best = cand
                best_sep_sq = sep_sq
                break
            if sep_sq > best_sep_sq:
                best_sep_sq = sep_sq
                best = cand

        if best is None:
            # All candidates hit the ellipsoid constraint. Resort to a
            # drift + fresh-noise step, clamped to 1.5 sigma so a runaway
            # iteration cannot create a multi-sigma bond, then projected
            # back inside the nucleus.
            step = drift + rng.normal(0.0, sigma_step, size=3)
            s2 = step[0] * step[0] + step[1] * step[1] + step[2] * step[2]
            if s2 > 2.25:
                step = step * (1.5 / math.sqrt(s2))
            cand = cur + step
            c2 = cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2]
            if c2 > R_clip_sq:
                cand = cand * (R_clip / math.sqrt(c2))
            best = cand

        pts[i] = best
        if register:
            hash_.add(best)
        cur = best

    return pts


# ---------------------------------------------------------------------------
# Pair-overlap relaxation
# ---------------------------------------------------------------------------

def _relax_overlaps(positions, mobile_lo, mobile_hi, R_clip, target_sep,
                     n_iter=10, push_factor=0.5):
    """Iteratively push apart pairs of mobile beads below `target_sep`.

    A few cheap O(N log N) sweeps with cKDTree.query_pairs eliminate the
    sub-0.5 sigma contacts that the Brownian-bridge phase can leave behind,
    which is what makes the WCA pair force explode on the first FIRE step.
    Endpoint beads (centromeres, telomeres, rDNA anchors) drift a fraction
    of sigma at most -- their geometric constraints stay satisfied within
    the build tolerance.
    """
    from scipy.spatial import cKDTree

    target_sq = target_sep * target_sep
    R2 = R_clip * R_clip
    sl = slice(mobile_lo, mobile_hi)
    for _ in range(int(n_iter)):
        sub = positions[sl]
        tree = cKDTree(sub)
        pairs = tree.query_pairs(r=target_sep, output_type="ndarray")
        if len(pairs) == 0:
            return
        # Sequential push so concurrent overlaps stay consistent. The pair
        # count is typically small after the first iteration; the Python
        # loop is not a bottleneck.
        for i_local, j_local in pairs:
            pi = sub[i_local]; pj = sub[j_local]
            dx = pi[0] - pj[0]; dy = pi[1] - pj[1]; dz = pi[2] - pj[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 >= target_sq or d2 < 1e-18:
                continue
            d = math.sqrt(d2)
            shift = push_factor * (target_sep - d) / d
            sx = dx * shift; sy = dy * shift; sz = dz * shift
            sub[i_local, 0] += sx; sub[i_local, 1] += sy; sub[i_local, 2] += sz
            sub[j_local, 0] -= sx; sub[j_local, 1] -= sy; sub[j_local, 2] -= sz
            # Project back into the nucleus.
            ri2 = sub[i_local, 0] ** 2 + sub[i_local, 1] ** 2 + sub[i_local, 2] ** 2
            if ri2 > R2:
                f = R_clip / math.sqrt(ri2)
                sub[i_local, 0] *= f; sub[i_local, 1] *= f; sub[i_local, 2] *= f
            rj2 = sub[j_local, 0] ** 2 + sub[j_local, 1] ** 2 + sub[j_local, 2] ** 2
            if rj2 > R2:
                f = R_clip / math.sqrt(rj2)
                sub[j_local, 0] *= f; sub[j_local, 1] *= f; sub[j_local, 2] *= f
        positions[sl] = sub


# ---------------------------------------------------------------------------
# Off-chain rDNA copies (volumetric tandem-array model)
# ---------------------------------------------------------------------------

def _resolve_rdna_copies_count(protocol, n_rdna_chain, nuc_axes, R):
    """Number of off-chain rDNA copies filling the nucleolar ellipsoid.

    Copies are typed `rdna`, contribute to Hi-C signal (folded onto the
    chr XII rDNA bins via bead_to_matrix), and are placed inside the
    ellipsoid with the same WCA exclusion as chromatin. The genomic rDNA
    chain already in the ellipsoid is subtracted from the target so the
    total nucleolar bead count matches the requested occupancy.
    """
    raw = protocol.nucleolar_copies_count
    if isinstance(raw, str) and raw.lower() == "auto":
        # Approximate the number of unit-sigma "sites" inside the ellipsoid
        # by its volume; scale by the requested occupancy.
        vol = (4.0 / 3.0) * math.pi * float(nuc_axes[0]) * float(nuc_axes[1]) * float(nuc_axes[2])
        target_particles = int(round(float(protocol.nucleolar_copies_occupancy) * vol))
        return max(0, target_particles - int(n_rdna_chain))
    return int(raw)


def _sample_inside_ellipsoid(n_points, center, axes, R_clip, hash_, min_sep,
                              rng, n_tries=2000):
    """Uniform sampling inside the ellipsoid with overlap rejection."""
    a = np.asarray(axes, dtype=float)
    R_clip_sq = R_clip * R_clip
    min_sep_sq = min_sep * min_sep
    out = np.empty((n_points, 3), dtype=float)
    for k in range(n_points):
        for _ in range(n_tries):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u) + 1e-12
            r = float(rng.uniform()) ** (1.0 / 3.0)
            p = center + r * (a * u)
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > R_clip_sq:
                continue
            if hash_.min_dist_sq(p) < min_sep_sq:
                continue
            out[k] = p
            hash_.add(p)
            break
        else:
            raise RuntimeError(
                f"[build] cannot place rDNA copy {k}/{n_points}. "
                "Lower nucleolar_copies_occupancy or enlarge the ellipsoid."
            )
    return out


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

    # Geometry banner + sanity warnings BEFORE the heavy SAW work, so the
    # user sees what they got (and any warning) even if the build fails.
    sigma_nm = getattr(protocol, "sigma_nm", None)
    phi_effective = float(n_chrom) / (8.0 * R ** 3)
    R_um_attr = getattr(protocol, "nucleus_radius_um", None)
    if sigma_nm is not None and R_um_attr is not None:
        info("build",
             f"geometry: R = {R:.0f} sigma = {float(R_um_attr):.1f} um "
             f"(sigma = {sigma_nm:.0f} nm, phi = {phi_effective:.3f}) | bin = {bin_size} bp")
    else:
        info("build",
             f"geometry: R = {R:.0f} sigma | bin = {bin_size} bp | phi = {phi_effective:.3f}")
    if phi_effective > 0.30:
        warn("build",
             f"phi = {phi_effective:.2f} > 0.30: chromatin is densely packed; "
             f"the build may stall and FIRE may eject particles. Increase "
             f"nucleus_radius_um or lower nucleus_phi.")
    elif phi_effective < 0.02:
        warn("build",
             f"phi = {phi_effective:.2f} < 0.02: unrealistically dilute for "
             f"yeast (typical 0.08-0.15). Check nucleus_radius_um / nucleus_phi.")
    if R < 8.0:
        warn("build",
             f"R = {R:.1f} sigma is very small for {n_chrom} beads; the "
             f"coarse-grain resolution barely fits in the nucleus.")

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

    # Nucleolar geometry: continuous ellipsoid; the lattice estimate is only
    # used to calibrate axes against the requested volume fraction.
    if bool(protocol.nucleolus_auto_axes):
        nuc_center, nuc_axes, nuc_frac = _auto_nucleolus_axes(protocol)
        protocol.nucleolus_a, protocol.nucleolus_b, protocol.nucleolus_c = map(float, nuc_axes)
        protocol.nucleolus_center = nuc_center.copy()
    else:
        nuc_center = np.array([protocol.nucleolus_center_fraction * R, 0.0, 0.0], dtype=float)
        nuc_axes = (float(protocol.nucleolus_a), float(protocol.nucleolus_b), float(protocol.nucleolus_c))
        nuc_frac = _ellipsoid_volume_fraction(R, nuc_center, nuc_axes)
    inv_axes = 1.0 / np.asarray(nuc_axes, dtype=float)
    ellipsoid = {"center": nuc_center, "inv_axes": inv_axes}

    n_rdna_copies = _resolve_rdna_copies_count(protocol, n_rdna_chain, nuc_axes, R)
    if n_rdna_copies < 0:
        raise RuntimeError(f"[build] rDNA copy count must be >= 0, got {n_rdna_copies}")

    spb_idx = n_chrom + n_rdna_copies
    n_total = spb_idx + 1
    positions = np.zeros((n_total, 3), dtype=float)

    min_sep = float(protocol.min_separation)
    sigma_step = float(protocol.init_step_sigma)
    R_clip = R - 1.0
    hash_ = _SpatialHash(cell_size=min_sep)

    # --- SPB ---------------------------------------------------------------
    spb_pos = np.array([-float(protocol.spb_wall_fraction) * R, 0.0, 0.0], dtype=float)
    if np.linalg.norm(spb_pos) >= R:
        spb_pos = spb_pos * (R - 0.5) / np.linalg.norm(spb_pos)
    if _ellipsoid_q(spb_pos, nuc_center, inv_axes) < 1.0:
        raise RuntimeError(
            "[build] SPB lies inside the nucleolar ellipsoid. Move the "
            "nucleolus further anti-SPB or shrink it."
        )
    positions[spb_idx] = spb_pos
    hash_.add(spb_pos)

    # --- rDNA endpoints + bridge anchor inside / outside the nucleolus ----
    rdna_first_pos, rdna_last_pos, bridge_endpoint_pos = _place_rdna_endpoints(
        nuc_center, nuc_axes, spb_pos, R_clip,
    )

    # --- Telomeres on the inner periphery ---------------------------------
    # The chr XII right telomere is now a regular peripheral telomere: the
    # rDNA only spans [RDNA_START_BP, RDNA_END_BP); the distal portion of
    # chr XII is normal chromatin that walks from the nucleolar surface
    # back out to a fibonacci-sphere slot like every other telomere.
    R_telo = float(protocol.telomere_target_radius_fraction) * R
    telo_points = _fibonacci_sphere(2 * gn.N_CHR, R_telo, rng)
    rng.shuffle(telo_points)
    for k, gid in enumerate(telo_ids):
        positions[int(gid)] = telo_points[k]
        hash_.add(telo_points[k])
    positions[s_c12 + rdna_first_local] = rdna_first_pos
    hash_.add(rdna_first_pos)
    if n_rdna_chain >= 2:
        positions[s_c12 + rdna_last_local] = rdna_last_pos
        hash_.add(rdna_last_pos)

    # --- rDNA chain inside the ellipsoid ----------------------------------
    if n_rdna_chain >= 3:
        rdna_walk = _bridged_walk(
            start=rdna_first_pos, end=rdna_last_pos,
            n_steps=n_rdna_chain - 1,
            R_clip=R_clip, hash_=hash_, min_sep=min_sep, sigma_step=sigma_step,
            rng=rng, inside_ellipsoid=ellipsoid,
        )
        for k in range(1, n_rdna_chain - 1):
            positions[s_c12 + rdna_first_local + k] = rdna_walk[k]

    # --- Chromosome arms (bridged Brownian walks) -------------------------
    chr_order = sorted(range(gn.N_CHR), key=lambda c: -l_poly[c])
    cen_shell_min = 0.5
    # Clamp the cen-SPB placement shell so the cen_spb harmonic bond is not
    # initialised in a >>r0 stretched state. Otherwise FIRE has to relax 16
    # simultaneously stretched k=k_cen_spb springs while the bulk is capped at
    # fire_max_displacement -- in practice the chains attached to the
    # centromeres get dragged so violently that a bead can punch through the
    # ForceShiftedLJ wall and exit the simulation box.
    r0_cs = float(protocol.r0_cen_spb)
    rabl_max = float(protocol.rabl_cen_shell)
    # Headroom of 2 sigma above r0 keeps the placement geometrically robust
    # (the SPB pole has telomeres + nucleus wall nearby) while keeping the
    # initial cen-SPB stretch below 2 sigma -- well within FIRE's relaxation
    # capacity at fire_max_displacement=0.05.
    cen_shell_max = min(rabl_max, r0_cs + 2.0)
    if rabl_max > cen_shell_max + 1e-6:
        warn("build",
             f"rabl_cen_shell={rabl_max:.2f} >> r0_cen_spb={r0_cs:.2f}: "
             f"clamping centromere placement shell to r_max={cen_shell_max:.2f} "
             f"to avoid initially stretched cen_spb bonds (which can punch "
             f"chromatin beads through the wall during FIRE). Lower "
             f"rabl_cen_shell in config to silence this warning.")

    # First pass: place all 16 centromere anchors before growing any arm.
    # If we interleaved placement and arms (as before) the early arms would
    # fill the SPB shell with bonded chromatin and starve the last few
    # centromeres of free sites -- a failure that only fires for tight
    # nuclei (high nucleus_phi, small R) because the shell volume scales
    # with R while r0_cen_spb does not.
    cen_positions = {}
    for c in chr_order:
        cen_pos = _sample_in_shell(
            center=spb_pos, r_min=cen_shell_min, r_max=cen_shell_max,
            R_clip=R_clip, hash_=hash_, min_sep=min_sep, rng=rng,
            forbidden_ellipsoid=ellipsoid,
        )
        cen_positions[c] = cen_pos
        positions[int(cen_ids[c])] = cen_pos
        hash_.add(cen_pos)

    for c in chr_order:
        n = int(l_poly[c])
        s = int(starts[c])
        cen_g = int(cen_ids[c])
        cen_loc = cen_g - s
        is_xii = (c == c12)
        telo_left_pos = positions[int(telo_ids[2 * c])]
        telo_right_pos = positions[int(telo_ids[2 * c + 1])]
        cen_pos = cen_positions[c]

        # Left arm: cen -> telo_left (excludes the nucleolus).
        if cen_loc > 0:
            left = _bridged_walk(
                start=cen_pos, end=telo_left_pos, n_steps=cen_loc,
                R_clip=R_clip, hash_=hash_, min_sep=min_sep, sigma_step=sigma_step,
                rng=rng, outside_ellipsoid=ellipsoid,
            )
            for k in range(1, cen_loc):
                positions[s + cen_loc - k] = left[k]

        if is_xii:
            # Bridge: cen -> bridge_endpoint (just outside the nucleolus,
            # adjacent to rdna_first via a single backbone bond).
            n_bridge = rdna_first_local - cen_loc - 1
            if n_bridge < 1:
                raise RuntimeError(
                    f"[build] chr XII cannot bridge cen local {cen_loc} to "
                    f"rDNA local {rdna_first_local}; n_bridge={n_bridge}."
                )
            bridge_idx = s + rdna_first_local - 1
            positions[bridge_idx] = bridge_endpoint_pos
            hash_.add(bridge_endpoint_pos)
            if n_bridge >= 2:
                bridge = _bridged_walk(
                    start=cen_pos, end=bridge_endpoint_pos, n_steps=n_bridge,
                    R_clip=R_clip, hash_=hash_, min_sep=min_sep, sigma_step=sigma_step,
                    rng=rng, outside_ellipsoid=ellipsoid,
                )
                for k in range(1, n_bridge):
                    positions[s + cen_loc + k] = bridge[k]

            # Tail: rdna_last -> telo_right. The walk starts at the
            # nucleolar surface (rdna_last_pos sits just inside the
            # ellipsoid) and ends at a regular peripheral telomere. The
            # outside_ellipsoid constraint is enabled so the chromatin tail
            # does not re-enter the nucleolar volume mid-walk; the few
            # initial steps that begin from inside fall back on a drift
            # step that pushes the walk outward toward telo_right_pos.
            n_tail = n - 1 - rdna_last_local
            if n_tail >= 1:
                tail = _bridged_walk(
                    start=rdna_last_pos, end=telo_right_pos, n_steps=n_tail,
                    R_clip=R_clip, hash_=hash_, min_sep=min_sep, sigma_step=sigma_step,
                    rng=rng, outside_ellipsoid=ellipsoid,
                )
                for k in range(1, n_tail):
                    positions[s + rdna_last_local + k] = tail[k]
        else:
            # Right arm: cen -> telo_right (excludes the nucleolus).
            n_right = n - 1 - cen_loc
            if n_right > 0:
                right = _bridged_walk(
                    start=cen_pos, end=telo_right_pos, n_steps=n_right,
                    R_clip=R_clip, hash_=hash_, min_sep=min_sep, sigma_step=sigma_step,
                    rng=rng, outside_ellipsoid=ellipsoid,
                )
                for k in range(1, n_right):
                    positions[s + cen_loc + k] = right[k]

    # --- Overlap relaxation (cheap pre-FIRE pass) -------------------------
    # The Brownian-bridge phase is overlap-tolerant by construction; this
    # sweep lifts any sub-target_sep contacts so the WCA pair force does
    # not see catastrophic overlaps on its first step.
    _relax_overlaps(
        positions, mobile_lo=0, mobile_hi=n_chrom,
        R_clip=R_clip, target_sep=0.85, n_iter=20,
    )

    # Re-project telomeres onto the RATTLE manifold. The relax pass may nudge
    # them off the sphere, and RATTLE methods require on-manifold starts.
    R_telo = float(protocol.telomere_target_radius_fraction) * R
    for gid in telo_ids:
        gid_i = int(gid)
        p = positions[gid_i]
        n = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        if n > 1e-12:
            positions[gid_i] = p * (R_telo / n)

    # --- Off-chain rDNA copies (deferred so they do not crowd the rDNA  --
    # --- chain or compete with bridges for surface space)               --
    if n_rdna_copies > 0:
        # _relax_overlaps moved chromatin in-place but the spatial hash still
        # holds the *pre-relax* positions, so sampling against this stale
        # index would let copies land on top of chromatin beads (we have
        # observed rDNA-chromatin overlaps as small as 0.3 sigma, which
        # FIRE cannot recover from -- the copy ends up ejected from the
        # box). Rebuild the hash from current positions before placement.
        hash_ = _SpatialHash(cell_size=min_sep)
        hash_.add(spb_pos)
        for k in range(n_chrom):
            hash_.add(positions[k])
        copy_pts = _sample_inside_ellipsoid(
            n_rdna_copies, nuc_center, nuc_axes, R_clip, hash_, min_sep, rng,
        )
        positions[n_chrom:n_chrom + n_rdna_copies] = copy_pts

    # Final clip to the nucleus interior (defensive: walks already keep
    # positions inside R - 1, but the small WCA buffer matters at production).
    # Telomeres are excluded: their radial coordinate is controlled by RATTLE
    # and they intentionally sit closer to the membrane than this WCA buffer.
    n_mobile = n_chrom + n_rdna_copies
    radii = np.linalg.norm(positions[:n_mobile], axis=1)
    clip = R - 1.2
    too_far = radii > clip
    too_far[np.asarray(telo_ids, dtype=np.int32)] = False
    if np.any(too_far):
        idx = np.nonzero(too_far)[0]
        positions[idx] *= (clip / np.maximum(radii[idx], 1e-12))[:, None]

    # --- Particle arrays ---------------------------------------------------
    rdna_typeid = gn.BEAD_TYPES.index("rdna")
    spb_typeid = gn.BEAD_TYPES.index("spb")
    ptypeid = np.concatenate([
        typeid,
        np.full(n_rdna_copies, rdna_typeid, dtype=np.int32),
        np.array([spb_typeid], dtype=np.int32),
    ]).astype(np.uint32)
    mass = np.ones(n_total) * float(protocol.lj_mass)
    mass[spb_idx] = 1.0e4 * float(protocol.lj_mass)

    # --- Topology ---------------------------------------------------------
    bond_types = ["backbone", "cen_spb", "smc"]
    backbone_bonds = []
    for c in range(gn.N_CHR):
        s = int(starts[c])
        for i in range(int(l_poly[c]) - 1):
            backbone_bonds.append([s + i, s + i + 1])
    backbone_bonds = np.array(backbone_bonds, dtype=np.uint32)
    cen_spb_bonds = np.array(
        [[int(cen_ids[c]), spb_idx] for c in range(gn.N_CHR)], dtype=np.uint32,
    )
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
    angles_group = np.array(angles_group, dtype=np.uint32)
    angles_typeid = np.zeros(len(angles_group), dtype=np.uint32)

    # --- GSD frame --------------------------------------------------------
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

    # --- Diagnostics ------------------------------------------------------
    rdna_copy_ids = np.arange(n_chrom, n_chrom + n_rdna_copies, dtype=np.int32)
    rdna_pos_arr = positions[rdna_ids]
    rdna_centroid = rdna_pos_arr.mean(axis=0)
    rdna_rg = float(np.sqrt(((rdna_pos_arr - rdna_centroid) ** 2).sum(axis=1).mean()))
    bond_vec = positions[bonds_group[:, 1]] - positions[bonds_group[:, 0]]
    bond_lens = np.linalg.norm(bond_vec, axis=1)

    info("build",
         f"{n_total} particles ({n_chrom} chromatin + {n_rdna_copies} rdna_copies + 1 spb)")
    info("build",
         f"nucleolus {100 * nuc_frac:.1f}% "
         f"(axes {nuc_axes[0]:.1f}/{nuc_axes[1]:.1f}/{nuc_axes[2]:.1f}) "
         f"| rDNA Rg {rdna_rg:.1f}")
    info("build",
         f"{len(bonds_group)} bonds | {len(angles_group)} angles "
         f"| init bond mean {bond_lens.mean():.2f} sigma "
         f"(max {bond_lens.max():.2f})")

    # --- Hi-C bead-to-matrix mapping --------------------------------------
    # Off-chain rDNA copies have no native row/column in the genomic
    # (n_chrom, n_chrom) Hi-C matrix. We fold each copy onto one of the
    # genomic rDNA bin indices (round-robin → uniform distribution across
    # the rDNA window). Hi-C accumulation uses this map to redirect
    # contacts involving copies onto the chr XII rDNA rows/columns. For
    # genomic beads the mapping is identity.
    bead_to_matrix = np.arange(n_chrom + n_rdna_copies, dtype=np.int32)
    if n_rdna_copies > 0 and len(rdna_ids) > 0:
        rdna_global = np.asarray(rdna_ids, dtype=np.int32)
        copy_map = rdna_global[np.arange(n_rdna_copies, dtype=np.int32) % len(rdna_global)]
        bead_to_matrix[n_chrom:n_chrom + n_rdna_copies] = copy_map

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
            rdna_copy_ids=rdna_copy_ids,
            bead_to_matrix=bead_to_matrix,
            spb_idx=np.int32(spb_idx),
            n_chrom=np.int32(n_chrom),
            n_rdna_copies=np.int32(n_rdna_copies),
            bonds_group=bonds_group,
            bonds_typeid=bonds_typeid,
            bonds_types=np.array(bond_types),
            angles_group=angles_group,
            angles_typeid=angles_typeid,
            angles_types=np.array(angle_types),
            nucleolus_center=nuc_center,
            nucleolus_axes=np.array(nuc_axes, dtype=float),
            nucleolus_volume_fraction=np.float64(nuc_frac),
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
    telo_ids=None,
    manifold=None,
    n_blocks=None,
    n_steps=None,
    max_displacement=None,
    label="FIRE",
    colour=None,
):
    """Run a capped FIRE minimization while keeping the SPB fixed.

    The bulk chromatin is integrated with DisplacementCapped, which bounds
    per-step motion against initial high-force overlaps. When `telo_ids`
    and `manifold` are provided, telomeres are integrated separately with
    rattle.NVE so they remain exactly on the peripheral sphere.
    """
    import hoomd

    if spb_idx is None:
        raise ValueError("spb_idx is required")
    tol = float(ptc.fire_tol if tol is None else tol)
    n_blocks = int(ptc.n_fire_core_blocks if n_blocks is None else n_blocks)
    n_steps = int(ptc.n_fire_steps if n_steps is None else n_steps)
    max_displacement = float(ptc.fire_max_displacement if max_displacement is None else max_displacement)

    if n_blocks <= 0 or n_steps <= 0:
        info("fire", f"{label} skipped")
        return

    group_all = hoomd.filter.All()
    pinned_tags = [int(spb_idx)]
    if telo_ids is not None and manifold is not None:
        pinned_tags.extend(int(t) for t in telo_ids)
    group_pinned = hoomd.filter.Tags(pinned_tags)
    group_bulk = hoomd.filter.SetDifference(f=group_all, g=group_pinned)

    methods = [
        hoomd.md.methods.DisplacementCapped(
            filter=group_bulk,
            maximum_displacement=max_displacement,
        )
    ]
    if telo_ids is not None and manifold is not None:
        methods.append(hoomd.md.methods.rattle.NVE(
            filter=hoomd.filter.Tags([int(t) for t in telo_ids]),
            manifold_constraint=manifold,
            tolerance=float(ptc.rattle_tolerance),
        ))

    fire = hoomd.md.minimize.FIRE(
        dt=float(ptc.dt_fire),
        force_tol=tol,
        angmom_tol=tol,
        energy_tol=tol,
        forces=forces,
        methods=methods,
    )

    simulation.operations.integrator = fire
    simulation.operations.writers.append(gsd_writer)
    simulation.run(0)
    e0 = thermo.potential_energy / n_particles

    blocks_used = n_blocks
    with ProgressBar(total=n_blocks, desc=label, colour=colour) as bar:
        for i in range(n_blocks):
            simulation.run(n_steps)
            bar.advance()
            if fire.converged:
                blocks_used = i + 1
                break

    e1 = thermo.potential_energy / n_particles
    status = "converged" if fire.converged else "max blocks"
    info("fire", f"{label} {status} in {blocks_used}/{n_blocks} blocks  E/N {e0:+.3g} -> {e1:+.3g}")

    for _ in range(len(fire.forces)):
        fire.forces.pop()
    for _ in range(len(fire.methods)):
        fire.methods.pop()

    if gsd_writer in simulation.operations.writers:
        simulation.operations.writers.remove(gsd_writer)
