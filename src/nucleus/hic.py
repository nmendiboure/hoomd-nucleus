"""
Hi-C contact map computation and experimental data loading.

Two workflows
-------------
1. Experimental Hi-C (.cool / .mcool)
   load_cool()  →  np.ndarray (N_bins × N_bins), ICE-balanced

2. Simulated Hi-C from GSD trajectory
   compute_hic_ensemble()  →  np.ndarray (N_bins × N_bins)
   Each snapshot contributes binary contacts (distance < cutoff).
   The mean over all snapshots gives the simulated contact probability.

3. P(s) analysis (contact probability vs genomic distance)
   ps_curve()  →  dict {distance_bp: mean_contact_prob}
   Used as the primary calibration target (1D summary of Hi-C).

4. Comparison metrics
   pearson_log()   →  Pearson r in log space (standard in the field)
   spearman_map()  →  rank correlation (robust to outliers)

5. Output for Genomatch
   save_ensemble()  →  npy file with N individual contact maps
"""

from __future__ import annotations

import warnings
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np
import gsd.hoomd

from .genome import BeadMetadata, N_CHROMOSOMES, chrom_n_beads


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load experimental Hi-C
# ──────────────────────────────────────────────────────────────────────────────

def load_cool(path: str, resolution: int = 5_000) -> np.ndarray:
    """
    Load an ICE-balanced Hi-C contact matrix from a .cool or .mcool file.

    Parameters
    ----------
    path       : path to .cool or .mcool file
    resolution : resolution in bp (only used for .mcool multi-resolution files)

    Returns
    -------
    hic : np.ndarray (N_bins × N_bins), float64
        ICE-balanced contact frequencies. NaN entries (unmappable bins) are
        set to 0. The matrix is symmetrised.

    Notes
    -----
    Requires the `cooler` package:  pip install cooler
    The .mcool format stores multiple resolutions under /resolutions/<bp>.
    Make sure the file contains the requested resolution.
    """
    try:
        import cooler
    except ImportError as e:
        raise ImportError(
            "The 'cooler' package is required to load .cool/.mcool files.\n"
            "Install it with:  pip install cooler"
        ) from e

    if path.endswith(".mcool"):
        uri = f"{path}::/resolutions/{resolution}"
    else:
        uri = path

    c = cooler.Cooler(uri)

    # balance=True applies ICE weights stored in the file.
    # fetch() with no argument returns the full genome-wide matrix.
    matrix = c.matrix(balance=True).fetch()

    # NaN appears for low-coverage / unmappable bins — treat as zero contact.
    matrix = np.nan_to_num(matrix, nan=0.0)

    # Ensure symmetry (cooler matrices should already be symmetric, but enforce it)
    matrix = 0.5 * (matrix + matrix.T)

    return matrix


# ──────────────────────────────────────────────────────────────────────────────
# 2. Compute simulated Hi-C from GSD trajectory
# ──────────────────────────────────────────────────────────────────────────────

def compute_hic_ensemble(
    gsd_path: str,
    table: list[BeadMetadata],
    n_bins: int,
    cutoff: float,
    skip: int = 1,
    spb_global_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Compute the mean Hi-C contact map from a GSD trajectory.

    Each frame contributes binary contacts: two beads are in contact if
    their 3D distance < `cutoff` (in LJ σ units).
    The mean over all used frames approximates the contact probability.

    Parameters
    ----------
    gsd_path       : path to the GSD trajectory file
    table          : list[BeadMetadata] from build.build_snapshot()
    n_bins         : total number of genomic bins (= total chromatin beads)
    cutoff         : contact distance threshold in σ units
    skip           : use 1 frame every `skip` frames (decorrelation)
    spb_global_idx : global index of the SPB particle (excluded from Hi-C)

    Returns
    -------
    hic : np.ndarray (n_bins × n_bins), float32
        Mean contact probability matrix, symmetrised, diagonal zeroed.

    Performance note
    ----------------
    N ≈ 2420 chromatin beads → N² ≈ 5.9M pairs per frame.
    Vectorised NumPy on a modern CPU processes ~100 frames in <1 min.
    For very large ensembles (>10 000 frames), consider chunking.
    """
    # Build lookup: global bead index → genomic bin (-1 for SPB)
    bead_to_bin = np.full(len(table) + 1, -1, dtype=np.int32)
    for b in table:
        bead_to_bin[b.global_idx] = b.genomic_bin

    hic     = np.zeros((n_bins, n_bins), dtype=np.float64)
    n_used  = 0

    with gsd.hoomd.open(gsd_path, "r") as f:
        for frame_idx, frame in enumerate(f):
            if frame_idx % skip != 0:
                continue

            pos = np.asarray(frame.particles.position)  # (N_total, 3)

            # Exclude SPB particle from contact calculation
            chrom_mask = bead_to_bin[: pos.shape[0]] >= 0
            chrom_pos  = pos[chrom_mask]                # (N_chrom, 3)
            chrom_bins = bead_to_bin[: pos.shape[0]][chrom_mask]  # (N_chrom,)

            # Pairwise distances (vectorised, O(N²) but N~2420 is small)
            diff  = chrom_pos[:, None, :] - chrom_pos[None, :, :]  # (N, N, 3)
            dist2 = (diff ** 2).sum(-1)                              # (N, N)
            contacts = dist2 < cutoff ** 2                           # (N, N) bool

            # Accumulate into Hi-C matrix via bin indices
            # np.add.at is slow for large arrays — use bincount instead
            i_idx, j_idx = np.where(contacts & (dist2 > 0))  # exclude self-contacts
            bin_i = chrom_bins[i_idx]
            bin_j = chrom_bins[j_idx]
            np.add.at(hic, (bin_i, bin_j), 1.0)

            n_used += 1

    if n_used == 0:
        raise RuntimeError(f"No frames found in {gsd_path} with skip={skip}")

    hic /= n_used
    hic = 0.5 * (hic + hic.T)   # enforce symmetry
    np.fill_diagonal(hic, 0.0)  # zero diagonal (self-contact undefined)

    return hic.astype(np.float32)


def compute_hic_single_snapshot(
    frame: gsd.hoomd.Frame,
    table: list[BeadMetadata],
    n_bins: int,
    cutoff: float,
) -> np.ndarray:
    """
    Compute a binary contact map from a single GSD frame.

    Used to build the ensemble of individual cell Hi-C maps for Genomatch:
      individual_maps[i] = compute_hic_single_snapshot(frames[i], ...)

    Returns
    -------
    hic : np.ndarray (n_bins × n_bins), bool
        Binary contact matrix (True = in contact).
    """
    bead_to_bin = {b.global_idx: b.genomic_bin for b in table}

    pos        = np.asarray(frame.particles.position)
    chrom_idx  = [i for i in range(pos.shape[0]) if i in bead_to_bin]
    chrom_pos  = pos[chrom_idx]
    chrom_bins = np.array([bead_to_bin[i] for i in chrom_idx], dtype=np.int32)

    diff    = chrom_pos[:, None, :] - chrom_pos[None, :, :]
    dist2   = (diff ** 2).sum(-1)
    contacts= (dist2 < cutoff ** 2) & (dist2 > 0)

    hic = np.zeros((n_bins, n_bins), dtype=bool)
    i_idx, j_idx = np.where(contacts)
    hic[chrom_bins[i_idx], chrom_bins[j_idx]] = True
    hic = hic | hic.T
    np.fill_diagonal(hic, False)

    return hic


def extract_ensemble_maps(
    gsd_path: str,
    table: list[BeadMetadata],
    n_bins: int,
    cutoff: float,
    skip: int = 1,
) -> np.ndarray:
    """
    Extract all individual (binary) contact maps from a trajectory.

    Returns
    -------
    maps : np.ndarray (N_frames, n_bins, n_bins), bool
        Each maps[i] is a single-cell contact map.
        Feed to Genomatch as the Hi-C ensemble.
    """
    individual = []
    with gsd.hoomd.open(gsd_path, "r") as f:
        for frame_idx, frame in enumerate(f):
            if frame_idx % skip != 0:
                continue
            m = compute_hic_single_snapshot(frame, table, n_bins, cutoff)
            individual.append(m)

    if not individual:
        raise RuntimeError(f"No frames extracted from {gsd_path}")

    return np.stack(individual, axis=0)


# ──────────────────────────────────────────────────────────────────────────────
# 3. P(s) analysis
# ──────────────────────────────────────────────────────────────────────────────

def ps_curve(
    hic: np.ndarray,
    table: list[BeadMetadata],
    bin_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the contact probability P(s) as a function of genomic distance s.

    Only intra-chromosomal contacts are used (inter-chromosomal contacts are
    excluded because they don't scale with s in the same way).

    Returns
    -------
    distances : np.ndarray   genomic distances in bp
    ps_values : np.ndarray   mean contact probability at each distance

    Physical interpretation
    -----------------------
    For an ideal Rouse chain:    P(s) ~ s^{-1.5}
    For interphase chromatin:    P(s) ~ s^{-1.0}  (compact globule regime)
    For mitotic chromosomes:     P(s) ~ s^{-0.5}  (very compact)

    Calibration target: k_angle should be tuned until the slope of
    log P(s) vs log s matches the experimental Hi-C P(s) between 10 kb and 1 Mb.
    """
    # Build per-chromosome bin ranges
    chrom_ranges: list[tuple[int, int]] = []
    offset = 0
    for chrom_idx in range(N_CHROMOSOMES):
        n = chrom_n_beads(chrom_idx, bin_size)
        chrom_ranges.append((offset, offset + n))
        offset += n

    ps_accum: dict[int, list[float]] = defaultdict(list)

    for start, end in chrom_ranges:
        block = hic[start:end, start:end]
        n     = end - start
        for i in range(n):
            for j in range(i + 1, n):
                s_bins = j - i
                s_bp   = s_bins * bin_size
                ps_accum[s_bp].append(block[i, j])

    distances = np.array(sorted(ps_accum.keys()), dtype=np.float64)
    ps_values = np.array([np.mean(ps_accum[d]) for d in distances], dtype=np.float64)

    return distances, ps_values


# ──────────────────────────────────────────────────────────────────────────────
# 4. Comparison metrics
# ──────────────────────────────────────────────────────────────────────────────

def pearson_log(sim: np.ndarray, exp: np.ndarray, eps: float = 1e-10) -> float:
    """
    Pearson correlation between simulated and experimental Hi-C in log space.

    Log space is used because Hi-C contact frequencies span several orders of
    magnitude and log-normalisation makes them more Gaussian.
    This is the standard metric in the chromatin polymer calibration literature
    (Tjong et al. 2012, Arbona et al. 2017).

    Returns r ∈ [-1, 1]. Target for good calibration: r > 0.7.
    """
    from scipy.stats import pearsonr
    mask = (sim > 0) & (exp > 0)
    if mask.sum() < 100:
        warnings.warn("Very few non-zero entries for Pearson correlation.")
        return 0.0
    r, _ = pearsonr(np.log(sim[mask] + eps), np.log(exp[mask] + eps))
    return float(r)


def ps_slope(distances: np.ndarray, ps_values: np.ndarray,
             s_min: float = 1e4, s_max: float = 1e6) -> float:
    """
    Fit the power-law slope α of P(s) ~ s^{-α} in the range [s_min, s_max].

    Used as a scalar calibration target for k_angle.
    """
    mask = (distances >= s_min) & (distances <= s_max) & (ps_values > 0)
    if mask.sum() < 3:
        return np.nan
    log_s  = np.log(distances[mask])
    log_ps = np.log(ps_values[mask])
    slope, _ = np.polyfit(log_s, log_ps, 1)
    return float(-slope)  # return positive α


# ──────────────────────────────────────────────────────────────────────────────
# 5. Output for Genomatch
# ──────────────────────────────────────────────────────────────────────────────

def save_ensemble(maps: np.ndarray, path: str):
    """
    Save the ensemble of individual Hi-C maps to a .npy file.

    Format: np.ndarray (N_cells, N_bins, N_bins), float32 or bool

    Usage in Genomatch
    ------------------
    hic_ensemble = np.load("hic_ensemble.npy")
    cell_hic = hic_ensemble[rng.integers(0, len(hic_ensemble))]
    # Each simulation run draws a different cell configuration.
    """
    np.save(path, maps.astype(np.float32))
    print(f"Saved {len(maps)} Hi-C maps → {path}")
    print(f"  Shape: {maps.shape}  |  Size: {maps.nbytes / 1e6:.1f} MB")


def load_ensemble(path: str) -> np.ndarray:
    """Load a previously saved ensemble of Hi-C maps."""
    return np.load(path)
