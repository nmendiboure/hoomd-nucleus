"""
Synthetic Hi-C generation from one or many HOOMD/GSD trajectories.

The pipeline is intentionally linear:

    1. Accumulate per-frame contact contributions at the native resolution.
    2. Rebin the count matrix to every requested resolution.
    3. Write all resolutions (native + rebins) into a single contacts.mcool.
    4. For each resolution, read the matrix back from the .mcool and
       produce the heatmap, the bins.tsv and (optionally) the P(s) plot.

The .mcool is therefore the canonical source of every numerical array;
heatmaps and P(s) curves are *views* of it. There is no in-RAM source of
truth that disagrees with what is on disk.

Two contact kernels are available, selected via `gaussian_sigma`:

    Binary (default, gaussian_sigma=None or <=0):
        K(d) = 1   for d <= contact_radius
             = 0   otherwise
        Each frame contributes 0 or 1 per pair; the accumulated matrix is
        the integer count of frames in which beads i and j were within
        `contact_radius` of each other.

    Gaussian (gaussian_sigma > 0):
        K(d) = exp(-d^2 / (2 sigma^2))   for d <= contact_radius
             = 0                         otherwise
        Each frame contributes a continuous weight in (0, 1] per pair,
        which densifies single-replicate maps and is closer to the
        finite resolution of an experimental cross-link.

Only genomic chromatin beads contribute (SPB excluded via n_chrom).
"""

from __future__ import annotations

import glob
import json
import math
import os
import time
from typing import Iterable

import gsd.hoomd
import matplotlib.pyplot as plt

from nucleus._style import apply_style, MAP_FIGSIZE, PS_FIGSIZE
import numpy as np

import nucleus.genome as gn
import nucleus.protocol as protocol

try:
    from scipy.spatial import cKDTree
    _HAS_SCIPY = True
except Exception:  # pragma: no cover - depends on the user's environment
    cKDTree = None
    _HAS_SCIPY = False

try:
    from scipy import sparse as _scipy_sparse
    _HAS_SCIPY_SPARSE = True
except Exception:  # pragma: no cover
    _scipy_sparse = None
    _HAS_SCIPY_SPARSE = False

try:
    import cooler as _cooler
    _HAS_COOLER = True
except Exception:  # pragma: no cover
    _cooler = None
    _HAS_COOLER = False

try:
    import pandas as _pd
    _HAS_PANDAS = True
except Exception:  # pragma: no cover
    _pd = None
    _HAS_PANDAS = False


_CHR_NAMES = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII",
    "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI",
]

_COMMON_BIN_SIZES = [500, 1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000, 100000]
_VALID_ALGORITHMS = {"auto", "sparse", "dense"}


# ---------------------------------------------------------------------------
# Validation / IO helpers
# ---------------------------------------------------------------------------

def _normalise_optional_int(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return None
    return int(value)


def _normalise_optional_sigma(value):
    """Return a positive float or None (binary kernel) for gaussian_sigma."""
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return None
    sigma = float(value)
    if sigma <= 0.0:
        return None
    return sigma


def _validate_contact_options(
    contact_radius: float,
    frame_start: int,
    frame_stop,
    frame_stride: int,
    ignore_neighbors: int,
    normalize: str,
    block_size: int,
    algorithm: str,
    max_frames_per_trajectory,
):
    normalize = str(normalize).lower()
    algorithm = str(algorithm).lower()

    if float(contact_radius) <= 0.0:
        raise ValueError("hic_contact_radius must be > 0")
    if int(frame_start) < 0:
        raise ValueError("hic_frame_start must be >= 0")
    if frame_stop is not None and int(frame_stop) <= int(frame_start):
        raise ValueError("hic_frame_stop must be null or > hic_frame_start")
    if int(frame_stride) <= 0:
        raise ValueError("hic_frame_stride must be > 0")
    if int(ignore_neighbors) < 0:
        raise ValueError("hic_ignore_neighbors must be >= 0")
    if normalize not in {"counts", "probability"}:
        raise ValueError("hic_normalize must be 'counts' or 'probability'")
    if int(block_size) <= 0:
        raise ValueError("hic_block_size must be > 0")
    if algorithm not in _VALID_ALGORITHMS:
        raise ValueError(f"hic_algorithm must be one of {sorted(_VALID_ALGORITHMS)}, got {algorithm!r}")
    if max_frames_per_trajectory is not None and int(max_frames_per_trajectory) <= 0:
        raise ValueError("hic_max_frames_per_trajectory must be null or > 0")

    return normalize, algorithm, _normalise_optional_int(max_frames_per_trajectory)


def _load_metadata(metadata_path: str, bin_size=None):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    meta = np.load(metadata_path, allow_pickle=False)

    if "n_chrom" in meta.files:
        n_chrom = int(meta["n_chrom"])
    elif "chr_id" in meta.files:
        n_chrom = int(len(meta["chr_id"]))
    else:
        raise ValueError("configuration.npz must contain n_chrom or chr_id")

    n_rdna_copies = int(meta["n_rdna_copies"]) if "n_rdna_copies" in meta.files else 0

    if "l_poly" not in meta.files:
        raise ValueError("configuration.npz must contain l_poly")
    l_poly = np.asarray(meta["l_poly"], dtype=np.int32)

    if "chr_id" in meta.files:
        chr_id = np.asarray(meta["chr_id"][:n_chrom], dtype=np.int32)
    else:
        chr_id = np.concatenate([np.full(int(n), c, dtype=np.int32) for c, n in enumerate(l_poly)])

    if "typeid" in meta.files:
        typeid = np.asarray(meta["typeid"][:n_chrom], dtype=np.int32)
    else:
        typeid = np.full(n_chrom, gn.BEAD_TYPES.index("dna"), dtype=np.int32)

    if "bead_to_matrix" in meta.files:
        bead_to_matrix = np.asarray(meta["bead_to_matrix"], dtype=np.int64)
    else:
        bead_to_matrix = None

    if bin_size is None:
        if "bin_size" in meta.files:
            bin_size = int(meta["bin_size"])
        else:
            bin_size = _infer_bin_size(l_poly)

    return {
        "n_chrom": n_chrom,
        "n_rdna_copies": n_rdna_copies,
        "l_poly": l_poly,
        "chr_id": chr_id,
        "typeid": typeid,
        "bead_to_matrix": bead_to_matrix,
        "bin_size": int(bin_size),
    }


def _infer_bin_size(l_poly: np.ndarray) -> int:
    l_poly = np.asarray(l_poly, dtype=int)
    for candidate in _COMMON_BIN_SIZES:
        expected = np.array([gn.chr_n_beads(c, candidate) for c in range(gn.N_CHR)], dtype=int)
        if np.array_equal(expected, l_poly):
            return int(candidate)
    raise ValueError(
        "configuration.npz does not contain bin_size and it could not be inferred from l_poly. "
        "Rebuild the configuration, or call the Hi-C code with bin_size=..."
    )


def _frame_indices(n_frames: int, start: int, stop, stride: int, max_frames=None) -> list[int]:
    stop = n_frames if stop is None else min(int(stop), n_frames)
    indices = list(range(int(start), stop, int(stride)))
    if not indices:
        raise ValueError(
            f"No trajectory frames selected: n_frames={n_frames}, start={start}, stop={stop}, stride={stride}"
        )

    max_frames = _normalise_optional_int(max_frames)
    if max_frames is not None and len(indices) > max_frames:
        pick = np.linspace(0, len(indices) - 1, int(max_frames), dtype=int)
        indices = [indices[int(i)] for i in pick]

    return indices


def _zero_polymer_neighbourhood(matrix: np.ndarray, l_poly: np.ndarray,
                                ignore_diagonal: bool, ignore_neighbors: int):
    offset = 0
    band = int(ignore_neighbors)
    for n_raw in l_poly:
        n = int(n_raw)
        block = matrix[offset:offset + n, offset:offset + n]
        if ignore_diagonal:
            np.fill_diagonal(block, 0)
        for d in range(1, band + 1):
            i = np.arange(0, n - d)
            block[i, i + d] = 0
            block[i + d, i] = 0
        offset += n


def _write_bins_tsv(path: str, chr_id: np.ndarray, typeid: np.ndarray, bin_size: int):
    local_seen = np.zeros(gn.N_CHR, dtype=np.int32)
    with open(path, "w") as f:
        f.write("bin_id\tchrom\tstart\tend\tbead_type\n")
        for g, c_raw in enumerate(chr_id):
            c = int(c_raw)
            local_idx = int(local_seen[c])
            local_seen[c] += 1
            start, end = gn.bead_bp_interval(local_idx, int(bin_size), gn.CHR_LENGTHS_BP[c])
            bead_type = gn.BEAD_TYPES[int(typeid[g])]
            f.write(f"{g}\tchr{_CHR_NAMES[c]}\t{start}\t{end}\t{bead_type}\n")


def _find_trajectory_files(sim_dir: str) -> list[str]:
    paths = sorted(glob.glob(os.path.join(sim_dir, "trajectory_*.gsd")))
    if not paths:
        legacy = os.path.join(sim_dir, "trajectory.gsd")
        if os.path.exists(legacy):
            paths = [legacy]
    if not paths:
        raise FileNotFoundError(f"No trajectory_*.gsd files found in {sim_dir}")
    return paths


# ---------------------------------------------------------------------------
# Contact computation
# ---------------------------------------------------------------------------

def _resolve_algorithm(algorithm: str) -> str:
    algorithm = str(algorithm).lower()
    if algorithm == "auto":
        return "sparse" if _HAS_SCIPY else "dense"
    if algorithm == "sparse" and not _HAS_SCIPY:
        raise RuntimeError(
            "hic_algorithm='sparse' requires scipy.spatial.cKDTree, but scipy is not available. "
            "Install scipy or use hic_algorithm='dense'."
        )
    return algorithm


def _query_pairs(tree, radius: float) -> np.ndarray:
    """Compatibility wrapper for scipy versions with/without output_type."""
    try:
        pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    except TypeError:  # older scipy
        pairs = np.asarray(list(tree.query_pairs(r=float(radius))), dtype=np.int64)
    if pairs.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64).reshape((-1, 2))


def _accumulate_frame_contacts_sparse(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_radius: float,
    gaussian_sigma: float | None = None,
    include_diagonal: bool = False,
    bead_to_matrix: np.ndarray | None = None,
):
    """Sparse contact accumulation using a spatial neighbour search.

    If `gaussian_sigma` is None, each pair (i, j) inside `contact_radius`
    contributes exactly +1 (binary kernel). Otherwise each pair contributes
    exp(-d^2 / (2 sigma^2)) (truncated Gaussian kernel).

    `bead_to_matrix` (optional) redirects each particle index in `pos` onto
    a row/column of `acc`. Used to fold off-chain rDNA copies onto the chr
    XII rDNA bins; pairs whose remapped indices coincide are treated as
    self-contacts and zeroed by `_zero_polymer_neighbourhood` later.
    """
    tree = cKDTree(pos)
    pairs = _query_pairs(tree, radius=float(contact_radius))

    if include_diagonal:
        if bead_to_matrix is None:
            idx = np.arange(pos.shape[0])
        else:
            idx = np.asarray(bead_to_matrix)
        np.add.at(acc, (idx, idx), 1.0)

    if len(pairs) == 0:
        return 0

    pi = pairs[:, 0]
    pj = pairs[:, 1]
    if bead_to_matrix is None:
        i, j = pi, pj
    else:
        i = bead_to_matrix[pi]
        j = bead_to_matrix[pj]
    if gaussian_sigma is None:
        np.add.at(acc, (i, j), 1.0)
        np.add.at(acc, (j, i), 1.0)
    else:
        diff = pos[pi] - pos[pj]
        d2 = np.einsum("ij,ij->i", diff, diff, optimize=True)
        values = np.exp(-d2 / (2.0 * float(gaussian_sigma) ** 2))
        np.add.at(acc, (i, j), values)
        np.add.at(acc, (j, i), values)
    return int(len(pairs))


def _accumulate_frame_contacts_dense(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_radius: float,
    block_size: int,
    gaussian_sigma: float | None = None,
    bead_to_matrix: np.ndarray | None = None,
):
    """Dense all-vs-all contact accumulation (compatibility fallback).

    If `gaussian_sigma` is None, a pair within `contact_radius` contributes
    +1 (binary kernel). Otherwise it contributes exp(-d^2 / (2 sigma^2))
    (truncated Gaussian kernel).

    `bead_to_matrix` (optional) maps each row of `pos` onto a row/column of
    `acc`. When the map is identity (the default), the block writes go
    directly into `acc[i0:i1, j0:j1]` (fast path). When a remap is in
    effect, blocks are scattered through np.add.at instead.
    """
    n = pos.shape[0]
    r2_cut = float(contact_radius) ** 2
    inv_two_sigma2 = (
        1.0 / (2.0 * float(gaussian_sigma) ** 2)
        if gaussian_sigma is not None
        else None
    )

    use_remap = bead_to_matrix is not None
    if use_remap:
        bead_to_matrix = np.asarray(bead_to_matrix, dtype=np.int64)

    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        pi = pos[i0:i1]
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            pj = pos[j0:j1]

            diff = pi[:, None, :] - pj[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff, optimize=True)

            if inv_two_sigma2 is None:
                values = (d2 <= r2_cut).astype(np.float64)
            else:
                values = np.exp(-d2 * inv_two_sigma2)
                values[d2 > r2_cut] = 0.0

            if not use_remap:
                if i0 == j0:
                    acc[i0:i1, j0:j1] += values
                else:
                    acc[i0:i1, j0:j1] += values
                    acc[j0:j1, i0:i1] += values.T
                continue

            # Remap path: scatter the block onto the (n_chrom, n_chrom)
            # genomic matrix.
            ii, jj = np.meshgrid(
                bead_to_matrix[i0:i1],
                bead_to_matrix[j0:j1],
                indexing="ij",
            )
            np.add.at(acc, (ii.ravel(), jj.ravel()), values.ravel())
            if i0 != j0:
                np.add.at(acc, (jj.ravel(), ii.ravel()), values.T.ravel())

    return n * (n + 1) // 2


def _accumulate_frame_contacts(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_radius: float,
    block_size: int,
    algorithm: str,
    include_diagonal: bool,
    gaussian_sigma: float | None = None,
    bead_to_matrix: np.ndarray | None = None,
):
    if algorithm == "sparse":
        return _accumulate_frame_contacts_sparse(
            acc=acc,
            pos=pos,
            contact_radius=contact_radius,
            gaussian_sigma=gaussian_sigma,
            include_diagonal=include_diagonal,
            bead_to_matrix=bead_to_matrix,
        )
    return _accumulate_frame_contacts_dense(
        acc=acc,
        pos=pos,
        contact_radius=contact_radius,
        block_size=block_size,
        gaussian_sigma=gaussian_sigma,
        bead_to_matrix=bead_to_matrix,
    )


# ---------------------------------------------------------------------------
# Rebinning
# ---------------------------------------------------------------------------

def _rebin_mapping(
    l_poly_native: np.ndarray,
    native_bin_bp: int,
    target_bin_bp: int,
    chr_lens_bp,
):
    """Build a per-native-bead -> target-bin mapping based on genomic coordinates.

    The target resolution defines bins
        [k * target_bin_bp, min((k+1) * target_bin_bp, chr_len_bp))
    for k = 0 .. ceil(chr_len_bp / target_bin_bp) - 1, exactly as cooler
    does on experimental Hi-C. Each native bead is assigned to the target
    bin containing its genomic center, so the function handles any
    target_bin_bp >= native_bin_bp regardless of whether it is an integer
    multiple of the native bin size.

    Returns
    -------
    mapping : (n_native,) int64
        Global target-bin index for each native bead.
    new_l_poly : (n_chroms,) int32
        Number of target bins per chromosome.
    """
    if int(target_bin_bp) <= 0 or int(native_bin_bp) <= 0:
        raise ValueError("bin sizes must be > 0")

    l_poly_native = np.asarray(l_poly_native, dtype=np.int64)
    chr_lens_bp = np.asarray(chr_lens_bp, dtype=np.int64)
    if chr_lens_bp.shape[0] != l_poly_native.shape[0]:
        raise ValueError(
            f"chr_lens_bp has {chr_lens_bp.shape[0]} chromosomes but l_poly has "
            f"{l_poly_native.shape[0]}"
        )

    new_l_poly = np.maximum(
        1,
        np.ceil(chr_lens_bp.astype(np.float64) / float(target_bin_bp)).astype(np.int64),
    ).astype(np.int32)

    n_old = int(l_poly_native.sum())
    mapping = np.empty(n_old, dtype=np.int64)

    half_native = 0.5 * float(native_bin_bp)
    inv_target = 1.0 / float(target_bin_bp)
    old_off = 0
    new_off = 0
    for c, n_native_raw in enumerate(l_poly_native.tolist()):
        n_native = int(n_native_raw)
        n_new = int(new_l_poly[c])
        if n_native > 0:
            i = np.arange(n_native, dtype=np.int64)
            centers_bp = i.astype(np.float64) * float(native_bin_bp) + half_native
            target_local = np.floor(centers_bp * inv_target).astype(np.int64)
            np.clip(target_local, 0, n_new - 1, out=target_local)
            mapping[old_off:old_off + n_native] = target_local + new_off
        old_off += n_native
        new_off += n_new

    return mapping, new_l_poly


def _rebin_matrix(
    matrix: np.ndarray,
    l_poly_native: np.ndarray,
    native_bin_bp: int,
    target_bin_bp: int,
    chr_lens_bp,
):
    """Aggregate a native-resolution contact matrix to `target_bin_bp`.

    The mapping is built from genomic coordinates (see `_rebin_mapping`),
    so a non-integer ratio like 5 kb on a 2 kb native is handled exactly
    the same way as cooler would rebin an experimental matrix: the native
    bead whose center falls inside [k*target, (k+1)*target) lands in
    target bin k. Native beads near a target-bin boundary go to a single
    target bin (no fractional splitting).
    """
    if int(target_bin_bp) == int(native_bin_bp):
        return (
            np.asarray(matrix).copy(),
            np.asarray(l_poly_native, dtype=np.int32).copy(),
        )

    mapping, new_l_poly = _rebin_mapping(
        l_poly_native, int(native_bin_bp), int(target_bin_bp), chr_lens_bp,
    )
    n_old = int(matrix.shape[0])
    n_new = int(new_l_poly.sum())
    if n_old != mapping.size:
        raise ValueError(
            f"matrix size {n_old} does not match l_poly sum {mapping.size}"
        )

    if _HAS_SCIPY_SPARSE:
        ind = _scipy_sparse.csr_matrix(
            (np.ones(n_old, dtype=np.float64), (np.arange(n_old), mapping)),
            shape=(n_old, n_new),
        )
        product = ind.T @ _scipy_sparse.csr_matrix(matrix.astype(np.float64, copy=False)) @ ind
        new_matrix = np.asarray(product.todense(), dtype=matrix.dtype)
    else:
        row_agg = np.zeros((n_new, n_old), dtype=np.float64)
        np.add.at(row_agg, mapping, matrix.astype(np.float64, copy=False))
        col_agg_T = np.zeros((n_new, n_new), dtype=np.float64)
        np.add.at(col_agg_T, mapping, row_agg.T)
        new_matrix = np.asarray(col_agg_T.T, dtype=matrix.dtype)

    return new_matrix, new_l_poly


def _rebin_chr_id(chr_id: np.ndarray, mapping: np.ndarray, n_new: int) -> np.ndarray:
    out = np.full(n_new, -1, dtype=np.int32)
    for old_idx, new_idx in enumerate(mapping):
        if out[int(new_idx)] < 0:
            out[int(new_idx)] = int(chr_id[old_idx])
    return out


def _rebin_typeid(typeid: np.ndarray, mapping: np.ndarray, n_new: int) -> np.ndarray:
    n_types = int(typeid.max()) + 1 if typeid.size else 1
    counts = np.zeros((n_new, n_types), dtype=np.int32)
    for old_idx, new_idx in enumerate(mapping):
        counts[int(new_idx), int(typeid[old_idx])] += 1
    return counts.argmax(axis=1).astype(np.int32)


def _build_resolution_dicts(
    contact_sum_native: np.ndarray,
    l_poly: np.ndarray,
    chr_id: np.ndarray,
    typeid: np.ndarray,
    bin_size: int,
    rebin_targets: list[int],
):
    """Return per-resolution dicts of (counts, l_poly, chr_id, typeid).

    The native resolution is always present. Each rebin target must be
    strictly greater than the native bin_size; smaller-or-equal targets are
    skipped with a warning (the native resolution is finer than the
    requested target, so rebinning would lose information or be a no-op).
    Target sizes do not have to be integer multiples of the native bin size:
    native beads are folded onto target bins via their genomic center
    (cooler convention), so e.g. 5 kb on a 2 kb native is well-defined.
    """
    bin_size = int(bin_size)
    l_poly = np.asarray(l_poly, dtype=np.int64)
    chr_lens_bp = np.asarray(
        [int(gn.CHR_LENGTHS_BP[c]) for c in range(int(l_poly.shape[0]))],
        dtype=np.int64,
    )

    accepted_targets: list[int] = []
    for raw in rebin_targets:
        target = int(raw)
        if target <= bin_size:
            print(
                f"[hic] WARNING: hic_rebin entry {target} <= bin_size {bin_size}; "
                f"ignored (rebin target must be strictly coarser than the native "
                f"resolution)."
            )
            continue
        accepted_targets.append(target)

    resolutions = sorted({bin_size, *accepted_targets})

    counts_by_res: dict[int, np.ndarray] = {bin_size: np.asarray(contact_sum_native)}
    l_poly_by_res: dict[int, np.ndarray] = {bin_size: np.asarray(l_poly, dtype=np.int32)}
    chr_id_by_res: dict[int, np.ndarray] = {bin_size: np.asarray(chr_id, dtype=np.int32)}
    typeid_by_res: dict[int, np.ndarray] = {bin_size: np.asarray(typeid, dtype=np.int32)}

    for res in resolutions:
        if int(res) == bin_size:
            continue
        mapping, new_l_poly = _rebin_mapping(l_poly, bin_size, int(res), chr_lens_bp)
        new_counts, _ = _rebin_matrix(
            contact_sum_native, l_poly, bin_size, int(res), chr_lens_bp,
        )
        counts_by_res[int(res)] = new_counts
        l_poly_by_res[int(res)] = new_l_poly
        chr_id_by_res[int(res)] = _rebin_chr_id(chr_id, mapping, int(new_l_poly.sum()))
        typeid_by_res[int(res)] = _rebin_typeid(typeid, mapping, int(new_l_poly.sum()))

    return resolutions, counts_by_res, l_poly_by_res, chr_id_by_res, typeid_by_res


# ---------------------------------------------------------------------------
# Cooler I/O
# ---------------------------------------------------------------------------

def _build_bins_dataframe(l_poly: np.ndarray, bin_size: int):
    if not _HAS_PANDAS:
        raise RuntimeError("cooler export requires pandas (pip install pandas)")
    rows_chrom = []
    rows_start = []
    rows_end = []
    for c, n_raw in enumerate(np.asarray(l_poly, dtype=np.int64).tolist()):
        n = int(n_raw)
        chr_name = f"chr{_CHR_NAMES[c]}"
        chr_len = int(gn.CHR_LENGTHS_BP[c])
        for i in range(n):
            start = i * int(bin_size)
            end = min(start + int(bin_size), chr_len)
            rows_chrom.append(chr_name)
            rows_start.append(start)
            rows_end.append(end)
    return _pd.DataFrame({
        "chrom": rows_chrom,
        "start": np.asarray(rows_start, dtype=np.int64),
        "end": np.asarray(rows_end, dtype=np.int64),
    })


def _matrix_to_pixels_dataframe(matrix: np.ndarray):
    """Upper-triangle pixel table for cooler. Zero entries are dropped."""
    if not _HAS_PANDAS:
        raise RuntimeError("cooler export requires pandas (pip install pandas)")
    iu, ju = np.triu_indices_from(matrix, k=0)
    vals = np.asarray(matrix, dtype=np.float64)[iu, ju]
    nz = vals > 0.0
    return _pd.DataFrame({
        "bin1_id": iu[nz].astype(np.int64),
        "bin2_id": ju[nz].astype(np.int64),
        "count": vals[nz].astype(np.float64),
    })


def _export_mcool(
    counts_by_res: dict[int, np.ndarray],
    l_poly_by_res: dict[int, np.ndarray],
    out_path: str,
):
    """Write each resolution as a cooler under resolutions/<res>.

    The pixel `count` column is stored as float64. At the native resolution
    the values are integer frame-counts (binary contacts summed over frames);
    at coarser resolutions they remain integer-valued sums of those counts.
    """
    if not _HAS_COOLER:
        raise RuntimeError(
            "hic_export_cooler=true requires the 'cooler' package "
            "(pip install cooler)"
        )
    if not _HAS_PANDAS:
        raise RuntimeError("cooler export requires pandas (pip install pandas)")

    if os.path.exists(out_path):
        os.remove(out_path)

    written = []
    for i, res in enumerate(sorted(counts_by_res.keys())):
        bins = _build_bins_dataframe(l_poly_by_res[res], int(res))
        pixels = _matrix_to_pixels_dataframe(counts_by_res[res])
        uri = f"{out_path}::resolutions/{int(res)}"
        _cooler.create_cooler(
            uri,
            bins=bins,
            pixels=pixels,
            dtypes={"count": "float64"},
            ordered=True,
            assembly="sacCer3",
            mode="w" if i == 0 else "a",
        )
        written.append((int(res), uri))
    return written


def _load_counts_from_mcool(mcool_path: str, resolution: int, *, balanced: bool = False):
    """Read a dense symmetric matrix and the l_poly back from a cooler.

    Returns (matrix_float64, l_poly_int32). When `balanced` is False the
    values are the raw counts written by `_export_mcool`. When `balanced`
    is True the values are `weight[i] * weight[j] * count[i,j]`, with bad
    bins propagating as NaN; `_balance_mcool_resolution` must have been
    called first to populate the `weight` column.
    """
    if not _HAS_COOLER:
        raise RuntimeError("reading from a .mcool requires the 'cooler' package")
    uri = f"{mcool_path}::resolutions/{int(resolution)}"
    c = _cooler.Cooler(uri)
    matrix = np.asarray(c.matrix(balance=bool(balanced), sparse=False)[:], dtype=np.float64)
    bins = c.bins()[:]
    # bins.chrom can be a categorical; group by chromosome to recover l_poly.
    chrom = np.asarray(bins["chrom"].astype(str))
    _, first_index, counts = np.unique(chrom, return_index=True, return_counts=True)
    order = np.argsort(first_index)
    l_poly = counts[order].astype(np.int32)
    return matrix, l_poly


def _balance_mcool_resolution(
    mcool_path: str,
    resolution: int,
    *,
    mad_max: int = 5,
    min_nnz: int = 10,
    ignore_diags: int = 2,
    tol: float = 1.0e-5,
    max_iters: int = 200,
    cis_only: bool = False,
) -> dict:
    """Run cooler ICE balancing on one resolution of an mcool, in place.

    Stores the per-bin `weight` column inside the cooler so that subsequent
    `cooler.matrix(balance=True)` returns the bias-corrected matrix and bad
    bins (low coverage / mad-max outliers, e.g. rDNA) appear as NaN.

    Returns a small stats dict with the diagnostic information from
    `cooler.balance_cooler` (converged, iterations, scale, ...).
    """
    if not _HAS_COOLER:
        raise RuntimeError("balancing requires the 'cooler' package (pip install cooler)")
    uri = f"{mcool_path}::resolutions/{int(resolution)}"
    clr = _cooler.Cooler(uri)
    weights, stats = _cooler.balance_cooler(
        clr,
        cis_only=bool(cis_only),
        ignore_diags=int(ignore_diags),
        mad_max=int(mad_max),
        min_nnz=int(min_nnz),
        tol=float(tol),
        max_iters=int(max_iters),
        rescale_marginals=True,
        store=True,
        store_name="weight",
    )
    return {
        "uri": uri,
        "n_bins": int(weights.size),
        "n_bad_bins": int(np.isnan(weights).sum()),
        "converged": bool(stats.get("converged", False)),
        "iterations": int(stats.get("iternum", -1)),
        "scale": float(stats.get("scale", float("nan"))),
        "var": float(stats.get("var", float("nan"))),
    }


# ---------------------------------------------------------------------------
# P(s)
# ---------------------------------------------------------------------------

def _compute_ps(matrix: np.ndarray, l_poly: np.ndarray, bin_size: int):
    """Mean intra-chromosomal contact value vs. genomic separation.

    NaN cells (bad bins from ICE balancing) are excluded both from the
    numerator (nansum) and the denominator (count of finite cells), so the
    function is safe on both raw and balanced matrices.
    """
    M = np.asarray(matrix, dtype=np.float64)
    l_poly = np.asarray(l_poly, dtype=np.int64)
    if int(l_poly.sum()) != M.shape[0]:
        raise ValueError("matrix size and l_poly sum disagree in P(s)")

    max_n = int(l_poly.max()) if l_poly.size else 0
    counts = np.zeros(max_n, dtype=np.float64)
    pairs = np.zeros(max_n, dtype=np.int64)

    offset = 0
    for n_raw in l_poly.tolist():
        n = int(n_raw)
        block = M[offset:offset + n, offset:offset + n]
        for s in range(0, n):
            diag = np.diagonal(block, offset=s)
            finite = np.isfinite(diag)
            counts[s] += float(np.nansum(diag))
            pairs[s] += int(finite.sum())
        offset += n

    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(pairs > 0, counts / np.maximum(pairs, 1), np.nan)
    s_bp = np.arange(max_n, dtype=np.int64) * int(bin_size)
    return s_bp, P, pairs


def _plot_ps(
    s_bp: np.ndarray,
    P: np.ndarray,
    out_prefix: str,
    *,
    bin_size: int,
    n_trajectories: int,
    n_frames: int,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = 300,
) -> list[str]:
    apply_style()
    fig, ax = plt.subplots(figsize=PS_FIGSIZE, constrained_layout=True)
    s_kb = np.asarray(s_bp, dtype=np.float64) / 1000.0
    mask = (s_kb > 0) & np.isfinite(P) & (P > 0)
    if mask.any():
        ax.loglog(s_kb[mask], P[mask], lw=1.4, color="#b35c00")
    ax.set_xlabel("Genomic separation s (kb)")
    ax.set_ylabel("Mean contact value P(s)")
    ax.set_title(
        f"P(s) | {n_trajectories} trajectories | {n_frames} frames | {bin_size} bp/bead"
    )
    ax.grid(True, which="both", alpha=0.3)

    paths = []
    for fmt in formats:
        fmt_clean = str(fmt).lower().lstrip(".")
        path = f"{out_prefix}.{fmt_clean}"
        fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Observed / expected (per-chromosome diagonal-decay normalization)
# ---------------------------------------------------------------------------

def _compute_oe(matrix: np.ndarray, l_poly: np.ndarray) -> np.ndarray:
    """Return the observed/expected matrix.

    Convention:
      - Intra-chromosomal blocks: each diagonal of separation s is divided
        by the mean of its non-zero entries. Cells that are zero on input
        (e.g. masked by `_zero_polymer_neighbourhood`) are ignored when
        computing the expected, and the corresponding O/E entries are NaN.
      - Inter-chromosomal blocks: each (chr_a, chr_b) block is divided by
        the mean of its non-zero entries.
      - Bins where expected==0 (entirely masked or empty) become NaN.
      - NaN entries (ICE bad bins in a balanced input) are excluded from
        every expected and stay NaN in the output.

    The returned matrix is a *ratio*. Plotting code is responsible for
    taking log2 if desired.
    """
    M = np.asarray(matrix, dtype=np.float64)
    l_poly = np.asarray(l_poly, dtype=np.int64)
    if int(l_poly.sum()) != M.shape[0]:
        raise ValueError("matrix size and l_poly sum disagree in O/E")

    out = np.full_like(M, np.nan)

    # ----- Intra-chromosomal: diagonal-by-diagonal -----
    offset = 0
    for n_raw in l_poly.tolist():
        n = int(n_raw)
        block = M[offset:offset + n, offset:offset + n]
        out_block = out[offset:offset + n, offset:offset + n]
        for s in range(n):
            diag_vals = np.diagonal(block, offset=s)
            # Balanced input carries NaN for ICE bad bins; they must not
            # enter the expected, or every diagonal/block touching a bad
            # bin becomes NaN and the O/E map renders empty.
            nz = np.isfinite(diag_vals) & (diag_vals != 0.0)
            if not nz.any():
                continue
            expected = float(diag_vals[nz].mean())
            if expected <= 0.0:
                continue
            ratio = diag_vals / expected
            i_arr = np.arange(n - s)
            out_block[i_arr, i_arr + s] = ratio
            if s > 0:
                out_block[i_arr + s, i_arr] = ratio
        offset += n

    # ----- Inter-chromosomal: one expected per (chr_a, chr_b) block -----
    starts = np.concatenate([[0], np.cumsum(l_poly)])
    n_chr = int(l_poly.size)
    for a in range(n_chr):
        for b in range(a + 1, n_chr):
            i0, i1 = int(starts[a]), int(starts[a + 1])
            j0, j1 = int(starts[b]), int(starts[b + 1])
            block = M[i0:i1, j0:j1]
            nz = np.isfinite(block) & (block != 0.0)
            if not nz.any():
                continue
            expected = float(block[nz].mean())
            if expected <= 0.0:
                continue
            ratio = block / expected
            out[i0:i1, j0:j1] = ratio
            out[j0:j1, i0:i1] = ratio.T

    return out


# ---------------------------------------------------------------------------
# Heatmap plotting
# ---------------------------------------------------------------------------

def _robust_display_transform(matrix: np.ndarray, normalize: str):
    M = np.asarray(matrix, dtype=float)
    M = np.where(np.isfinite(M), M, np.nan)
    pos = M[np.isfinite(M) & (M > 0)]

    if pos.size == 0:
        return M, 0.0, 1.0, "Contact value"

    q01 = float(np.quantile(pos, 0.01))
    q05 = float(np.quantile(pos, 0.05))
    q995 = float(np.quantile(pos, 0.995))
    ratio = q995 / max(q05, 1.0e-12)

    use_log = (str(normalize).lower() == "probability") or (ratio >= 20.0)
    if use_log:
        eps = max(q01 * 0.5, q995 * 1.0e-6, 1.0e-12)
        A = np.log10(np.maximum(M, 0.0) + eps)
        finite = A[np.isfinite(A)]
        vmin = float(np.quantile(finite, 0.01))
        vmax = float(np.quantile(finite, 0.995))
        label = "log10(contact probability + ε)" if str(normalize).lower() == "probability" else "log10(contact count + ε)"
    else:
        A = M
        finite = A[np.isfinite(A)]
        vmin = float(np.quantile(finite, 0.01))
        vmax = float(np.quantile(finite, 0.995))
        label = "Contact probability" if str(normalize).lower() == "probability" else "Contact count"

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        finite = A[np.isfinite(A)]
        if finite.size == 0:
            vmin, vmax = 0.0, 1.0
        else:
            vmin = float(np.nanmin(finite))
            vmax = float(np.nanmax(finite))
            if vmax <= vmin:
                vmax = vmin + 1.0

    return A, vmin, vmax, label


def plot_hic_map(
    matrix: np.ndarray,
    l_poly: np.ndarray,
    out_prefix: str,
    *,
    normalize: str,
    n_trajectories: int,
    n_frames: int,
    bin_size: int,
    dpi: int = 300,
    formats: Iterable[str] = ("png", "pdf"),
    title_suffix: str = "",
) -> list[str]:
    A, vmin, vmax, color_label = _robust_display_transform(matrix, normalize=normalize)

    bounds = np.concatenate([[0], np.cumsum(np.asarray(l_poly, dtype=int))])
    centers = 0.5 * (bounds[:-1] + bounds[1:])
    labels = _CHR_NAMES[:len(l_poly)]

    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_bad("white")

    apply_style()
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE, constrained_layout=True)
    im = ax.imshow(
        A,
        origin="upper",
        interpolation="nearest",
        rasterized=True,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
    )
    ax.grid(False)

    for b in bounds:
        ax.axhline(b - 0.5, linewidth=0.45, alpha=0.55, color="white")
        ax.axvline(b - 0.5, linewidth=0.45, alpha=0.55, color="white")

    ax.set_xticks(centers)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("Chromosome")
    title = (
        f"Synthetic Hi-C map | {n_trajectories} trajectories | "
        f"{n_frames} frames | {bin_size} bp/bead"
    )
    if title_suffix:
        title = f"{title}\n{title_suffix}"
    ax.set_title(title, pad=6)

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label(color_label)

    plot_paths = []
    for fmt in formats:
        fmt_clean = str(fmt).lower().lstrip(".")
        out_path = f"{out_prefix}.{fmt_clean}"
        fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")
        plot_paths.append(out_path)
    plt.close(fig)
    return plot_paths


def plot_hic_oe_map(
    matrix_oe: np.ndarray,
    l_poly: np.ndarray,
    out_prefix: str,
    *,
    n_trajectories: int,
    n_frames: int,
    bin_size: int,
    dpi: int = 300,
    formats: Iterable[str] = ("png", "pdf"),
    saturate_quantile: float = 0.99,
) -> list[str]:
    """Plot a divergent log2(observed/expected) heatmap.

    The vmin/vmax are chosen symmetrically around log2(1)=0 from the
    `saturate_quantile` of |log2(O/E)|, so red and blue cover the same
    dynamic range and the colorbar is centered on "expected".
    """
    M = np.asarray(matrix_oe, dtype=np.float64)
    A = np.where(M > 0.0, np.log2(np.maximum(M, 1.0e-12)), np.nan)

    finite = A[np.isfinite(A)]
    if finite.size:
        vlim = float(np.quantile(np.abs(finite), float(saturate_quantile)))
        if not np.isfinite(vlim) or vlim <= 0.0:
            vlim = 1.0
    else:
        vlim = 1.0
    vmin, vmax = -vlim, +vlim

    bounds = np.concatenate([[0], np.cumsum(np.asarray(l_poly, dtype=int))])
    centers = 0.5 * (bounds[:-1] + bounds[1:])
    labels = _CHR_NAMES[:len(l_poly)]

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    apply_style()
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE, constrained_layout=True)
    im = ax.imshow(
        A,
        origin="upper",
        interpolation="nearest",
        rasterized=True,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
    )
    ax.grid(False)

    for b in bounds:
        ax.axhline(b - 0.5, linewidth=0.45, alpha=0.55, color="black")
        ax.axvline(b - 0.5, linewidth=0.45, alpha=0.55, color="black")

    ax.set_xticks(centers)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("Chromosome")
    ax.set_title(
        f"Synthetic Hi-C O/E (log2) | {n_trajectories} trajectories | "
        f"{n_frames} frames | {bin_size} bp/bead",
        pad=6,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("log2(observed / expected)")

    plot_paths = []
    for fmt in formats:
        fmt_clean = str(fmt).lower().lstrip(".")
        out_path = f"{out_prefix}.{fmt_clean}"
        fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")
        plot_paths.append(out_path)
    plt.close(fig)
    return plot_paths


def _resolution_label(bin_size: int) -> str:
    bs = int(bin_size)
    if bs >= 1_000_000 and bs % 1_000_000 == 0:
        return f"{bs // 1_000_000}mb"
    if bs >= 1000 and bs % 1000 == 0:
        return f"{bs // 1000}kb"
    return f"{bs}bp"


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

_README_TEMPLATE = """\
# Synthetic Hi-C output ({prefix})

Generated by nucleus.hic from {n_trajectories} trajectory file(s),
{n_frames} aggregated frames, native bin size = {native_bp} bp ({native_label}).

Layout (flat — every artefact lives directly in this directory)
---------------------------------------------------------------
  metadata.json          full configuration + run info (paths, frame indices,
                         contact-kernel parameters, ...)
  README.txt             this file

  contacts.mcool         multi-resolution cooler with the binary contact
                         counts under resolutions/<res>, native polymer mask
                         applied. Canonical source of every contact matrix:
                         heatmaps, O/E and P(s) plots are read back from
                         here, never from in-memory copies. When
                         hic_balance_enable=true a per-bin `weight` column
                         is added to each resolution by cooler.balance_cooler
                         so that downstream tools can read the balanced
                         matrix directly (cooler.matrix(balance=True)).

  map_<res>_bins.tsv     genomic interval covered by each bin at <res>

  map_<res>_raw.png /    raw chromosome-annotated heatmap at <res>
  .pdf                   (when hic_plot_enable = true). Counts (or
                         counts/n_frames if normalize=probability),
                         polymer mask re-applied at <res> before plotting.

  map_<res>_balanced     ICE-balanced heatmap at <res> (when
  .png / .pdf            hic_balance_enable = true and an mcool was
                         written). Bins flagged as bad by mad_max /
                         min_nnz appear as NaN -> white (matches the
                         experimental convention where unmappable bins
                         are masked, e.g. the rDNA repeats on chr XII).

                         The polymer mask (hic_ignore_neighbors) is
                         re-applied at <res> before plotting so the
                         diagonal does not crush
                         the dynamic range at coarse bin sizes.

  map_<res>_oe.png /     log2(observed/expected) heatmap at <res>, divergent
  .pdf                   colormap centered on 0. Intra-chrom: each diagonal
                         normalised by its mean; inter-chrom: per-block
                         mean. Highlights centromere clusters, telomere
                         clusters and rDNA-mediated structure.
                         (when hic_plot_oe = true)

  ps_<res>.png / .pdf    contact probability P(s) at <res>, log-log
                         (when hic_compute_ps = true)

Resolutions in this run: {resolutions}
Rebinning targets requested via hic_rebin: {rebin_targets}
"""


def _write_readme(
    hic_dir: str,
    *,
    prefix: str,
    native_bp: int,
    resolutions: list,
    rebin_targets: list,
    n_trajectories: int,
    n_frames: int,
):
    txt = _README_TEMPLATE.format(
        prefix=prefix,
        n_trajectories=int(n_trajectories),
        n_frames=int(n_frames),
        native_bp=int(native_bp),
        native_label=_resolution_label(int(native_bp)),
        resolutions=[int(r) for r in resolutions],
        rebin_targets=[int(r) for r in rebin_targets],
    )
    path = os.path.join(hic_dir, "README.txt")
    with open(path, "w") as f:
        f.write(txt)
    return path


# ---------------------------------------------------------------------------
# Per-resolution rendering
# ---------------------------------------------------------------------------

def _render_resolution(
    *,
    counts: np.ndarray,
    l_poly: np.ndarray,
    chr_id: np.ndarray,
    typeid: np.ndarray,
    bin_size: int,
    hic_dir: str,
    ignore_diagonal: bool,
    ignore_neighbors: int,
    normalize: str,
    n_trajectories: int,
    n_frames: int,
    plot_enable: bool,
    plot_oe: bool,
    compute_ps: bool,
    plot_dpi: int,
    plot_formats: Iterable[str],
    counts_balanced: np.ndarray | None = None,
    balance_stats: dict | None = None,
) -> dict:
    """Render every artefact for a single resolution.

    Steps, in order:
      1. Apply the polymer-neighbour mask **at this resolution**, on a
         working copy. The mcool / source counts are not modified.
      2. Convert to display values (probability = counts / n_frames).
      3. Write `map_<res>_bins.tsv`.
      4. Plot the raw heatmap (`map_<res>_raw`).
      5. If `counts_balanced` is provided, plot the balanced heatmap
         (`map_<res>_balanced`); bad bins (NaN) render as white.
      6. Optionally plot the log2(observed/expected) heatmap (built from
         the balanced matrix when available, otherwise from the raw one).
      7. Optionally compute and plot P(s) on the raw matrix.

    The per-resolution mask is what removes the visual diagonal dominance:
    at coarse resolutions the within-bin and ±1-bin contacts are still
    short-range polymer signal even after the native mask, so they must
    be re-zeroed once the matrix has been rebinned.
    """
    suffix = _resolution_label(int(bin_size))

    counts_masked = np.asarray(counts, dtype=np.float64).copy()
    _zero_polymer_neighbourhood(
        matrix=counts_masked,
        l_poly=l_poly,
        ignore_diagonal=bool(ignore_diagonal),
        ignore_neighbors=int(ignore_neighbors),
    )

    if str(normalize).lower() == "probability":
        display_matrix = counts_masked / max(int(n_frames), 1)
    else:
        display_matrix = counts_masked

    display_balanced: np.ndarray | None = None
    if counts_balanced is not None:
        bal = np.asarray(counts_balanced, dtype=np.float64).copy()
        # Same polymer-neighbour mask as the raw matrix. The mask zeros
        # cells; NaNs (bad bins) are left untouched and will render white.
        _zero_polymer_neighbourhood(
            matrix=bal,
            l_poly=l_poly,
            ignore_diagonal=bool(ignore_diagonal),
            ignore_neighbors=int(ignore_neighbors),
        )
        # ICE balancing (cooler.balance_cooler with rescale_marginals=True)
        # already produces probability-like values whose row marginals are
        # ~1, so dividing by n_frames here would double-normalise and push
        # the dynamic range ~log10(n_frames) below the experimental scale.
        display_balanced = bal

    bins_path = os.path.join(hic_dir, f"map_{suffix}_bins.tsv")
    _write_bins_tsv(bins_path, chr_id=chr_id, typeid=typeid, bin_size=int(bin_size))

    raw_plot_paths: list[str] = []
    balanced_plot_paths: list[str] = []
    if plot_enable:
        raw_plot_paths = plot_hic_map(
            matrix=display_matrix,
            l_poly=l_poly,
            out_prefix=os.path.join(hic_dir, f"map_{suffix}_raw"),
            normalize=normalize,
            n_trajectories=int(n_trajectories),
            n_frames=int(n_frames),
            bin_size=int(bin_size),
            dpi=int(plot_dpi),
            formats=plot_formats,
            title_suffix="raw counts",
        )

        if display_balanced is not None:
            n_bad = (
                int(balance_stats.get("n_bad_bins", -1))
                if balance_stats is not None else -1
            )
            converged = (
                bool(balance_stats.get("converged", False))
                if balance_stats is not None else False
            )
            bal_suffix = "ICE-balanced (cooler)"
            if balance_stats is not None:
                bal_suffix = (
                    f"ICE-balanced (cooler) | {n_bad} bad bins | "
                    f"converged={converged}"
                )
            balanced_plot_paths = plot_hic_map(
                matrix=display_balanced,
                l_poly=l_poly,
                out_prefix=os.path.join(hic_dir, f"map_{suffix}_balanced"),
                normalize=normalize,
                n_trajectories=int(n_trajectories),
                n_frames=int(n_frames),
                bin_size=int(bin_size),
                dpi=int(plot_dpi),
                formats=plot_formats,
                title_suffix=bal_suffix,
            )

    oe_plot_paths: list[str] = []
    if plot_enable and plot_oe:
        # Prefer the balanced matrix as the basis for O/E so that hot
        # pathological rows (rDNA bins on chr XII) do not bias the
        # per-diagonal expectation.
        oe_basis = display_balanced if display_balanced is not None else display_matrix
        oe_matrix = _compute_oe(oe_basis, l_poly)
        oe_plot_paths = plot_hic_oe_map(
            matrix_oe=oe_matrix,
            l_poly=l_poly,
            out_prefix=os.path.join(hic_dir, f"map_{suffix}_oe"),
            n_trajectories=int(n_trajectories),
            n_frames=int(n_frames),
            bin_size=int(bin_size),
            dpi=int(plot_dpi),
            formats=plot_formats,
        )

    ps_plot_paths: list[str] = []
    n_separations = 0
    if compute_ps:
        # Prefer the balanced matrix when available: per-diagonal mean of
        # ICE-corrected contacts is the canonical P(s) used by experimental
        # cool files, and bias-corrects per-bin coverage. Fall back to the
        # raw normalised matrix otherwise.
        ps_basis = display_balanced if display_balanced is not None else display_matrix
        s_bp, P, pairs_per_s = _compute_ps(ps_basis, l_poly, int(bin_size))
        n_separations = int((pairs_per_s > 0).sum())
        if plot_enable:
            ps_plot_paths = _plot_ps(
                s_bp=s_bp,
                P=P,
                out_prefix=os.path.join(hic_dir, f"ps_{suffix}"),
                bin_size=int(bin_size),
                n_trajectories=int(n_trajectories),
                n_frames=int(n_frames),
                formats=plot_formats,
                dpi=int(plot_dpi),
            )

    return {
        "bins_path": os.path.abspath(bins_path),
        "plot_paths": [os.path.abspath(p) for p in raw_plot_paths],
        "balanced_plot_paths": [os.path.abspath(p) for p in balanced_plot_paths],
        "oe_plot_paths": [os.path.abspath(p) for p in oe_plot_paths],
        "ps_plot_paths": [os.path.abspath(p) for p in ps_plot_paths],
        "n_separations": int(n_separations),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_hic_map_from_trajectories(
    trajectory_paths: list[str],
    metadata_path: str,
    outdir: str,
    *,
    contact_radius: float = 2.5,
    gaussian_sigma=None,
    frame_start: int = 0,
    frame_stop=None,
    frame_stride: int = 1,
    ignore_diagonal: bool = True,
    ignore_neighbors: int = 1,
    normalize: str = "probability",
    output_prefix: str = "hic",
    block_size: int = 512,
    bin_size=None,
    plot_enable: bool = True,
    plot_dpi: int = 300,
    plot_formats: Iterable[str] = ("png", "pdf"),
    algorithm: str = "auto",
    max_frames_per_trajectory=None,
    rebin: Iterable[int] | None = None,
    export_cooler: bool = False,
    compute_ps: bool = False,
    plot_oe: bool = False,
    balance_enable: bool = False,
    balance_mad_max: int = 5,
    balance_min_nnz: int = 10,
    balance_ignore_diags: int = 2,
    balance_tol: float = 1.0e-5,
    balance_max_iters: int = 200,
    balance_cis_only: bool = False,
):
    """Build a synthetic Hi-C from one or more trajectories.

    Pipeline:
        1. accumulate per-frame contact contributions at the native resolution
        2. rebin to every requested resolution
        3. write contacts.mcool (all resolutions)
        4. for each resolution: load matrix from .mcool, write bins.tsv,
           plot heatmap, optionally compute and plot P(s)

    Step 4 falls back to the in-RAM matrix when export_cooler is False or
    when cooler/pandas are missing.

    `gaussian_sigma` selects the contact kernel: None (or <= 0) gives the
    binary 0/1 kernel; a positive value gives a truncated Gaussian
    exp(-d^2 / (2 sigma^2)) for d <= contact_radius.
    """
    if not trajectory_paths:
        raise ValueError("trajectory_paths is empty")

    frame_stop = _normalise_optional_int(frame_stop)
    gaussian_sigma = _normalise_optional_sigma(gaussian_sigma)
    normalize, algorithm, max_frames_per_trajectory = _validate_contact_options(
        contact_radius=float(contact_radius),
        frame_start=int(frame_start),
        frame_stop=frame_stop,
        frame_stride=int(frame_stride),
        ignore_neighbors=int(ignore_neighbors),
        normalize=normalize,
        block_size=int(block_size),
        algorithm=algorithm,
        max_frames_per_trajectory=max_frames_per_trajectory,
    )
    algorithm_used = _resolve_algorithm(algorithm)

    os.makedirs(outdir, exist_ok=True)

    meta = _load_metadata(metadata_path, bin_size=bin_size)
    n_chrom = int(meta["n_chrom"])
    n_rdna_copies = int(meta.get("n_rdna_copies", 0) or 0)
    l_poly = np.asarray(meta["l_poly"], dtype=np.int32)
    chr_id = np.asarray(meta["chr_id"], dtype=np.int32)
    typeid = np.asarray(meta["typeid"], dtype=np.int32)
    bead_to_matrix = meta.get("bead_to_matrix")
    bin_size = int(meta["bin_size"])

    if int(l_poly.sum()) != n_chrom:
        raise ValueError(f"Inconsistent metadata: sum(l_poly)={int(l_poly.sum())}, n_chrom={n_chrom}")

    # Total number of chromatin beads to read from each frame: genomic
    # chain plus any off-chain rDNA copies. Off-chain copies live in
    # particle indices [n_chrom, n_chrom + n_rdna_copies); the
    # `bead_to_matrix` map redirects their contacts onto chr XII rDNA bins.
    n_total_chrom = int(n_chrom + n_rdna_copies)
    if bead_to_matrix is not None and bead_to_matrix.shape[0] != n_total_chrom:
        raise ValueError(
            f"bead_to_matrix has length {bead_to_matrix.shape[0]} but expected "
            f"n_chrom + n_rdna_copies = {n_total_chrom}"
        )

    rebin_targets = sorted({int(x) for x in (rebin or [])})
    hic_dir = os.path.join(outdir, str(output_prefix))
    os.makedirs(hic_dir, exist_ok=True)

    # ----- Phase 1: accumulate native-resolution contacts -------------------
    contact_sum = np.zeros((n_chrom, n_chrom), dtype=np.float64)
    total_frames = 0
    total_pairs = 0
    frames_per_trajectory: list[int] = []
    selected_frame_indices: list[list[int]] = []

    kernel_label = "binary" if gaussian_sigma is None else f"gaussian sigma_g={gaussian_sigma:g} sigma"
    print(
        f"[hic] building aggregated Hi-C ({kernel_label}) from "
        f"{len(trajectory_paths)} trajectory file(s), "
        f"n_chrom={n_chrom}, r_cut={float(contact_radius):g} sigma, "
        f"algorithm={algorithm_used}"
    )
    if algorithm == "auto" and algorithm_used == "dense":
        print("[hic] scipy not available -> falling back to dense all-vs-all distances")
    if max_frames_per_trajectory is not None:
        print(f"[hic] limiting to at most {int(max_frames_per_trajectory)} frame(s) per trajectory")

    t0_all = time.time()
    include_diagonal = not bool(ignore_diagonal)

    for traj_idx, trajectory_path in enumerate(trajectory_paths):
        if not os.path.exists(trajectory_path):
            raise FileNotFoundError(f"Missing trajectory file: {trajectory_path}")

        with gsd.hoomd.open(name=trajectory_path, mode="r") as traj:
            indices = _frame_indices(
                n_frames=len(traj),
                start=int(frame_start),
                stop=frame_stop,
                stride=int(frame_stride),
                max_frames=max_frames_per_trajectory,
            )
            frames_per_trajectory.append(len(indices))
            selected_frame_indices.append(indices)

            print(
                f"[hic] trajectory {traj_idx + 1}/{len(trajectory_paths)} -> "
                f"{os.path.basename(trajectory_path)} | {len(indices)} selected frame(s) / {len(traj)} total"
            )

            t0 = time.time()
            pairs_this_traj = 0
            for k, frame_idx in enumerate(indices, start=1):
                frame = traj[frame_idx]
                if frame.particles.N < n_total_chrom:
                    raise ValueError(
                        f"Frame {frame_idx} in {trajectory_path} has {frame.particles.N} particles, "
                        f"but metadata expects at least {n_total_chrom} chromatin beads "
                        f"(n_chrom={n_chrom} + n_rdna_copies={n_rdna_copies})"
                    )
                pos = np.asarray(frame.particles.position[:n_total_chrom], dtype=np.float32)
                n_pairs = _accumulate_frame_contacts(
                    acc=contact_sum,
                    pos=pos,
                    contact_radius=float(contact_radius),
                    block_size=int(block_size),
                    algorithm=algorithm_used,
                    include_diagonal=include_diagonal,
                    gaussian_sigma=gaussian_sigma,
                    bead_to_matrix=bead_to_matrix,
                )
                pairs_this_traj += int(n_pairs)

                if k % 50 == 0 or k == len(indices):
                    elapsed = time.time() - t0
                    fps = k / max(elapsed, 1.0e-12)
                    print(f"[hic]   frames {k:>5}/{len(indices)} | {fps:6.1f} frame/s", flush=True)

            total_pairs += pairs_this_traj
            total_frames += len(indices)

    _zero_polymer_neighbourhood(
        matrix=contact_sum,
        l_poly=l_poly,
        ignore_diagonal=bool(ignore_diagonal),
        ignore_neighbors=int(ignore_neighbors),
    )

    # ----- Phase 2: rebin to every requested resolution ---------------------
    resolutions, counts_by_res, l_poly_by_res, chr_id_by_res, typeid_by_res = _build_resolution_dicts(
        contact_sum_native=contact_sum,
        l_poly=l_poly,
        chr_id=chr_id,
        typeid=typeid,
        bin_size=int(bin_size),
        rebin_targets=rebin_targets,
    )

    # ----- Phase 3: write contacts.mcool (canonical store) ------------------
    mcool_path: str | None = None
    if bool(export_cooler):
        if not _HAS_COOLER:
            print("[hic] hic_export_cooler=true but the 'cooler' package is not "
                  "installed; skipping mcool export.")
        elif not _HAS_PANDAS:
            print("[hic] hic_export_cooler=true requires pandas; skipping mcool export.")
        else:
            mcool_path = os.path.join(hic_dir, "contacts.mcool")
            written = _export_mcool(
                counts_by_res=counts_by_res,
                l_poly_by_res=l_poly_by_res,
                out_path=mcool_path,
            )
            for res, _uri in written:
                print(f"[hic] wrote contacts.mcool::resolutions/{res}")

    # ----- Phase 3.5: ICE balancing (per resolution, in place in the mcool)
    # Bins flagged by the mad_max / min_nnz filters get NaN weights — this is
    # what removes the rDNA hot rows from the displayed map without any ad-hoc
    # masking, and it is what cooler users do on experimental Hi-C.
    balance_stats_by_res: dict[int, dict] = {}
    do_balance = bool(balance_enable) and (mcool_path is not None) and _HAS_COOLER
    if bool(balance_enable) and mcool_path is None:
        print("[hic] hic_balance_enable=true but no contacts.mcool was written; "
              "skipping balancing (require hic_export_cooler=true).")
    if bool(balance_enable) and not _HAS_COOLER:
        print("[hic] hic_balance_enable=true but the 'cooler' package is missing; "
              "skipping balancing.")
    if do_balance:
        for res in resolutions:
            stats = _balance_mcool_resolution(
                mcool_path,
                int(res),
                mad_max=int(balance_mad_max),
                min_nnz=int(balance_min_nnz),
                ignore_diags=int(balance_ignore_diags),
                tol=float(balance_tol),
                max_iters=int(balance_max_iters),
                cis_only=bool(balance_cis_only),
            )
            balance_stats_by_res[int(res)] = stats
            print(
                f"[hic] balance @ {int(res):>7} bp -> "
                f"converged={stats['converged']} iters={stats['iterations']} "
                f"bad_bins={stats['n_bad_bins']}/{stats['n_bins']}"
            )

    # ----- Phase 4: bins.tsv + heatmap (+ O/E + P(s)) per resolution --------
    # Source the count matrix from the .mcool when present so the on-disk
    # archive is the ground truth. Fall back to the in-RAM rebinned matrix
    # only when no .mcool was written. The polymer-neighbour mask is
    # re-applied per-resolution inside _render_resolution.
    map_outputs: list[dict] = []
    ps_outputs: list[dict] = []

    for res in resolutions:
        if mcool_path is not None:
            counts, l_poly_r = _load_counts_from_mcool(mcool_path, int(res))
            source = "mcool"
        else:
            counts = np.asarray(counts_by_res[int(res)], dtype=np.float64)
            l_poly_r = np.asarray(l_poly_by_res[int(res)], dtype=np.int32)
            source = "ram"

        chr_id_r = chr_id_by_res[int(res)]
        typeid_r = typeid_by_res[int(res)]

        counts_balanced = None
        balance_stats = None
        if do_balance and int(res) in balance_stats_by_res:
            counts_balanced, _ = _load_counts_from_mcool(
                mcool_path, int(res), balanced=True,
            )
            balance_stats = balance_stats_by_res[int(res)]

        rendered = _render_resolution(
            counts=counts,
            l_poly=l_poly_r,
            chr_id=chr_id_r,
            typeid=typeid_r,
            bin_size=int(res),
            hic_dir=hic_dir,
            ignore_diagonal=bool(ignore_diagonal),
            ignore_neighbors=int(ignore_neighbors),
            normalize=normalize,
            n_trajectories=len(trajectory_paths),
            n_frames=total_frames,
            plot_enable=bool(plot_enable),
            plot_oe=bool(plot_oe),
            compute_ps=bool(compute_ps),
            plot_dpi=int(plot_dpi),
            plot_formats=plot_formats,
            counts_balanced=counts_balanced,
            balance_stats=balance_stats,
        )

        tag = "native" if int(res) == int(bin_size) else "rebin"
        print(f"[hic] {tag:<6} @ {int(res):>7} bp <- {source} -> "
              f"{os.path.relpath(rendered['bins_path'], hic_dir)}")
        for p in rendered["plot_paths"]:
            print(f"[hic]   raw              ->  {os.path.relpath(p, hic_dir)}")
        for p in rendered["balanced_plot_paths"]:
            print(f"[hic]   balanced         ->  {os.path.relpath(p, hic_dir)}")
        for p in rendered["oe_plot_paths"]:
            print(f"[hic]   O/E              ->  {os.path.relpath(p, hic_dir)}")
        for p in rendered["ps_plot_paths"]:
            print(f"[hic]   P(s)             ->  {os.path.relpath(p, hic_dir)}")

        map_outputs.append({
            "bin_size": int(res),
            "kind": tag,
            "source": source,
            "bins_path": rendered["bins_path"],
            "plot_paths": rendered["plot_paths"],
            "balanced_plot_paths": rendered["balanced_plot_paths"],
            "oe_plot_paths": rendered["oe_plot_paths"],
            "balance_stats": balance_stats,
        })

        if bool(compute_ps):
            ps_outputs.append({
                "bin_size": int(res),
                "n_separations": rendered["n_separations"],
                "plot_paths": rendered["ps_plot_paths"],
            })

    # ----- Phase 5: README + metadata.json ----------------------------------
    _write_readme(
        hic_dir,
        prefix=str(output_prefix),
        native_bp=int(bin_size),
        resolutions=resolutions,
        rebin_targets=rebin_targets,
        n_trajectories=len(trajectory_paths),
        n_frames=total_frames,
    )
    json_path = os.path.join(hic_dir, "metadata.json")
    native_entry = next(m for m in map_outputs if m["bin_size"] == int(bin_size))

    info = {
        "trajectory_files": [os.path.abspath(p) for p in trajectory_paths],
        "metadata_path": os.path.abspath(metadata_path),
        "hic_dir": os.path.abspath(hic_dir),
        "native": native_entry,
        "map_outputs": map_outputs,
        "ps_outputs": ps_outputs,
        "mcool_path": os.path.abspath(mcool_path) if mcool_path else None,
        "n_chrom": n_chrom,
        "bin_size": bin_size,
        "resolutions_bp": resolutions,
        "rebin_targets_bp": rebin_targets,
        "n_frames": total_frames,
        "n_trajectories": len(trajectory_paths),
        "frames_per_trajectory": frames_per_trajectory,
        "selected_frame_indices": selected_frame_indices,
        "frame_start": int(frame_start),
        "frame_stop": frame_stop,
        "frame_stride": int(frame_stride),
        "max_frames_per_trajectory": max_frames_per_trajectory,
        "contact_radius": float(contact_radius),
        "contact_kernel": "binary" if gaussian_sigma is None else "gaussian",
        "gaussian_sigma": None if gaussian_sigma is None else float(gaussian_sigma),
        "ignore_diagonal": bool(ignore_diagonal),
        "ignore_neighbors": int(ignore_neighbors),
        "normalize": normalize,
        "block_size": int(block_size),
        "algorithm": algorithm_used,
        "total_neighbor_pairs_before_polymer_mask": int(total_pairs),
        "wall_time_seconds": float(time.time() - t0_all),
        "balance": {
            "enabled": bool(do_balance),
            "mad_max": int(balance_mad_max),
            "min_nnz": int(balance_min_nnz),
            "ignore_diags": int(balance_ignore_diags),
            "tol": float(balance_tol),
            "max_iters": int(balance_max_iters),
            "cis_only": bool(balance_cis_only),
            "stats_by_resolution": {
                str(int(r)): s for r, s in balance_stats_by_res.items()
            },
        },
    }
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    print(f"[hic] metadata     -> {os.path.relpath(json_path, outdir)}")
    print(f"[hic] done in {time.time() - t0_all:.1f}s")
    return (
        native_entry["bins_path"],
        os.path.abspath(json_path),
        native_entry["plot_paths"],
        os.path.abspath(mcool_path) if mcool_path else None,
    )


def make_hic_from_directory(sim_dir: str):
    sim_dir = os.path.abspath(sim_dir)
    if not os.path.isdir(sim_dir):
        raise NotADirectoryError(f"Not a simulation directory: {sim_dir}")

    config_path = os.path.join(sim_dir, "config.yaml")
    metadata_path = os.path.join(sim_dir, "configuration.npz")
    trajectory_paths = _find_trajectory_files(sim_dir)

    if os.path.exists(config_path):
        ptc = protocol.Protocol(config_path)
        return make_hic_map_from_trajectories(
            trajectory_paths=trajectory_paths,
            metadata_path=metadata_path,
            outdir=sim_dir,
            contact_radius=float(ptc.hic_contact_radius),
            gaussian_sigma=getattr(ptc, "hic_gaussian_sigma", None),
            frame_start=int(ptc.hic_frame_start),
            frame_stop=ptc.hic_frame_stop,
            frame_stride=int(ptc.hic_frame_stride),
            ignore_diagonal=bool(ptc.hic_ignore_diagonal),
            ignore_neighbors=int(ptc.hic_ignore_neighbors),
            normalize=ptc.hic_normalize,
            output_prefix=str(ptc.hic_output_prefix),
            block_size=int(ptc.hic_block_size),
            bin_size=int(ptc.bin_size),
            plot_enable=bool(ptc.hic_plot_enable),
            plot_dpi=int(ptc.hic_plot_dpi),
            plot_formats=ptc.hic_plot_formats,
            algorithm=getattr(ptc, "hic_algorithm", "auto"),
            max_frames_per_trajectory=getattr(ptc, "hic_max_frames_per_trajectory", None),
            rebin=getattr(ptc, "hic_rebin", []) or [],
            export_cooler=bool(getattr(ptc, "hic_export_cooler", False)),
            compute_ps=bool(getattr(ptc, "hic_compute_ps", False)),
            plot_oe=bool(getattr(ptc, "hic_plot_oe", False)),
            balance_enable=bool(getattr(ptc, "hic_balance_enable", False)),
            balance_mad_max=int(getattr(ptc, "hic_balance_mad_max", 5)),
            balance_min_nnz=int(getattr(ptc, "hic_balance_min_nnz", 10)),
            balance_ignore_diags=int(getattr(ptc, "hic_balance_ignore_diags", 2)),
            balance_tol=float(getattr(ptc, "hic_balance_tol", 1.0e-5)),
            balance_max_iters=int(getattr(ptc, "hic_balance_max_iters", 200)),
            balance_cis_only=bool(getattr(ptc, "hic_balance_cis_only", False)),
        )

    return make_hic_map_from_trajectories(
        trajectory_paths=trajectory_paths,
        metadata_path=metadata_path,
        outdir=sim_dir,
    )


def make_hic_from_config(config_path: str, outdir: str | None = None):
    ptc = protocol.Protocol(config_path)
    barcode = str(ptc.uid)

    project_dir = os.path.dirname(os.path.abspath(config_path))
    data = os.path.join(outdir, "data") if outdir else os.path.join(project_dir, "data")
    sim_dir = os.path.join(data, barcode)
    return make_hic_from_directory(sim_dir)