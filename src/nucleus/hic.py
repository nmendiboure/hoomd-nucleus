"""
Synthetic Hi-C generation from one or many HOOMD/GSD trajectories.

Fast version.

The default contact computation uses a sparse neighbour search (scipy.cKDTree)
instead of all-vs-all bead distances. This is much faster when the contact
radius is small compared with the nuclear diameter.

The contact kernel is a truncated Gaussian:
    K(d) = exp(-d^2 / (2 sigma^2))   for d <= contact_radius
         = 0                         otherwise

Only genomic chromatin beads contribute. The SPB is excluded by using
n_chrom from configuration.npz.
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Iterable

import gsd.hoomd
import matplotlib.pyplot as plt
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


def _validate_contact_options(
    contact_radius: float,
    gaussian_sigma: float,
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
    if float(gaussian_sigma) <= 0.0:
        raise ValueError("hic_gaussian_sigma must be > 0")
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

    if bin_size is None:
        if "bin_size" in meta.files:
            bin_size = int(meta["bin_size"])
        else:
            bin_size = _infer_bin_size(l_poly)

    return {
        "n_chrom": n_chrom,
        "l_poly": l_poly,
        "chr_id": chr_id,
        "typeid": typeid,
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
        # Deterministic uniform subsampling over the selected interval. This keeps
        # the selected frames spread across the trajectory instead of taking only
        # the earliest frames.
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


def _accumulate_frame_contacts_dense(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_radius: float,
    gaussian_sigma: float,
    block_size: int,
):
    """Dense all-vs-all contact accumulation kept as a compatibility fallback."""
    n = pos.shape[0]
    r2_cut = float(contact_radius) ** 2
    inv_two_sigma2 = 1.0 / (2.0 * float(gaussian_sigma) ** 2)

    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        pi = pos[i0:i1]
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            pj = pos[j0:j1]

            diff = pi[:, None, :] - pj[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff, optimize=True)

            values = np.exp(-d2 * inv_two_sigma2)
            values[d2 > r2_cut] = 0.0

            if i0 == j0:
                acc[i0:i1, j0:j1] += values
            else:
                acc[i0:i1, j0:j1] += values
                acc[j0:j1, i0:i1] += values.T

    return n * (n + 1) // 2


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
    gaussian_sigma: float,
    include_diagonal: bool = False,
):
    """Sparse contact accumulation using a spatial neighbour search.

    This computes only bead pairs within contact_radius. It is typically much
    faster than dense accumulation for yeast-scale nuclei because most bead
    pairs are farther apart than the contact cutoff.
    """
    tree = cKDTree(pos)
    pairs = _query_pairs(tree, radius=float(contact_radius))

    if include_diagonal:
        idx = np.arange(pos.shape[0])
        acc[idx, idx] += 1.0

    if len(pairs) == 0:
        return 0

    i = pairs[:, 0]
    j = pairs[:, 1]
    diff = pos[i] - pos[j]
    d2 = np.einsum("ij,ij->i", diff, diff, optimize=True)
    values = np.exp(-d2 / (2.0 * float(gaussian_sigma) ** 2))

    # np.add.at is robust to repeated indices and keeps the implementation
    # simple. query_pairs returns unique i<j pairs, so repeats are uncommon.
    np.add.at(acc, (i, j), values)
    np.add.at(acc, (j, i), values)
    return int(len(pairs))


def _accumulate_frame_contacts(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_radius: float,
    gaussian_sigma: float,
    block_size: int,
    algorithm: str,
    include_diagonal: bool,
):
    if algorithm == "sparse":
        return _accumulate_frame_contacts_sparse(
            acc=acc,
            pos=pos,
            contact_radius=contact_radius,
            gaussian_sigma=gaussian_sigma,
            include_diagonal=include_diagonal,
        )
    return _accumulate_frame_contacts_dense(
        acc=acc,
        pos=pos,
        contact_radius=contact_radius,
        gaussian_sigma=gaussian_sigma,
        block_size=block_size,
    )


# ---------------------------------------------------------------------------
# Plotting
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
) -> list[str]:
    A, vmin, vmax, color_label = _robust_display_transform(matrix, normalize=normalize)

    bounds = np.concatenate([[0], np.cumsum(np.asarray(l_poly, dtype=int))])
    centers = 0.5 * (bounds[:-1] + bounds[1:])
    labels = _CHR_NAMES[:len(l_poly)]

    fig, ax = plt.subplots(figsize=(9.5, 8.5), constrained_layout=True)
    im = ax.imshow(
        A,
        origin="upper",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        cmap="YlOrBr",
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
    ax.set_title(
        f"Synthetic Hi-C map | {n_trajectories} trajectories | {n_frames} frames | {bin_size} bp/bead",
        pad=10,
    )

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


# ---------------------------------------------------------------------------
# Rebinning, P(s), cooler / .mcool export, ICE balancing
# ---------------------------------------------------------------------------

def _rebin_factor(bin_size: int, target_bin_size: int) -> int:
    bin_size = int(bin_size)
    target = int(target_bin_size)
    if target < bin_size or target % bin_size != 0:
        raise ValueError(
            f"target bin size {target} must be >= bin_size {bin_size} and a multiple of it"
        )
    return target // bin_size


def _rebin_mapping(l_poly: np.ndarray, factor: int):
    """Build the per-bead old->new index mapping and the new l_poly."""
    l_poly = np.asarray(l_poly, dtype=np.int64)
    new_l_poly = ((l_poly + factor - 1) // factor).astype(np.int32)
    n_old = int(l_poly.sum())
    mapping = np.empty(n_old, dtype=np.int64)
    new_off = 0
    old_off = 0
    for n_old_c, n_new_c in zip(l_poly.tolist(), new_l_poly.tolist()):
        mapping[old_off:old_off + n_old_c] = (np.arange(n_old_c) // factor) + new_off
        old_off += int(n_old_c)
        new_off += int(n_new_c)
    return mapping, new_l_poly


def _rebin_matrix(matrix: np.ndarray, l_poly: np.ndarray, factor: int):
    """Aggregate a square contact matrix by groups of `factor` beads per chrom.

    Returns the rebinned dense matrix and the new l_poly array. factor==1 is
    a no-op (returns a fresh copy / typed array).
    """
    if int(factor) == 1:
        return np.asarray(matrix).copy(), np.asarray(l_poly, dtype=np.int32).copy()

    mapping, new_l_poly = _rebin_mapping(l_poly, int(factor))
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
        # Two-step add.at fallback (no scipy.sparse available).
        row_agg = np.zeros((n_new, n_old), dtype=np.float64)
        np.add.at(row_agg, mapping, matrix.astype(np.float64, copy=False))
        col_agg_T = np.zeros((n_new, n_new), dtype=np.float64)
        np.add.at(col_agg_T, mapping, row_agg.T)
        new_matrix = np.asarray(col_agg_T.T, dtype=matrix.dtype)

    return new_matrix, new_l_poly


def _rebin_chr_id(chr_id: np.ndarray, mapping: np.ndarray, n_new: int) -> np.ndarray:
    """Reduce per-bead chr_id under the rebin mapping (first wins)."""
    out = np.full(n_new, -1, dtype=np.int32)
    for old_idx, new_idx in enumerate(mapping):
        if out[int(new_idx)] < 0:
            out[int(new_idx)] = int(chr_id[old_idx])
    return out


def _rebin_typeid(typeid: np.ndarray, mapping: np.ndarray, n_new: int) -> np.ndarray:
    """Aggregate per-bead typeid by majority vote within each new bin."""
    n_types = int(typeid.max()) + 1 if typeid.size else 1
    counts = np.zeros((n_new, n_types), dtype=np.int32)
    for old_idx, new_idx in enumerate(mapping):
        counts[int(new_idx), int(typeid[old_idx])] += 1
    return counts.argmax(axis=1).astype(np.int32)


def _compute_ps(matrix: np.ndarray, l_poly: np.ndarray, bin_size: int):
    """Mean intra-chromosomal contact value as a function of genomic separation.

    Returns
    -------
    s_bp   : (S,) int64    separation in base pairs (s = k * bin_size)
    P      : (S,) float64  mean contact value at separation k (NaN if no pair)
    pairs  : (S,) int64    number of bead pairs entering each separation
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
            counts[s] += float(diag.sum())
            pairs[s] += int(diag.size)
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
    fig, ax = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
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


def _build_bins_dataframe(l_poly: np.ndarray, bin_size: int):
    """Build a cooler-compatible bins DataFrame (chrom, start, end)."""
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
    """Convert a dense symmetric matrix into a cooler pixels DataFrame.

    Only the upper triangle (k>=0) is emitted, following cooler convention.
    Zero entries are dropped to keep the cool file compact.
    """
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
    matrices_by_resolution: dict,
    l_poly_by_resolution: dict,
    out_path: str,
):
    """Write each (resolution, matrix) entry as a cooler under resolutions/<res>."""
    if not _HAS_COOLER:
        raise RuntimeError(
            "hic_export_cooler=true requires the 'cooler' package "
            "(pip install cooler)"
        )
    if not _HAS_PANDAS:
        raise RuntimeError("cooler export requires pandas (pip install pandas)")

    # Remove any pre-existing file so create_cooler does not pick up leftover
    # groups from an older run. We then write the first resolution in mode 'w'
    # and append the rest in mode 'a' (cooler.create_cooler defaults to 'w',
    # which truncates the whole file and would silently drop earlier groups).
    if os.path.exists(out_path):
        os.remove(out_path)

    written = []
    for i, res in enumerate(sorted(matrices_by_resolution.keys())):
        matrix = matrices_by_resolution[res]
        l_poly = l_poly_by_resolution[res]
        bins = _build_bins_dataframe(l_poly, int(res))
        pixels = _matrix_to_pixels_dataframe(matrix)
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


def _balance_mcool(
    out_path: str,
    resolutions: Iterable[int],
    *,
    ignore_diags: int = 2,
    min_nnz: int = 10,
):
    """Run ICE on each resolution of a multi-resolution cooler in-place."""
    if not _HAS_COOLER:
        raise RuntimeError("hic_balance_ice=true requires the 'cooler' package")
    # cooler 0.10 exposes balance_cooler at top level; older releases live under
    # cooler.balance. Resolve once and fall back gracefully.
    balance_cooler = getattr(_cooler, "balance_cooler", None)
    if balance_cooler is None:
        try:
            from cooler.balance import balance_cooler  # type: ignore[no-redef]
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"could not locate balance_cooler in installed cooler "
                f"(version {getattr(_cooler, '__version__', '?')}): {exc!s}"
            )

    stats_by_res = {}
    for res in sorted(int(r) for r in resolutions):
        uri = f"{out_path}::resolutions/{int(res)}"
        c = _cooler.Cooler(uri)
        try:
            weights, stats = balance_cooler(
                c,
                ignore_diags=int(ignore_diags),
                min_nnz=int(min_nnz),
                store=True,
            )
            stats_by_res[int(res)] = {
                "converged": bool(stats.get("converged", False)),
                "n_iterations": int(stats.get("iternum", -1)),
                "tol": float(stats.get("tol", float("nan"))),
            }
        except Exception as exc:
            print(f"[hic] ICE balancing failed at {res} bp: {exc!s}")
            stats_by_res[int(res)] = {"error": str(exc)}
    return stats_by_res


def _resolution_label(bin_size: int) -> str:
    """Human-readable suffix for a bin size in bp (e.g. 5000 -> '5kb')."""
    bs = int(bin_size)
    if bs >= 1_000_000 and bs % 1_000_000 == 0:
        return f"{bs // 1_000_000}mb"
    if bs >= 1000 and bs % 1000 == 0:
        return f"{bs // 1000}kb"
    return f"{bs}bp"


def _save_map_outputs(
    *,
    matrix: np.ndarray,
    l_poly: np.ndarray,
    chr_id: np.ndarray,
    typeid: np.ndarray,
    bin_size: int,
    hic_dir: str,
    plot_enable: bool,
    plot_dpi: int,
    plot_formats: Iterable[str],
    normalize: str,
    n_trajectories: int,
    n_frames: int,
):
    """Persist one resolution as map_<res>_bins.tsv + map_<res>.{png,pdf}.

    Numerical arrays are not written as .npz: the cool/.mcool file is the
    canonical source of contact data; the .tsv only carries bin coordinates.
    """
    suffix = _resolution_label(int(bin_size))
    bins_path = os.path.join(hic_dir, f"map_{suffix}_bins.tsv")
    plot_prefix = os.path.join(hic_dir, f"map_{suffix}")

    _write_bins_tsv(bins_path, chr_id=chr_id, typeid=typeid, bin_size=int(bin_size))

    plot_paths = []
    if plot_enable:
        plot_paths = plot_hic_map(
            matrix=matrix,
            l_poly=l_poly,
            out_prefix=plot_prefix,
            normalize=normalize,
            n_trajectories=int(n_trajectories),
            n_frames=int(n_frames),
            bin_size=int(bin_size),
            dpi=int(plot_dpi),
            formats=plot_formats,
        )
    return bins_path, plot_paths


_README_TEMPLATE = """\
# Synthetic Hi-C output ({prefix})

Generated by nucleus.hic from {n_trajectories} trajectory file(s),
{n_frames} aggregated frames, native bin size = {native_bp} bp ({native_label}).

Layout (flat — every artefact lives directly in this directory)
---------------------------------------------------------------
  metadata.json          full configuration + run info (paths, frame indices,
                         contact-kernel parameters, balance stats, ...)
  README.txt             this file

  map_<res>_bins.tsv     genomic interval covered by each bin at <res>
  map_<res>.png / .pdf   chromosome-annotated heatmap at <res>

  ps_<res>.png / .pdf    contact probability P(s) at <res>, log-log plot
                         (only when hic_compute_ps = true)

  contacts.mcool         multi-resolution cooler with raw counts under
                         resolutions/<res>; ICE weights stored in-place when
                         hic_balance_ice = true. This is the canonical source
                         of every numerical array — no .npz duplicates.
  balance_stats.json     ICE convergence / iterations per resolution
                         (only when hic_balance_ice = true)

Resolutions in this run: {resolutions}
Rebinning targets requested via hic_rebin: {rebin_targets}
ICE balancing applied: {balanced}
"""


def _write_readme(
    hic_dir: str,
    *,
    prefix: str,
    native_bp: int,
    resolutions: list,
    rebin_targets: list,
    balanced: bool,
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
        balanced="yes" if balanced else "no",
    )
    path = os.path.join(hic_dir, "README.txt")
    with open(path, "w") as f:
        f.write(txt)
    return path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_hic_map_from_trajectories(
    trajectory_paths: list[str],
    metadata_path: str,
    outdir: str,
    *,
    contact_radius: float = 2.5,
    gaussian_sigma: float = 1.0,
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
    balance_ice: bool = False,
    balance_ignore_diags: int = 2,
    balance_min_nnz: int = 10,
    compute_ps: bool = False,
):
    if not trajectory_paths:
        raise ValueError("trajectory_paths is empty")

    frame_stop = _normalise_optional_int(frame_stop)
    normalize, algorithm, max_frames_per_trajectory = _validate_contact_options(
        contact_radius=float(contact_radius),
        gaussian_sigma=float(gaussian_sigma),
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
    l_poly = np.asarray(meta["l_poly"], dtype=np.int32)
    chr_id = np.asarray(meta["chr_id"], dtype=np.int32)
    typeid = np.asarray(meta["typeid"], dtype=np.int32)
    bin_size = int(meta["bin_size"])

    if int(l_poly.sum()) != n_chrom:
        raise ValueError(f"Inconsistent metadata: sum(l_poly)={int(l_poly.sum())}, n_chrom={n_chrom}")

    contact_sum = np.zeros((n_chrom, n_chrom), dtype=np.float64)
    total_frames = 0
    total_pairs = 0
    frames_per_trajectory = []
    selected_frame_indices = []

    print(
        f"[hic] building aggregated gaussian Hi-C from {len(trajectory_paths)} trajectory file(s), "
        f"n_chrom={n_chrom}, r_cut={float(contact_radius):g} sigma, "
        f"sigma_g={float(gaussian_sigma):g} sigma, algorithm={algorithm_used}"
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
                if frame.particles.N < n_chrom:
                    raise ValueError(
                        f"Frame {frame_idx} in {trajectory_path} has {frame.particles.N} particles, "
                        f"but metadata expects at least {n_chrom} genomic beads"
                    )
                pos = np.asarray(frame.particles.position[:n_chrom], dtype=np.float32)
                n_pairs = _accumulate_frame_contacts(
                    acc=contact_sum,
                    pos=pos,
                    contact_radius=float(contact_radius),
                    gaussian_sigma=float(gaussian_sigma),
                    block_size=int(block_size),
                    algorithm=algorithm_used,
                    include_diagonal=include_diagonal,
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

    if normalize == "probability":
        matrix = contact_sum.astype(np.float32, copy=False) / float(total_frames)
    else:
        matrix = contact_sum

    # All Hi-C artefacts live in a single flat <outdir>/<output_prefix>/ dir.
    # Numerical arrays are NOT duplicated as .npz files: the .mcool is the
    # canonical store of every resolution's contact matrix (and ICE weights).
    #
    #   <outdir>/<output_prefix>/
    #     metadata.json          run info and paths
    #     README.txt             human-readable description
    #     map_<res>_bins.tsv     bin coordinates per resolution
    #     map_<res>.png/.pdf     heatmap per resolution
    #     ps_<res>.png/.pdf      P(s) plot per resolution (if requested)
    #     contacts.mcool         multi-resolution cooler (if requested)
    #     balance_stats.json     ICE stats (if requested)
    hic_dir = os.path.join(outdir, str(output_prefix))
    os.makedirs(hic_dir, exist_ok=True)

    # ----- Validate rebin targets (also enforced upstream by Protocol) -------
    rebin_targets = sorted({int(x) for x in (rebin or [])})
    for target in rebin_targets:
        if target < int(bin_size) or target % int(bin_size) != 0:
            raise ValueError(
                f"rebin target {target} bp must be a multiple of bin_size {bin_size} bp "
                f"and >= bin_size"
            )

    # Native + rebinned resolutions, deduplicated and sorted.
    resolutions = sorted({int(bin_size), *(int(t) for t in rebin_targets)})

    # ----- Compute every resolution (rebin matrix + contact_sum together) ----
    matrices_by_res: dict[int, np.ndarray] = {int(bin_size): np.asarray(matrix)}
    contact_sum_by_res: dict[int, np.ndarray] = {int(bin_size): np.asarray(contact_sum)}
    l_poly_by_res: dict[int, np.ndarray] = {int(bin_size): np.asarray(l_poly, dtype=np.int32)}
    chr_id_by_res: dict[int, np.ndarray] = {int(bin_size): np.asarray(chr_id, dtype=np.int32)}
    typeid_by_res: dict[int, np.ndarray] = {int(bin_size): np.asarray(typeid, dtype=np.int32)}

    for res in resolutions:
        if int(res) == int(bin_size):
            continue
        factor = int(res) // int(bin_size)
        mapping, new_l_poly = _rebin_mapping(l_poly, factor)
        new_matrix, _ = _rebin_matrix(matrix, l_poly, factor)
        new_csum, _ = _rebin_matrix(contact_sum, l_poly, factor)
        matrices_by_res[int(res)] = new_matrix
        contact_sum_by_res[int(res)] = new_csum
        l_poly_by_res[int(res)] = new_l_poly
        chr_id_by_res[int(res)] = _rebin_chr_id(chr_id, mapping, int(new_l_poly.sum()))
        typeid_by_res[int(res)] = _rebin_typeid(typeid, mapping, int(new_l_poly.sum()))

    # ----- Persist binned maps: bins.tsv + heatmap (no .npz) -----------------
    map_outputs: list[dict] = []
    for res in resolutions:
        bins_r, plots_r = _save_map_outputs(
            matrix=matrices_by_res[int(res)],
            l_poly=l_poly_by_res[int(res)],
            chr_id=chr_id_by_res[int(res)],
            typeid=typeid_by_res[int(res)],
            bin_size=int(res),
            hic_dir=hic_dir,
            plot_enable=bool(plot_enable),
            plot_dpi=int(plot_dpi),
            plot_formats=plot_formats,
            normalize=normalize,
            n_trajectories=len(trajectory_paths),
            n_frames=total_frames,
        )
        tag = "native" if int(res) == int(bin_size) else "rebin"
        print(f"[hic] {tag:<6} @ {int(res):>7} bp -> {os.path.relpath(bins_r, hic_dir)}")
        for p in plots_r:
            print(f"[hic]                   {os.path.relpath(p, hic_dir)}")
        map_outputs.append({
            "bin_size": int(res),
            "kind": tag,
            "bins_path": os.path.abspath(bins_r),
            "plot_paths": [os.path.abspath(p) for p in plots_r],
        })

    # ----- Multi-resolution cooler: contacts.mcool (flat) --------------------
    mcool_path = None
    balance_stats = None
    if bool(export_cooler):
        if not _HAS_COOLER:
            print("[hic] hic_export_cooler=true but the 'cooler' package is not "
                  "installed; skipping mcool export.")
        elif not _HAS_PANDAS:
            print("[hic] hic_export_cooler=true requires pandas; skipping mcool export.")
        else:
            mcool_path = os.path.join(hic_dir, "contacts.mcool")
            # Cool files store raw counts (so balancing is meaningful).
            written = _export_mcool(
                matrices_by_resolution={r: contact_sum_by_res[r] for r in resolutions},
                l_poly_by_resolution={r: l_poly_by_res[r] for r in resolutions},
                out_path=mcool_path,
            )
            for res, uri in written:
                print(f"[hic] wrote contacts.mcool::resolutions/{res}")

            if bool(balance_ice):
                balance_stats = _balance_mcool(
                    out_path=mcool_path,
                    resolutions=[r for r, _ in written],
                    ignore_diags=int(balance_ignore_diags),
                    min_nnz=int(balance_min_nnz),
                )
                for res, st in balance_stats.items():
                    print(f"[hic] ICE @ {res:>7} bp -> {st}")
                stats_path = os.path.join(hic_dir, "balance_stats.json")
                with open(stats_path, "w") as f:
                    json.dump({str(k): v for k, v in balance_stats.items()}, f, indent=2)

    # ----- Contact probability P(s): plot only (no .npz) ---------------------
    ps_outputs: list[dict] = []
    if bool(compute_ps):
        for res in resolutions:
            s_bp, P, pairs_per_s = _compute_ps(
                matrices_by_res[res], l_poly_by_res[res], int(res)
            )
            suffix = _resolution_label(int(res))
            ps_plot_paths: list[str] = []
            if bool(plot_enable):
                ps_plot_paths = _plot_ps(
                    s_bp=s_bp,
                    P=P,
                    out_prefix=os.path.join(hic_dir, f"ps_{suffix}"),
                    bin_size=int(res),
                    n_trajectories=len(trajectory_paths),
                    n_frames=total_frames,
                    formats=plot_formats,
                    dpi=int(plot_dpi),
                )
            ps_outputs.append({
                "bin_size": int(res),
                "n_separations": int((pairs_per_s > 0).sum()),
                "plot_paths": [os.path.abspath(p) for p in ps_plot_paths],
            })
            for p in ps_plot_paths:
                print(f"[hic] P(s) @ {int(res):>7} bp -> {os.path.relpath(p, hic_dir)}")

    # ----- README + metadata.json -------------------------------------------
    _write_readme(
        hic_dir,
        prefix=str(output_prefix),
        native_bp=int(bin_size),
        resolutions=resolutions,
        rebin_targets=rebin_targets,
        balanced=bool(balance_ice and balance_stats is not None),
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
        "balance_ice": bool(balance_ice),
        "balance_stats": balance_stats,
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
        "gaussian_sigma": float(gaussian_sigma),
        "ignore_diagonal": bool(ignore_diagonal),
        "ignore_neighbors": int(ignore_neighbors),
        "normalize": normalize,
        "block_size": int(block_size),
        "algorithm": algorithm_used,
        "total_neighbor_pairs_before_polymer_mask": int(total_pairs),
        "wall_time_seconds": float(time.time() - t0_all),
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
            gaussian_sigma=float(ptc.hic_gaussian_sigma),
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
            balance_ice=bool(getattr(ptc, "hic_balance_ice", False)),
            balance_ignore_diags=int(getattr(ptc, "hic_balance_ignore_diags", 2)),
            balance_min_nnz=int(getattr(ptc, "hic_balance_min_nnz", 10)),
            compute_ps=bool(getattr(ptc, "hic_compute_ps", False)),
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