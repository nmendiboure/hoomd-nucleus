"""
Synthetic Hi-C generation from one or many HOOMD/GSD trajectories.

Fast version.

The default contact computation uses a sparse neighbour search (scipy.cKDTree)
instead of all-vs-all bead distances. This is much faster when the contact
radius is small compared with the nuclear diameter.

The contact kernel is a truncated Gaussian:
    K(d) = exp(-d^2 / (2 sigma^2))   for d <= contact_radius
         = 0                         otherwise

Only genomic chromatin beads contribute. Non-genomic nucleolar scaffold
particles and the SPB are excluded by using n_chrom from configuration.npz.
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

    npz_path = os.path.join(outdir, f"{output_prefix}.npz")
    bins_path = os.path.join(outdir, f"{output_prefix}_bins.tsv")
    json_path = os.path.join(outdir, f"{output_prefix}_metadata.json")
    plot_prefix = os.path.join(outdir, f"{output_prefix}_map")

    np.savez_compressed(
        npz_path,
        matrix=matrix,
        contact_sum=contact_sum,
        n_frames=np.int32(total_frames),
        n_trajectories=np.int32(len(trajectory_paths)),
        frames_per_trajectory=np.asarray(frames_per_trajectory, dtype=np.int32),
        trajectory_files=np.asarray([os.path.basename(p) for p in trajectory_paths]),
        l_poly=l_poly,
        chr_id=chr_id,
        typeid=typeid,
        bin_size=np.int32(bin_size),
        contact_radius=np.float64(contact_radius),
        gaussian_sigma=np.float64(gaussian_sigma),
        normalize=np.array(normalize),
        ignore_diagonal=np.bool_(ignore_diagonal),
        ignore_neighbors=np.int32(ignore_neighbors),
        algorithm=np.array(algorithm_used),
        max_frames_per_trajectory=np.array(max_frames_per_trajectory if max_frames_per_trajectory is not None else -1),
    )
    _write_bins_tsv(bins_path, chr_id=chr_id, typeid=typeid, bin_size=bin_size)

    plot_paths = []
    if bool(plot_enable):
        plot_paths = plot_hic_map(
            matrix=matrix,
            l_poly=l_poly,
            out_prefix=plot_prefix,
            normalize=normalize,
            n_trajectories=len(trajectory_paths),
            n_frames=total_frames,
            bin_size=bin_size,
            dpi=int(plot_dpi),
            formats=plot_formats,
        )

    info = {
        "trajectory_files": [os.path.abspath(p) for p in trajectory_paths],
        "metadata_path": os.path.abspath(metadata_path),
        "npz_path": os.path.abspath(npz_path),
        "bins_path": os.path.abspath(bins_path),
        "plot_paths": [os.path.abspath(p) for p in plot_paths],
        "n_chrom": n_chrom,
        "bin_size": bin_size,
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

    print(f"[hic] saved matrix: {npz_path}")
    print(f"[hic] saved bins:   {bins_path}")
    for path in plot_paths:
        print(f"[hic] saved plot:   {path}")
    print(f"[hic] done in {time.time() - t0_all:.1f}s")
    return npz_path, bins_path, json_path, plot_paths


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