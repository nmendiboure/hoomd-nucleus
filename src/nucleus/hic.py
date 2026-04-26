"""
Synthetic Hi-C generation from one or many HOOMD/GSD trajectories.

The matrix is computed only from genomic chromatin beads. Non-genomic nucleolar
scaffold particles and the SPB are excluded by using n_chrom from the saved
configuration.npz metadata.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Iterable

import gsd.hoomd
import matplotlib.pyplot as plt
import numpy as np

import nucleus.genome as gn
import nucleus.protocol as protocol


_CHR_NAMES = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII",
    "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI",
]

_COMMON_BIN_SIZES = [500, 1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000, 100000]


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
    contact_model: str,
    contact_radius: float,
    gaussian_sigma: float,
    frame_start: int,
    frame_stop,
    frame_stride: int,
    ignore_neighbors: int,
    normalize: str,
    block_size: int,
):
    contact_model = str(contact_model).lower()
    normalize = str(normalize).lower()

    if contact_model not in {"binary", "gaussian"}:
        raise ValueError("hic_contact_model must be 'binary' or 'gaussian'")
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
    return contact_model, normalize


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


def _frame_indices(n_frames: int, start: int, stop, stride: int) -> list[int]:
    stop = n_frames if stop is None else min(int(stop), n_frames)
    indices = list(range(int(start), stop, int(stride)))
    if not indices:
        raise ValueError(
            f"No trajectory frames selected: n_frames={n_frames}, start={start}, stop={stop}, stride={stride}"
        )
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

def _accumulate_frame_contacts(
    acc: np.ndarray,
    pos: np.ndarray,
    contact_model: str,
    contact_radius: float,
    gaussian_sigma: float,
    block_size: int,
):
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

            if contact_model == "binary":
                values = d2 <= r2_cut
            else:
                values = np.exp(-d2 * inv_two_sigma2)
                values[d2 > r2_cut] = 0.0

            if i0 == j0:
                acc[i0:i1, j0:j1] += values
            else:
                acc[i0:i1, j0:j1] += values
                acc[j0:j1, i0:i1] += values.T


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
    q95 = float(np.quantile(pos, 0.95))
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
        cmap="magma",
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
    contact_model: str = "binary",
    contact_radius: float = 2.0,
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
):
    if not trajectory_paths:
        raise ValueError("trajectory_paths is empty")

    frame_stop = _normalise_optional_int(frame_stop)
    contact_model, normalize = _validate_contact_options(
        contact_model=contact_model,
        contact_radius=float(contact_radius),
        gaussian_sigma=float(gaussian_sigma),
        frame_start=int(frame_start),
        frame_stop=frame_stop,
        frame_stride=int(frame_stride),
        ignore_neighbors=int(ignore_neighbors),
        normalize=normalize,
        block_size=int(block_size),
    )

    os.makedirs(outdir, exist_ok=True)

    meta = _load_metadata(metadata_path, bin_size=bin_size)
    n_chrom = int(meta["n_chrom"])
    l_poly = np.asarray(meta["l_poly"], dtype=np.int32)
    chr_id = np.asarray(meta["chr_id"], dtype=np.int32)
    typeid = np.asarray(meta["typeid"], dtype=np.int32)
    bin_size = int(meta["bin_size"])

    if int(l_poly.sum()) != n_chrom:
        raise ValueError(f"Inconsistent metadata: sum(l_poly)={int(l_poly.sum())}, n_chrom={n_chrom}")

    acc_dtype = np.uint32 if contact_model == "binary" else np.float64
    contact_sum = np.zeros((n_chrom, n_chrom), dtype=acc_dtype)
    total_frames = 0
    frames_per_trajectory = []

    print(
        f"[hic] building aggregated {contact_model} Hi-C from {len(trajectory_paths)} trajectory file(s), "
        f"n_chrom={n_chrom}, r={float(contact_radius):g} sigma"
    )

    for traj_idx, trajectory_path in enumerate(trajectory_paths):
        if not os.path.exists(trajectory_path):
            raise FileNotFoundError(f"Missing trajectory file: {trajectory_path}")
        with gsd.hoomd.open(name=trajectory_path, mode="r") as traj:
            indices = _frame_indices(
                n_frames=len(traj),
                start=int(frame_start),
                stop=frame_stop,
                stride=int(frame_stride),
            )
            frames_per_trajectory.append(len(indices))
            print(f"[hic] trajectory {traj_idx + 1}/{len(trajectory_paths)} -> {os.path.basename(trajectory_path)} | {len(indices)} frame(s)")
            for k, frame_idx in enumerate(indices, start=1):
                frame = traj[frame_idx]
                if frame.particles.N < n_chrom:
                    raise ValueError(
                        f"Frame {frame_idx} in {trajectory_path} has {frame.particles.N} particles, "
                        f"but metadata expects at least {n_chrom} genomic beads"
                    )
                pos = np.asarray(frame.particles.position[:n_chrom], dtype=np.float32)
                _accumulate_frame_contacts(
                    acc=contact_sum,
                    pos=pos,
                    contact_model=contact_model,
                    contact_radius=float(contact_radius),
                    gaussian_sigma=float(gaussian_sigma),
                    block_size=int(block_size),
                )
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
        contact_model=np.array(contact_model),
        contact_radius=np.float64(contact_radius),
        gaussian_sigma=np.float64(gaussian_sigma),
        normalize=np.array(normalize),
        ignore_diagonal=np.bool_(ignore_diagonal),
        ignore_neighbors=np.int32(ignore_neighbors),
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
        "frame_start": int(frame_start),
        "frame_stop": frame_stop,
        "frame_stride": int(frame_stride),
        "contact_model": contact_model,
        "contact_radius": float(contact_radius),
        "gaussian_sigma": float(gaussian_sigma),
        "ignore_diagonal": bool(ignore_diagonal),
        "ignore_neighbors": int(ignore_neighbors),
        "normalize": normalize,
        "block_size": int(block_size),
    }
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    print(f"[hic] saved matrix: {npz_path}")
    print(f"[hic] saved bins:   {bins_path}")
    for path in plot_paths:
        print(f"[hic] saved plot:   {path}")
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
            contact_model=ptc.hic_contact_model,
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
