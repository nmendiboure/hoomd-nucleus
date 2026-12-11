"""Side-by-side comparison of a simulated and an experimental balanced Hi-C
matrix at a given resolution.

Output is a 3-panel figure (simulated | experimental | log2 ratio) plus a
per-chromosome correlation summary printed to stdout. Both maps are read
from .mcool files at /resolutions/<bp>, ICE balancing applied via
cooler.matrix(balance=True).

The two coolers are aligned by chromosome name (case-insensitive match on
"chrI" vs "chr1" etc., plus drop of non-nuclear contigs absent on the
simulated side). Per-chromosome bin counts must match after alignment;
otherwise a clear error is raised.
"""

import os
import re

import cooler
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

from nucleus._style import apply_style, COMPARE_FIGSIZE

from nucleus.hic import _compute_ps


_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII",
          "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def _strip_chr(name: str) -> str:
    return re.sub(r"^chr", "", str(name), flags=re.IGNORECASE).lower()


def _roman_to_int(s: str) -> int | None:
    s = s.upper()
    try:
        return _ROMAN.index(s) + 1
    except ValueError:
        return None


def _canon_key(name: str) -> str | None:
    """Map either roman ('chrIV') or arabic ('chr4') chromosome names to a
    common arabic index. Returns None for non-nuclear contigs."""
    stem = _strip_chr(name)
    if stem in {"mitochondrion", "mito", "m", "2_micron", "2micron"}:
        return None
    r = _roman_to_int(stem)
    if r is not None:
        return f"{r:02d}"
    if stem.isdigit():
        return f"{int(stem):02d}"
    return None


def _align_chrom_order(c_sim: cooler.Cooler, c_exp: cooler.Cooler):
    """Return list of (sim_name, exp_name) pairs in shared order."""
    sim_map = {_canon_key(n): n for n in c_sim.chromnames if _canon_key(n) is not None}
    exp_map = {_canon_key(n): n for n in c_exp.chromnames if _canon_key(n) is not None}
    keys = sorted(set(sim_map) & set(exp_map))
    return [(sim_map[k], exp_map[k]) for k in keys]


def _stack_cis_matrix(c: cooler.Cooler, chrom_names, balance=True):
    """Concatenate per-chromosome cis blocks into a block-diagonal matrix.
    Returns (matrix, l_poly) where l_poly is the per-chromosome bin count."""
    blocks = []
    l_poly = []
    for name in chrom_names:
        m = c.matrix(balance=balance).fetch(name)
        blocks.append(np.asarray(m, dtype=np.float64))
        l_poly.append(m.shape[0])
    n_total = sum(l_poly)
    full = np.full((n_total, n_total), np.nan, dtype=np.float64)
    off = 0
    for b in blocks:
        n = b.shape[0]
        full[off:off + n, off:off + n] = b
        off += n
    return full, np.asarray(l_poly, dtype=np.int64)


def _full_balanced(c: cooler.Cooler, chrom_pairs_self):
    """Return the full (cis + trans) balanced matrix restricted to the
    nuclear chromosomes listed in chrom_pairs_self (a list of chrom names
    on this cooler)."""
    region_indices = []
    for name in chrom_pairs_self:
        ext = c.extent(name)
        region_indices.append((ext[0], ext[1]))

    bins_total = sum(end - start for start, end in region_indices)
    out = np.full((bins_total, bins_total), np.nan, dtype=np.float64)
    row_off = 0
    for i, (rs, re_) in enumerate(region_indices):
        col_off = 0
        for j, (cs, ce) in enumerate(region_indices):
            block = c.matrix(balance=True)[rs:re_, cs:ce]
            out[row_off:row_off + (re_ - rs),
                col_off:col_off + (ce - cs)] = np.asarray(block, dtype=np.float64)
            col_off += ce - cs
        row_off += re_ - rs
    return out


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if mask.sum() < 10:
        return float("nan")
    x = np.log10(a[mask])
    y = np.log10(b[mask])
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    if denom == 0:
        return float("nan")
    return float((x * y).sum() / denom)


# Diagonals with fewer valid pairs than this are not plotted: beyond ~1 Mb
# only chromosome IV contributes and the curves become noise.
MIN_PAIRS_PER_DIAGONAL = 100


def _per_diagonal_pearson(M_sim, M_exp, l_poly, min_pairs: int = MIN_PAIRS_PER_DIAGONAL):
    """Pearson correlation per genomic separation s, computed on cis blocks
    in log10 space. Returns (s_in_bins, r); r is NaN where fewer than
    `min_pairs` bin pairs are finite and positive in both maps."""
    n_blocks = len(l_poly)
    max_n = int(max(l_poly)) if n_blocks else 0
    diag_sim = [[] for _ in range(max_n)]
    diag_exp = [[] for _ in range(max_n)]

    off = 0
    for n in l_poly.tolist():
        block_s = M_sim[off:off + n, off:off + n]
        block_e = M_exp[off:off + n, off:off + n]
        for s in range(n):
            ds = np.diagonal(block_s, offset=s)
            de = np.diagonal(block_e, offset=s)
            diag_sim[s].append(ds)
            diag_exp[s].append(de)
        off += n

    r = np.full(max_n, np.nan)
    for s in range(max_n):
        if not diag_sim[s]:
            continue
        a = np.concatenate(diag_sim[s])
        b = np.concatenate(diag_exp[s])
        valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        if int(valid.sum()) < int(min_pairs):
            continue
        r[s] = _safe_pearson(a, b)
    return np.arange(max_n), r


def _chromosome_borders(l_poly: np.ndarray) -> np.ndarray:
    """Cumulative indices for drawing chromosome separators."""
    return np.cumsum(l_poly)


def _draw_borders(ax, borders, color="black", lw=0.4, alpha=0.4):
    for x in borders[:-1]:
        ax.axhline(x - 0.5, color=color, lw=lw, alpha=alpha)
        ax.axvline(x - 0.5, color=color, lw=lw, alpha=alpha)


def compare_balanced_maps(
    sim_cool: str,
    exp_cool: str,
    resolution: int,
    out_prefix: str,
    *,
    dpi: int = 200,
    formats=("png", "pdf"),
):
    """Build the comparison figure and write summary statistics.

    Cooler URIs may be either .cool files or .mcool::/resolutions/<bp>
    URIs. If a plain .mcool is passed, resolution is appended automatically.
    """
    def _resolve(path: str, res: int) -> str:
        if "::" in path:
            return path
        if path.endswith(".mcool"):
            return f"{path}::/resolutions/{res}"
        return path

    for path in (sim_cool, exp_cool):
        if path.endswith(".mcool"):
            available = [int(u.rsplit("/", 1)[1]) for u in cooler.fileops.list_coolers(path)]
            if int(resolution) not in available:
                raise SystemExit(
                    f"[compare] {path} has no {resolution} bp map. "
                    f"Available: {sorted(available)}"
                )

    sim_uri = _resolve(sim_cool, resolution)
    exp_uri = _resolve(exp_cool, resolution)

    c_sim = cooler.Cooler(sim_uri)
    c_exp = cooler.Cooler(exp_uri)
    if int(c_sim.binsize) != int(c_exp.binsize):
        raise ValueError(
            f"resolution mismatch: sim={c_sim.binsize} exp={c_exp.binsize}"
        )

    pairs = _align_chrom_order(c_sim, c_exp)
    if not pairs:
        raise ValueError("no chromosomes shared between the two coolers")
    sim_names = [p[0] for p in pairs]
    exp_names = [p[1] for p in pairs]

    M_sim = _full_balanced(c_sim, sim_names)
    M_exp = _full_balanced(c_exp, exp_names)
    if M_sim.shape != M_exp.shape:
        # bin count mismatch (different ref genome length). Pad/truncate
        # each block to the smaller of the two.
        raise ValueError(
            f"shape mismatch after alignment: sim={M_sim.shape} exp={M_exp.shape}. "
            "Check that the reference genome versions match."
        )

    # l_poly from sim (must equal exp at this point)
    l_poly = np.asarray([c_sim.extent(n)[1] - c_sim.extent(n)[0] for n in sim_names],
                        dtype=np.int64)
    borders = _chromosome_borders(l_poly)

    # ----- Correlation metrics ------------------------------------------------
    cis_mask = np.zeros_like(M_sim, dtype=bool)
    off = 0
    for n in l_poly.tolist():
        cis_mask[off:off + n, off:off + n] = True
        off += n

    r_all = _safe_pearson(M_sim, M_exp)
    r_cis = _safe_pearson(M_sim[cis_mask], M_exp[cis_mask])
    r_trans = _safe_pearson(M_sim[~cis_mask], M_exp[~cis_mask])

    per_chr = []
    off = 0
    for sim_name, exp_name, n in zip(sim_names, exp_names, l_poly.tolist()):
        block_s = M_sim[off:off + n, off:off + n]
        block_e = M_exp[off:off + n, off:off + n]
        per_chr.append((sim_name, exp_name, _safe_pearson(block_s, block_e)))
        off += n

    s_bins, r_diag = _per_diagonal_pearson(M_sim, M_exp, l_poly)

    # ----- P(s) on cis blocks ------------------------------------------------
    # Same routine as the simulation pipeline, fed with the balanced matrix
    # restricted to cis (block-diagonal). _compute_ps already excludes NaNs.
    s_bp_sim, P_sim, pairs_sim = _compute_ps(M_sim, l_poly, int(resolution))
    s_bp_exp, P_exp, pairs_exp = _compute_ps(M_exp, l_poly, int(resolution))
    enough_pairs = (np.minimum(pairs_sim, pairs_exp) >= MIN_PAIRS_PER_DIAGONAL)

    # ----- Plot ---------------------------------------------------------------
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=COMPARE_FIGSIZE, constrained_layout=True)

    eps = np.nanmin([np.nanmin(M_sim[M_sim > 0]) if np.any(M_sim > 0) else 1e-8,
                     np.nanmin(M_exp[M_exp > 0]) if np.any(M_exp > 0) else 1e-8])

    def _imshow_balanced(ax, M, title):
        with np.errstate(invalid="ignore"):
            im = ax.imshow(
                M,
                cmap="afmhot_r",
                norm=LogNorm(vmin=max(eps, 1e-6), vmax=np.nanmax(M)),
                interpolation="nearest",
                origin="upper",
                rasterized=True,
            )
        ax.set_title(title)
        _draw_borders(ax, borders)
        ax.set_xticks(borders - l_poly / 2)
        ax.set_xticklabels([n.replace("chr", "") for n in sim_names],
                           fontsize=7, rotation=90)
        ax.set_yticks(borders - l_poly / 2)
        ax.set_yticklabels([n.replace("chr", "") for n in sim_names], fontsize=7)
        return im

    im_s = _imshow_balanced(axes[0, 0], M_sim,
                            f"Simulated (balanced)\n{resolution // 1000} kb")
    im_e = _imshow_balanced(axes[0, 1], M_exp,
                            f"Experimental (balanced)\n{resolution // 1000} kb")
    fig.colorbar(im_s, ax=axes[0, 0], fraction=0.046, pad=0.02)
    fig.colorbar(im_e, ax=axes[0, 1], fraction=0.046, pad=0.02)

    # log2 ratio map
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.log2(M_sim / M_exp)
    finite = ratio[np.isfinite(ratio)]
    if finite.size:
        v = np.nanpercentile(np.abs(finite), 98)
    else:
        v = 1.0
    im_r = axes[0, 2].imshow(
        ratio,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v),
        interpolation="nearest",
        origin="upper",
        rasterized=True,
    )
    axes[0, 2].set_title("log2(sim / exp)")
    _draw_borders(axes[0, 2], borders)
    axes[0, 2].set_xticks(borders - l_poly / 2)
    axes[0, 2].set_xticklabels([n.replace("chr", "") for n in sim_names],
                               fontsize=7, rotation=90)
    axes[0, 2].set_yticks(borders - l_poly / 2)
    axes[0, 2].set_yticklabels([n.replace("chr", "") for n in sim_names], fontsize=7)
    fig.colorbar(im_r, ax=axes[0, 2], fraction=0.046, pad=0.02)

    # per-diagonal correlation
    ax_r = axes[1, 0]
    s_kb = s_bins * (resolution / 1000.0)
    mask = np.isfinite(r_diag) & (s_kb > 0)
    ax_r.plot(s_kb[mask], r_diag[mask], lw=1.4, color="#444444")
    ax_r.set_xscale("log")
    ax_r.set_xlabel("Genomic separation s (kb)")
    ax_r.set_ylabel("Pearson r (log10 balanced)")
    ax_r.set_title("Per-diagonal correlation (cis)")
    ax_r.axhline(0.0, color="black", lw=0.5, alpha=0.4)
    ax_r.grid(True, which="both", alpha=0.3)
    ax_r.set_ylim(-0.2, 1.0)

    # P(s) overlay
    ax_ps = axes[1, 1]
    s_kb_ps = s_bp_sim / 1000.0
    mask_sim = (s_kb_ps > 0) & np.isfinite(P_sim) & (P_sim > 0) & enough_pairs
    mask_exp = (s_kb_ps > 0) & np.isfinite(P_exp) & (P_exp > 0) & enough_pairs
    ax_ps.loglog(s_kb_ps[mask_sim], P_sim[mask_sim],
                 lw=1.6, color="#b35c00", label="simulated")
    ax_ps.loglog(s_kb_ps[mask_exp], P_exp[mask_exp],
                 lw=1.6, color="#1f4e79", label="experimental")
    ax_ps.set_xlabel("Genomic separation s (kb)")
    ax_ps.set_ylabel("P(s) — per-diagonal mean (balanced)")
    ax_ps.set_title("P(s) overlay")
    ax_ps.grid(True, which="both", alpha=0.3)
    ax_ps.legend(frameon=False)
    r_ps = _safe_pearson(P_sim[enough_pairs], P_exp[enough_pairs])

    # P(s) ratio sim/exp
    ax_pr = axes[1, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_ps = P_sim / P_exp
    mask_ratio = (s_kb_ps > 0) & np.isfinite(ratio_ps) & (ratio_ps > 0) & enough_pairs
    ax_pr.semilogx(s_kb_ps[mask_ratio], ratio_ps[mask_ratio],
                   lw=1.4, color="#444444")
    ax_pr.axhline(1.0, color="black", lw=0.6, alpha=0.5, ls="--")
    # Symmetric log2 view: a factor-2 deficit and a factor-2 excess sit at
    # the same distance from 1, and a single outlier no longer sets the axis.
    ax_pr.set_yscale("log", base=2)
    if mask_ratio.any():
        lo = float(np.nanpercentile(ratio_ps[mask_ratio], 1))
        hi = float(np.nanpercentile(ratio_ps[mask_ratio], 99))
        span = max(2.0, 1.0 / max(lo, 1e-3), hi)
        ax_pr.set_ylim(1.0 / span / 1.1, span * 1.1)
    ax_pr.set_xlabel("Genomic separation s (kb)")
    ax_pr.set_ylabel("P(s)_sim / P(s)_exp")
    ax_pr.set_title("P(s) ratio")
    ax_pr.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        f"Hi-C comparison @ {resolution // 1000} kb  |  "
        f"genome r={r_all:.3f}  cis r={r_cis:.3f}  trans r={r_trans:.3f}  "
        f"P(s) r={r_ps:.3f}",
        fontsize=10,
    )

    out_paths = []
    out_dir = os.path.dirname(out_prefix) or "."
    os.makedirs(out_dir, exist_ok=True)
    for fmt in formats:
        p = f"{out_prefix}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        out_paths.append(p)
    plt.close(fig)

    # ----- Summary stdout -----------------------------------------------------
    print(f"\n[compare] resolution = {resolution // 1000} kb")
    print(f"[compare] genome-wide Pearson (log10)  r = {r_all:.4f}")
    print(f"[compare] cis-only         Pearson      r = {r_cis:.4f}")
    print(f"[compare] trans-only       Pearson      r = {r_trans:.4f}")
    print(f"[compare] P(s) curve       Pearson      r = {r_ps:.4f}")
    print(f"[compare] per-chromosome (cis, log10):")
    for s, e, r in per_chr:
        print(f"           {s:>8s}  vs  {e:>8s}   r = {r:.4f}")
    print(f"[compare] figures: {out_paths}")

    return {
        "r_all": r_all,
        "r_cis": r_cis,
        "r_trans": r_trans,
        "r_ps": r_ps,
        "per_chromosome": per_chr,
        "r_diagonal": (s_bins.tolist(), r_diag.tolist()),
        "P_s_sim": (s_bp_sim.tolist(), P_sim.tolist()),
        "P_s_exp": (s_bp_exp.tolist(), P_exp.tolist()),
        "figures": out_paths,
    }
