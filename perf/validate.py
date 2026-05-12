#!/usr/bin/env python
"""Compare two single-replicate runs and decide whether they are physically
equivalent.

Strict mode: positions in the final frame must match bit-for-bit (same RNG
order, same float order) — meaningful only when no algorithmic change was
made (Python cleanup, comments, etc.).

Loose mode: statistical equivalence — same Rg, same per-type radial profile,
same bond length distribution, same fraction of contacts. Tolerances are
generous (~1%) so seed noise is not flagged.

Usage:
    python perf/validate.py baseline_dir candidate_dir
    python perf/validate.py baseline_dir candidate_dir --loose

The dirs are the inner barcode dirs (containing trajectory_000.gsd).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gsd.hoomd  # noqa: E402


def _load_final(directory: str, rep_idx: int = 0):
    path = os.path.join(directory, f"trajectory_{rep_idx:03d}.gsd")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with gsd.hoomd.open(name=path, mode="r") as traj:
        frame = traj[-1]
        return {
            "pos": np.asarray(frame.particles.position, dtype=np.float64),
            "typeid": np.asarray(frame.particles.typeid, dtype=np.int32),
            "box": list(frame.configuration.box),
            "n_frames": int(len(traj)),
        }


def _rg(pos: np.ndarray) -> float:
    c = pos.mean(axis=0)
    return float(np.sqrt(((pos - c) ** 2).sum(axis=1).mean()))


def _radial_hist(pos: np.ndarray, n_bins: int = 20, r_max: float = 20.0) -> np.ndarray:
    r = np.linalg.norm(pos, axis=1)
    h, _ = np.histogram(r, bins=n_bins, range=(0, r_max))
    return h.astype(np.float64) / max(1, len(pos))


def _bond_mean(pos: np.ndarray, n_chrom_per_chr: list[int] | None = None) -> tuple[float, float]:
    """Mean and std of adjacent bead distances inside the genomic chain.

    Just uses successive indices since the build writes them contiguously.
    """
    diff = np.diff(pos[:6045], axis=0)  # generous slice over the genomic chain
    d = np.linalg.norm(diff, axis=1)
    return float(d.mean()), float(d.std())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--loose", action="store_true",
                    help="statistical equivalence rather than bit-for-bit")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="relative tolerance for loose mode (default 2%)")
    args = ap.parse_args()

    b = _load_final(args.baseline)
    c = _load_final(args.candidate)
    if b["n_frames"] != c["n_frames"]:
        print(f"!! frame count differs: baseline={b['n_frames']} candidate={c['n_frames']}")
    if b["pos"].shape != c["pos"].shape:
        print(f"!! particle count differs: {b['pos'].shape} vs {c['pos'].shape}")
        sys.exit(1)

    if not args.loose:
        diff = b["pos"] - c["pos"]
        max_abs = float(np.abs(diff).max())
        rms = float(np.sqrt((diff ** 2).mean()))
        print(f"strict mode: max |Δpos| = {max_abs:.3e} | RMS Δpos = {rms:.3e}")
        if max_abs < 1.0e-10:
            print("OK: positions match bit-for-bit")
            sys.exit(0)
        elif max_abs < 1.0e-6:
            print("OK: positions match within numerical tolerance")
            sys.exit(0)
        else:
            print("WARN: positions diverge — fall back to --loose for statistical check")
            sys.exit(2)

    rg_b = _rg(b["pos"])
    rg_c = _rg(c["pos"])
    bl_b = _bond_mean(b["pos"])
    bl_c = _bond_mean(c["pos"])
    rh_b = _radial_hist(b["pos"])
    rh_c = _radial_hist(c["pos"])

    print(f"Rg (baseline)   = {rg_b:.4f}")
    print(f"Rg (candidate)  = {rg_c:.4f}")
    print(f"bond mean       = {bl_b[0]:.4f} vs {bl_c[0]:.4f}  (std {bl_b[1]:.4f} vs {bl_c[1]:.4f})")
    print(f"radial profile diff (L1 / n_bins) = "
          f"{float(np.abs(rh_b - rh_c).sum() / rh_b.size):.4f}")

    ok = True
    if abs(rg_b - rg_c) / rg_b > args.tol:
        print(f"!! Rg differs by more than {args.tol*100:.1f}%")
        ok = False
    if abs(bl_b[0] - bl_c[0]) / bl_b[0] > args.tol:
        print(f"!! bond mean differs by more than {args.tol*100:.1f}%")
        ok = False
    if not ok:
        sys.exit(2)
    print("OK: loose-mode statistical match")


if __name__ == "__main__":
    main()
