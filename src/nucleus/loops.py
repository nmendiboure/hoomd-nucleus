"""
Static cohesin loop ensemble.

One harmonic bond (type "cohesin") per loop, anchors on the same chromosome.
Loops are resampled per replicate to capture inter-cellular variability and
are deterministic from a derived seed.

Hard-coded biological constraints:
- exponential size distribution truncated to [size_min_kb, size_max_kb]
- no anchor on centromere/telomere windows or rDNA beads
- no loop spanning a centromere
- strictly disjoint loops on the same chromosome with at least min_gap_kb of DNA
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np

import nucleus.genome as gn

# Internal sampling constants.
_LOOP_SEED_NAMESPACE = "cohesin-loops-v1"
_MAX_PLACEMENT_ATTEMPTS = 200


def derive_loop_seed(base_seed: int, replicate_idx: int) -> int:
    """Stable 63-bit seed derived from (base_seed, replicate_idx)."""
    payload = f"{int(base_seed)}:{int(replicate_idx)}:{_LOOP_SEED_NAMESPACE}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) & ((1 << 63) - 1)


@dataclass
class LoopParams:
    mean_spacing_kb: float
    size_min_kb: float
    size_max_kb: float
    size_mean_kb: float
    exclude_cen_kb: float
    exclude_telo_kb: float
    min_gap_kb: float

    @classmethod
    def from_protocol(cls, ptc) -> "LoopParams":
        return cls(
            mean_spacing_kb=float(ptc.loops_mean_spacing_kb),
            size_min_kb=float(ptc.loops_size_min_kb),
            size_max_kb=float(ptc.loops_size_max_kb),
            size_mean_kb=float(ptc.loops_size_mean_kb),
            exclude_cen_kb=float(ptc.loops_exclude_cen_kb),
            exclude_telo_kb=float(ptc.loops_exclude_telo_kb),
            min_gap_kb=float(ptc.loops_min_gap_kb),
        )


def _sample_size_kb(rng: np.random.Generator, params: LoopParams) -> float:
    """Truncated exponential, mean ≈ size_mean_kb, support [size_min, size_max]."""
    scale = max(1e-3, params.size_mean_kb - params.size_min_kb)
    for _ in range(64):
        x = params.size_min_kb + rng.exponential(scale)
        if x <= params.size_max_kb:
            return x
    return params.size_max_kb


def _local_centromere_index(chr_idx: int, n_beads: int, bin_size: int) -> int:
    return min(n_beads - 1, max(0, gn.CEN_POS_BP[chr_idx] // bin_size))


def _excluded_locals(chr_idx: int, n_beads: int, bin_size: int, params: LoopParams) -> set[int]:
    """Local indices forbidden as anchors: telomere window, CEN window, all rDNA."""
    excl = set()
    n_telo = max(1, int(round(params.exclude_telo_kb * 1000.0 / bin_size)))
    for k in range(min(n_telo, n_beads)):
        excl.add(k)
        excl.add(n_beads - 1 - k)

    cen_local = _local_centromere_index(chr_idx, n_beads, bin_size)
    n_cen = max(0, int(round(params.exclude_cen_kb * 1000.0 / bin_size)))
    for k in range(-n_cen, n_cen + 1):
        j = cen_local + k
        if 0 <= j < n_beads:
            excl.add(j)

    if chr_idx == gn.RDNA_CHR_IDX:
        for i in range(n_beads):
            if gn.bead_type_of(chr_idx, i, n_beads, bin_size) == "rdna":
                excl.add(i)
    return excl


def sample_loops(
    seed: int,
    l_poly: Iterable[int],
    starts: np.ndarray,
    bin_size: int,
    params: LoopParams,
) -> tuple[list[tuple[int, int, float]], dict]:
    """
    Sample a static cohesin loop ensemble.

    Returns
    -------
    loops : list of (anchor_a, anchor_b, size_kb_realised), with anchor_a < anchor_b
    stats : dict with keys 'placed', 'target', 'deficit_pct'
    """
    rng = np.random.default_rng(int(seed))
    l_poly = list(l_poly)
    loops: list[tuple[int, int, float]] = []
    gap_beads = max(0, int(round(params.min_gap_kb * 1000.0 / bin_size)))

    target_total = 0
    placed_total = 0

    for c, n_beads in enumerate(l_poly):
        if n_beads < 3:
            continue
        n_target = int(rng.poisson(n_beads * bin_size / 1000.0 / params.mean_spacing_kb))
        target_total += n_target
        if n_target <= 0:
            continue

        excluded = _excluded_locals(c, n_beads, bin_size, params)
        cen_local = _local_centromere_index(c, n_beads, bin_size)
        chr_start = int(starts[c])
        placed: list[tuple[int, int]] = []

        for _ in range(n_target):
            for _attempt in range(_MAX_PLACEMENT_ATTEMPTS):
                size_kb = _sample_size_kb(rng, params)
                size_beads = max(1, int(round(size_kb * 1000.0 / bin_size)))
                if size_beads >= n_beads - 1:
                    continue
                a = int(rng.integers(0, n_beads - size_beads))
                b = a + size_beads
                if a in excluded or b in excluded:
                    continue
                if a <= cen_local <= b:
                    continue
                if any(not (b + gap_beads < ap or bp + gap_beads < a)
                       for (ap, bp) in placed):
                    continue
                placed.append((a, b))
                loops.append((chr_start + a, chr_start + b, float(size_kb)))
                placed_total += 1
                break

    deficit_pct = 100.0 * (target_total - placed_total) / max(1, target_total)
    return loops, {"placed": placed_total, "target": target_total, "deficit_pct": deficit_pct}


# --- Persistence -----------------------------------------------------------

def loops_metadata_path(traj_path: str) -> str:
    base, _ = os.path.splitext(traj_path)
    return base + "_loops.json"


def write_loops_metadata(
    traj_path: str,
    seed: int,
    params: LoopParams,
    loops: list[tuple[int, int, float]],
) -> None:
    payload = {
        "loop_seed": int(seed),
        "params": asdict(params),
        "loops": [{"anchor_a": int(a), "anchor_b": int(b), "size_kb": float(s)}
                  for (a, b, s) in loops],
        "n_loops": len(loops),
    }
    with open(loops_metadata_path(traj_path), "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
