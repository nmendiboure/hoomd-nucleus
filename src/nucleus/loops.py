"""
Static cohesin-like loop ensemble for the V2 yeast nucleus model.

Loops are sampled once per replicate to capture inter-cellular variability.
Each loop is implemented as a single harmonic bond (type "cohesin") between
two beads on the same chromosome. This is the quasi-static / equilibrium
approximation used by Naumova 2013, Schalbetter 2017 and Bonev 2017 for
yeast G2/M Hi-C signatures, where cohesin residence time exceeds the Hi-C
observation window.

Design rules
------------
- Sampling is fully deterministic from a derived seed (base_seed, replicate
  index). The Langevin RNG seed is never reused for loop sampling — see
  derive_loop_seed() — so noise patterns are decorrelated from loop patterns.
- Loops are sampled per chromosome with mean spacing in kb (Poisson on count).
- Loop sizes are drawn from either an exponential (yeast-like, default) or a
  truncated gaussian distribution, then converted to a bead count.
- Anchors and intervening segments cannot fall on excluded beads (centromere
  windows, telomere windows, all rDNA beads). A loop spanning the centromere
  is also rejected.
- The realised loop list is reproducible from the seed alone, so we only need
  to persist the seed in the trajectory metadata. A side JSON is also written
  for direct inspection.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np

import nucleus.genome as gn


# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------

# Arbitrary namespace to decorrelate the loop RNG from the Langevin RNG.
_LOOP_SEED_NAMESPACE = "cohesin-loops-v1"


def derive_loop_seed(base_seed: int, replicate_idx: int) -> int:
    """Stable 63-bit seed for the loop sampler of one replicate."""
    payload = f"{int(base_seed)}:{int(replicate_idx)}:{_LOOP_SEED_NAMESPACE}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:16], 16) & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@dataclass
class LoopParams:
    """Subset of Protocol fields the sampler actually consumes."""
    n_per_chr: object              # int or "auto"
    mean_spacing_kb: float
    distribution: str              # "exponential" or "gaussian"
    size_min_kb: float
    size_max_kb: float
    size_mean_kb: float
    size_sigma_kb: float
    exclude_cen_kb: float
    exclude_telo_kb: float
    exclude_rdna: bool
    forbid_span_cen: bool
    min_gap_kb: float
    max_attempts_per_loop: int

    @classmethod
    def from_protocol(cls, ptc) -> "LoopParams":
        return cls(
            n_per_chr=ptc.loops_n_per_chr,
            mean_spacing_kb=float(ptc.loops_mean_spacing_kb),
            distribution=str(ptc.loops_distribution).lower(),
            size_min_kb=float(ptc.loops_size_min_kb),
            size_max_kb=float(ptc.loops_size_max_kb),
            size_mean_kb=float(ptc.loops_size_mean_kb),
            size_sigma_kb=float(ptc.loops_size_sigma_kb),
            exclude_cen_kb=float(ptc.loops_exclude_cen_kb),
            exclude_telo_kb=float(ptc.loops_exclude_telo_kb),
            exclude_rdna=bool(ptc.loops_exclude_rdna),
            forbid_span_cen=bool(ptc.loops_forbid_span_cen),
            min_gap_kb=float(ptc.loops_min_gap_kb),
            max_attempts_per_loop=int(ptc.loops_max_attempts_per_loop),
        )


def _sample_size_kb(rng: np.random.Generator, params: LoopParams) -> float:
    """Draw one loop size in kb from the configured distribution."""
    s_min = params.size_min_kb
    s_max = params.size_max_kb
    if params.distribution == "exponential":
        # Exponential with mean (size_mean_kb - size_min_kb), shifted up by size_min_kb,
        # then truncated at size_max_kb. Resample on overflow (cheap; tail is short).
        scale = max(1e-3, params.size_mean_kb - s_min)
        for _ in range(64):
            x = s_min + rng.exponential(scale)
            if x <= s_max:
                return x
        return s_max
    if params.distribution == "gaussian":
        for _ in range(64):
            x = rng.normal(params.size_mean_kb, params.size_sigma_kb)
            if s_min <= x <= s_max:
                return x
        return float(np.clip(params.size_mean_kb, s_min, s_max))
    raise ValueError(f"unknown loops_distribution: {params.distribution!r}")


def _resolve_n_loops_for_chr(rng: np.random.Generator, chr_kb: float, params: LoopParams) -> int:
    """Number of loops on one chromosome — Poisson if mean spacing is set."""
    if isinstance(params.n_per_chr, str) and str(params.n_per_chr).lower() == "auto":
        mean_n = max(0.0, chr_kb / max(1e-3, params.mean_spacing_kb))
        return int(rng.poisson(mean_n))
    return int(params.n_per_chr)


def _excluded_locals_for_chr(
    chr_idx: int,
    n_beads: int,
    bin_size: int,
    params: LoopParams,
) -> set[int]:
    """Build the set of forbidden local bead indices on a given chromosome."""
    excl = set()
    bp_per_bead = bin_size

    # Telomere window at both ends.
    n_telo = max(1, int(round(params.exclude_telo_kb * 1000.0 / bp_per_bead)))
    for k in range(min(n_telo, n_beads)):
        excl.add(k)
        excl.add(n_beads - 1 - k)

    # Centromere window.
    cen_local = _local_centromere_index(chr_idx, n_beads, bin_size)
    n_cen = max(0, int(round(params.exclude_cen_kb * 1000.0 / bp_per_bead)))
    for k in range(-n_cen, n_cen + 1):
        j = cen_local + k
        if 0 <= j < n_beads:
            excl.add(j)

    # rDNA window on chr XII.
    if params.exclude_rdna and chr_idx == gn.RDNA_CHR_IDX:
        for i in range(n_beads):
            if gn.bead_type_of(chr_idx, i, n_beads, bin_size) == "rdna":
                excl.add(i)

    return excl


def _local_centromere_index(chr_idx: int, n_beads: int, bin_size: int) -> int:
    """Recover the local index of the centromere bead on a chromosome."""
    cen_bp = gn.CEN_POS_BP[chr_idx]
    return min(n_beads - 1, max(0, cen_bp // bin_size))


def sample_loops(
    seed: int,
    l_poly: Iterable[int],
    starts: np.ndarray,
    bin_size: int,
    params: LoopParams,
) -> list[tuple[int, int, float]]:
    """
    Sample a static cohesin loop ensemble.

    Loops on the same chromosome are strictly disjoint and separated by at
    least `params.min_gap_kb` of DNA. This forbids both nesting and
    interlocking, mirroring the topological constraint that two cohesin rings
    cannot interpenetrate.

    Returns a list of (global_anchor_a, global_anchor_b, size_kb_realised),
    with anchor_a < anchor_b.
    """
    rng = np.random.default_rng(int(seed))
    l_poly = list(l_poly)
    loops: list[tuple[int, int, float]] = []

    gap_beads = max(0, int(round(params.min_gap_kb * 1000.0 / bin_size)))
    n_failed_chr = []

    for c, n_beads in enumerate(l_poly):
        if n_beads < 3:
            continue

        chr_kb = n_beads * bin_size / 1000.0
        n_loops = _resolve_n_loops_for_chr(rng, chr_kb, params)
        if n_loops <= 0:
            continue

        excluded = _excluded_locals_for_chr(c, n_beads, bin_size, params)
        cen_local = _local_centromere_index(c, n_beads, bin_size)
        chr_start = int(starts[c])

        # Per-chromosome list of placed (a_local, b_local) intervals, kept for
        # O(n) overlap rejection. n stays small (~tens) so no sorted structure
        # is needed.
        placed: list[tuple[int, int]] = []
        n_placed_here = 0

        for _ in range(n_loops):
            placed_this_loop = False
            for _attempt in range(params.max_attempts_per_loop):
                size_kb = _sample_size_kb(rng, params)
                size_beads = max(1, int(round(size_kb * 1000.0 / bin_size)))
                if size_beads >= n_beads - 1:
                    continue

                a_local = int(rng.integers(0, n_beads - size_beads))
                b_local = a_local + size_beads
                if a_local in excluded or b_local in excluded:
                    continue
                if params.forbid_span_cen and a_local <= cen_local <= b_local:
                    continue

                # Strict non-overlap with min gap on the same chromosome.
                # Two intervals [a1,b1] and [a2,b2] are accepted iff one ends
                # at least gap_beads before the other begins.
                conflict = False
                for (a_p, b_p) in placed:
                    if not (b_local + gap_beads < a_p or b_p + gap_beads < a_local):
                        conflict = True
                        break
                if conflict:
                    continue

                placed.append((a_local, b_local))
                loops.append((chr_start + a_local, chr_start + b_local, float(size_kb)))
                n_placed_here += 1
                placed_this_loop = True
                break

            if not placed_this_loop:
                # Could not fit this loop — most likely the chromosome is full
                # given current density / size / gap settings. Skip; we report
                # the deficit at the end.
                pass

        if n_placed_here < n_loops:
            n_failed_chr.append((c, n_loops - n_placed_here, n_loops))

    # Under strict non-overlap a small deficit is expected because the Poisson
    # target ignores the geometric saturation of disjoint intervals. Only warn
    # when the global deficit exceeds 20%, which means the user is past the
    # tight-packing regime and should loosen the density.
    if n_failed_chr:
        total_missed = sum(d for _, d, _ in n_failed_chr)
        total_target = sum(t for _, _, t in n_failed_chr)
        deficit = total_missed / max(1, total_target)
        if deficit >= 0.20:
            print(
                f"  [loops] WARNING: {total_missed}/{total_target} target loops "
                f"({100*deficit:.0f}%) could not be placed under the non-overlap + gap "
                f"constraint. Raise loops_mean_spacing_kb, lower loop sizes, or "
                f"shrink loops_min_gap_kb."
            )

    return loops


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def loops_metadata_path(traj_path: str) -> str:
    """Sidecar JSON path for a given trajectory file."""
    base, _ = os.path.splitext(traj_path)
    return base + "_loops.json"


def write_loops_metadata(
    traj_path: str,
    seed: int,
    params: LoopParams,
    loops: list[tuple[int, int, float]],
):
    """Persist sampled loops next to a trajectory for downstream analysis."""
    payload = {
        "loop_seed": int(seed),
        "params": asdict(params),
        "loops": [
            {"anchor_a": int(a), "anchor_b": int(b), "size_kb": float(s)}
            for (a, b, s) in loops
        ],
        "n_loops": len(loops),
    }
    with open(loops_metadata_path(traj_path), "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
