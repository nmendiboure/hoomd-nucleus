"""
S. cerevisiae R64-4-1 genome reference data.

One effective haploid genome in G2/M. Sister chromatids are not explicit:
their average effect is absorbed by coarse-grain polymer stiffness and the
static smc loop ensemble.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Chromosome lengths (bp), ordered chr I -> chr XVI
# ---------------------------------------------------------------------------
CHR_LENGTHS_BP = [
    230218,   # I
    813184,   # II
    316620,   # III
    1531933,  # IV
    576874,   # V
    270161,   # VI
    1090940,  # VII
    562643,   # VIII
    439888,   # IX
    745751,   # X
    666816,   # XI
    1078177,  # XII  ← contains rDNA
    924431,   # XIII
    784333,   # XIV
    1091291,  # XV
    948066,   # XVI
]
N_CHR = 16

# Centromere midpoint (bp) per chromosome (SGD / R64 convention)
CEN_POS_BP = [
    151465,   # I
    238207,   # II
    114385,   # III
    449711,   # IV
    151987,   # V
    148510,   # VI
    496920,   # VII
    105586,   # VIII
    355629,   # IX
    436307,   # X
    440129,   # XI
    150828,   # XII
    268031,   # XIII
    628758,   # XIV
    326584,   # XV
    555957,   # XVI
]

# ---------------------------------------------------------------------------
# rDNA locus on chr XII (0-indexed = 11)
# ---------------------------------------------------------------------------
# Only the chr XII beads in [RDNA_START_BP, RDNA_END_BP) are tagged as rDNA
# and confined to the nucleolus. The rest of the right arm
# (RDNA_END_BP -> end of chr XII) is normal chromatin, free in the
# nucleoplasm. The biological rDNA array contains ~150 tandem copies of the
# annotated unit. The active fraction in G2/M (~150 kb of effective array)
# is represented by the genomic chain below; the remaining volumetric
# multiplicity is added by off-chain rDNA copies (typed `rdna`, no backbone
# bonds, contribute to Hi-C signal at the chr XII rDNA bins); see build.py.
RDNA_CHR_IDX = 11
RDNA_START_BP = 450_000
RDNA_END_BP = 470_000

# ---------------------------------------------------------------------------
# Bead types (order matters: used as HOOMD type indices)
# ---------------------------------------------------------------------------
BEAD_TYPES = ["dna", "cen", "telo", "rdna", "spb"]
CHROMATIN_TYPES = ["dna", "cen", "telo", "rdna"]
NUCLEOLAR_TYPES = ["rdna"]
NON_NUCLEOLAR_CHROMATIN_TYPES = ["dna", "cen", "telo"]


def chr_n_beads(chr_idx: int, bin_size: int) -> int:
    """Return the number of beads for chromosome `chr_idx` at `bin_size` bp/bead."""
    if bin_size <= 0:
        raise ValueError(f"bin_size must be > 0, got {bin_size}")
    return max(1, int(math.ceil(CHR_LENGTHS_BP[chr_idx] / bin_size)))


def total_n_chromatin_beads(bin_size: int) -> int:
    return sum(chr_n_beads(c, bin_size) for c in range(N_CHR))


def bead_bp_interval(local_idx: int, bin_size: int, chr_len_bp: int) -> tuple[int, int]:
    """Return the half-open genomic interval [start, end) covered by one bead."""
    start = local_idx * bin_size
    end = min(chr_len_bp, start + bin_size)
    return start, end


def bead_type_of(chr_idx: int, local_idx: int, n_beads: int, bin_size: int) -> str:
    """
    Return bead type for one chromosome bead.

    Priority is telomere > rDNA > centromere > generic DNA. This keeps terminal
    beads as telomeres even when the terminal bead overlaps the rDNA interval on
    chr XII.
    """
    if local_idx == 0 or local_idx == n_beads - 1:
        return "telo"

    start_bp, end_bp = bead_bp_interval(local_idx, bin_size, CHR_LENGTHS_BP[chr_idx])

    if chr_idx == RDNA_CHR_IDX:
        if end_bp > RDNA_START_BP and start_bp < RDNA_END_BP:
            return "rdna"

    if start_bp <= CEN_POS_BP[chr_idx] < end_bp:
        return "cen"

    return "dna"


def build_chromatin_arrays(bin_size: int):
    """
    Build ordered arrays describing all genomic chromatin beads.

    Returns
    -------
    typeid   : ndarray (N,)   int, index into BEAD_TYPES
    chr_id   : ndarray (N,)   int, chromosome index for each genomic bead
    l_poly   : list[int]      beads per chromosome
    cen_ids  : ndarray (16,)  global index of each centromere bead
    telo_ids : ndarray (32,)  global index of telomere beads (left, right)
    rdna_ids : ndarray        global indices of chr XII rDNA beads
    """
    type_map = {t: i for i, t in enumerate(BEAD_TYPES)}

    typeid = []
    chr_id = []
    l_poly = []
    cen_ids = np.full(N_CHR, -1, dtype=np.int32)
    telo_ids = np.full(2 * N_CHR, -1, dtype=np.int32)
    rdna_ids = []

    g = 0
    for c in range(N_CHR):
        n = chr_n_beads(c, bin_size)
        l_poly.append(n)
        for i in range(n):
            btype = bead_type_of(c, i, n, bin_size)
            typeid.append(type_map[btype])
            chr_id.append(c)
            if btype == "cen":
                cen_ids[c] = g
            elif btype == "telo":
                telo_ids[2 * c if i == 0 else 2 * c + 1] = g
            elif btype == "rdna":
                rdna_ids.append(g)
            g += 1

    missing_cen = np.where(cen_ids < 0)[0]
    if len(missing_cen) > 0:
        raise RuntimeError(
            f"No centromere bead found for chromosomes {missing_cen.tolist()} "
            f"at bin_size={bin_size}. Use a smaller bin_size."
        )

    return (
        np.array(typeid, dtype=np.int32),
        np.array(chr_id, dtype=np.int32),
        l_poly,
        cen_ids,
        telo_ids,
        np.array(rdna_ids, dtype=np.int32),
    )
