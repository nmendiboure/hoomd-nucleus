"""
S. cerevisiae R64-4-1 genome reference data.

Sources:
    - Chromosome lengths / centromere positions: SGD R64-4-1
    - rDNA locus:                                Petes 1979
    - Centromere clustering at SPB (Rabl):       Jin et al. 1998
    - Telomere perinuclear tendency:             Gotta et al. 1996
"""

import numpy as np

# Chromosome lengths (bp), ordered I -> XVI
CHR_LENGTHS_BP = [
    230218,
    813184,
    316620,
    1531933,
    576874,
    270161,
    1090940,
    562643,
    439888,
    745751,
    666816,
    1078177,
    924431,
    784333,
    1091291,
    948066,
]
N_CHR = 16

# Centromere midpoint (bp) per chromosome
CEN_POS_BP = [
    151465,
    238207,
    114385,
    449711,
    151987,
    148510,
    496920,
    105586,
    355629,
    436307,
    440129,
    150828,
    268031,
    628758,
    326584,
    555957,
]

# rDNA locus on chr XII (0-indexed = 11). ~150 tandem repeats of 9.1 kb ~ 1.4 Mb.
RDNA_CHR_IDX = 11
RDNA_START_BP = 451418
RDNA_END_BP = 468931   # reference cluster (extended in practice by repeat number)
# The full repeat array extends well beyond RDNA_END_BP; for modelling we mark
# all beads overlapping the rDNA annotation between RDNA_START_BP and RDNA_END_BP
# as type "rdna". To model the full nucleolus volume, use RDNA_FULL_END_BP.
RDNA_FULL_END_BP = 1078177   # treat the whole right arm tail as rdna

BEAD_TYPES = ["dna", "cen", "tel", "rdna", "spb"]


def chr_n_beads(chr_idx: int, bin_size: int) -> int:
    """Number of beads for a given chromosome at a given bin size."""
    return max(1, CHR_LENGTHS_BP[chr_idx] // bin_size)


def total_n_chromatin_beads(bin_size: int) -> int:
    """Total number of chromatin beads across all 16 chromosomes."""
    return sum(chr_n_beads(c, bin_size) for c in range(N_CHR))


def bead_type_of(chr_idx: int, local_idx: int, n_beads: int, bin_size: int) -> str:
    """
    Return the bead type for a bead located at `local_idx` on chromosome `chr_idx`.
    Priority: tel > rdna > cen > dna.
    """
    start_bp = local_idx * bin_size
    end_bp = start_bp + bin_size

    if local_idx == 0 or local_idx == n_beads - 1:
        return "tel"

    if chr_idx == RDNA_CHR_IDX:
        if end_bp > RDNA_START_BP and start_bp < RDNA_FULL_END_BP:
            return "rdna"

    if start_bp <= CEN_POS_BP[chr_idx] < end_bp:
        return "cen"

    return "dna"


def build_chromatin_arrays(bin_size: int):
    """
    Build ordered arrays describing the chromatin beads.

    Returns
    -------
    typeid      : np.ndarray (N,)   int, index into BEAD_TYPES
    chr_id      : np.ndarray (N,)   int, chromosome index for each bead
    l_poly      : list[int]         number of beads per chromosome
    cen_ids     : np.ndarray (16,)  global index of each centromere bead
    telo_ids    : np.ndarray (32,)  global index of each telomere bead (5' then 3')
    rdna_ids    : np.ndarray        global indices of all rdna beads (chr XII)
    """
    type_map = {t: i for i, t in enumerate(BEAD_TYPES)}

    typeid = []
    chr_id = []
    l_poly = []

    cen_ids = np.zeros(N_CHR, dtype=np.int32)
    telo_ids = np.zeros(2 * N_CHR, dtype=np.int32)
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
            elif btype == "tel":
                telo_ids[2 * c if i == 0 else 2 * c + 1] = g
            elif btype == "rdna":
                rdna_ids.append(g)
            g += 1

    return (
        np.array(typeid, dtype=np.int32),
        np.array(chr_id, dtype=np.int32),
        l_poly,
        cen_ids,
        telo_ids,
        np.array(rdna_ids, dtype=np.int32),
    )
