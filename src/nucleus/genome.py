"""
S. cerevisiae R64-4-1 genome reference data.

Sources
-------
Chromosome lengths / centromere positions : SGD R64-4-1
rDNA locus                                : Petes 1979
Centromere clustering at SPB (Rabl)       : Jin et al. 1998
Telomere perinuclear tendency             : Gotta et al. 1996
"""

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

# Centromere midpoint (bp) per chromosome (SGD)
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
# The reference annotation spans only ~18 kb; the actual tandem array extends
# to the end of the right arm.  We mark all right-arm beads beyond
# RDNA_START_BP as "rdna" to represent the full nucleolus compartment.
#
# In reality the array contains N tandem copies of ~9 kb each (N ≈ 150 in
# lab strains, 22–227 in wild isolates; Sharma et al. 2022).  The reference
# genome collapses these to a single copy, so the right-arm beads alone
# under-represent the nucleolus mass by ~10×.  Extra copies are added as a
# separate rDNA chain via the `n_rdna_copies` simulation parameter.
# ---------------------------------------------------------------------------
RDNA_CHR_IDX   = 11
RDNA_UNIT_BP   = 9000      # one rDNA repeat unit (9 kb)
RDNA_START_BP  = 450000     # start of first rDNA unit (Petes 1979)
RDNA_END_BP    = 490000     # reference cluster boundary
RDNA_FULL_END_BP = 1078177  # full right arm treated as rDNA / nucleolus

# ---------------------------------------------------------------------------
# Bead types (order matters: used as HOOMD type indices)
# ---------------------------------------------------------------------------
BEAD_TYPES = ["dna", "cen", "telo", "rdna", "spb"]


# ---------------------------------------------------------------------------
# Per-bead helpers
# ---------------------------------------------------------------------------

def chr_n_beads(chr_idx: int, bin_size: int) -> int:
    """Number of beads for chromosome `chr_idx` at resolution `bin_size` bp/bead."""
    return max(1, CHR_LENGTHS_BP[chr_idx] // bin_size)


def total_n_chromatin_beads(bin_size: int) -> int:
    return sum(chr_n_beads(c, bin_size) for c in range(N_CHR))


def bead_type_of(chr_idx: int, local_idx: int, n_beads: int, bin_size: int) -> str:
    """
    Bead type for bead `local_idx` on chromosome `chr_idx`.
    Priority: telo > rdna > cen > dna.
    """
    if local_idx == 0 or local_idx == n_beads - 1:
        return "telo"

    start_bp = local_idx * bin_size
    end_bp   = start_bp + bin_size

    if chr_idx == RDNA_CHR_IDX:
        if end_bp > RDNA_START_BP and start_bp < RDNA_FULL_END_BP:
            return "rdna"

    if start_bp <= CEN_POS_BP[chr_idx] < end_bp:
        return "cen"

    return "dna"


def build_chromatin_arrays(bin_size: int, n_extra_rdna: int = 0):
    """
    Build ordered arrays describing all chromatin beads.

    The reference genome collapses the rDNA tandem array to a single copy on
    chr XII.  `n_extra_rdna` additional rDNA beads are inserted in-line into
    the chr XII chain at the start of the reference rDNA cluster, so the full
    tandem array is one contiguous backbone (no separate floating chain).

    Returns
    -------
    typeid   : ndarray (N,)   int, index into BEAD_TYPES
    chr_id   : ndarray (N,)   int, chromosome index for each bead
    l_poly   : list[int]      beads per chromosome (chr XII includes extras)
    cen_ids  : ndarray (16,)  global index of each centromere bead
    telo_ids : ndarray (32,)  global index of telomere beads (5' then 3' per chr)
    rdna_ids : ndarray        global indices of all rdna beads
    """
    type_map = {t: i for i, t in enumerate(BEAD_TYPES)}

    typeid   = []
    chr_id   = []
    l_poly   = []
    cen_ids  = np.zeros(N_CHR, dtype=np.int32)
    telo_ids = np.zeros(2 * N_CHR, dtype=np.int32)
    rdna_ids = []

    rdna_insert_local = max(1, RDNA_START_BP // bin_size)

    g = 0
    for c in range(N_CHR):
        n = chr_n_beads(c, bin_size)
        n_extra_here = n_extra_rdna if c == RDNA_CHR_IDX else 0
        l_poly.append(n + n_extra_here)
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

            if n_extra_here and i == rdna_insert_local:
                for _ in range(n_extra_here):
                    typeid.append(type_map["rdna"])
                    chr_id.append(c)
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