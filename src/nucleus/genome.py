"""
S. cerevisiae R64 genome reference data.

All genomic coordinates are in base pairs (bp), 0-indexed from chromosome start.
Sources:
  - Chromosome lengths & centromere positions: SGD R64-4-1 (saccharomyces.org)
  - rDNA locus: Petes 1979, Woolford & Warner 1991
  - Telomere anchoring: Gotta et al. 1996
  - Centromere-SPB attachment: Guacci et al. 1997, Jin et al. 1998

This module has NO HOOMD dependency — pure NumPy/Python.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# Reference genome data (R64-4-1)
# ──────────────────────────────────────────────────────────────────────────────

# Chromosome lengths in bp (16 chromosomes, sorted I→XVI)
CHROM_LENGTHS_BP: List[int] = [
    230_218,   # Chr I
    813_184,   # Chr II
    316_620,   # Chr III  ← contains MAT, HML, HMR (HR model)
    1_531_933, # Chr IV   ← longest chromosome
    576_874,   # Chr V
    270_161,   # Chr VI
    1_090_940, # Chr VII
    562_643,   # Chr VIII
    439_888,   # Chr IX
    745_751,   # Chr X
    666_816,   # Chr XI
    1_078_177, # Chr XII  ← contains rDNA / nucleolus
    924_431,   # Chr XIII
    784_333,   # Chr XIV
    1_091_291, # Chr XV
    948_066,   # Chr XVI
]
N_CHROMOSOMES: int = 16

# Centromere midpoint positions in bp (SGD CEN1–CEN16 annotations, midpoint of CEN element).
# S. cerevisiae has point centromeres (~125 bp), precisely defined.
# In G2, all centromeres are tethered to the SPB via kinetochore microtubules.
CENTROMERE_POS_BP: List[int] = [
    151_465,  # CEN1
    238_207,  # CEN2
    114_385,  # CEN3
    449_711,  # CEN4
    151_987,  # CEN5
    148_510,  # CEN6
    496_920,  # CEN7
    105_586,  # CEN8
    355_629,  # CEN9
    436_307,  # CEN10
    440_129,  # CEN11
    150_828,  # CEN12
    268_031,  # CEN13
    628_758,  # CEN14
    326_584,  # CEN15
    555_957,  # CEN16
]

# rDNA locus on Chr XII (0-indexed chromosome 11).
# The ~150 tandem repeats (9.1 kb each ≈ 1.4 Mb total) form the nucleolus.
# In the reference genome, the rDNA is compacted on the right arm of Chr XII.
# We model the full right arm post-CEN12 as rDNA-type beads.
RDNA_CHR_IDX: int = 11         # Chr XII (0-indexed)
RDNA_START_BP: int = 451_418   # approximate start of rDNA array (right of CEN12)
RDNA_END_BP:   int = 1_078_177 # extends to the right telomere

# Bead type names — must match HOOMD particle type strings in the snapshot.
BEAD_TYPES = ["bead", "centromere", "telomere", "rDNA", "spb"]


# ──────────────────────────────────────────────────────────────────────────────
# Derived geometry helpers
# ──────────────────────────────────────────────────────────────────────────────

def chrom_n_beads(chrom_idx: int, bin_size: int) -> int:
    """Number of beads for chromosome chrom_idx at given bin_size (bp/bead)."""
    return max(1, CHROM_LENGTHS_BP[chrom_idx] // bin_size)


def total_n_beads(bin_size: int) -> int:
    """Total chromatin bead count across all 16 chromosomes (excludes SPB bead)."""
    return sum(chrom_n_beads(i, bin_size) for i in range(N_CHROMOSOMES))


def get_bead_type(chrom_idx: int, bead_idx: int, n_beads_chrom: int, bin_size: int) -> str:
    """
    Determine the biological type of a bead from its chromosomal position.

    Priority order (a bead can only have one type):
      telomere  > rDNA  > centromere  > bead

    The telomere check takes priority so that the CEN12 bead, if it happened to
    overlap an arm end, is still labelled as telomere (very unlikely at 5 kb).
    """
    bead_start_bp = bead_idx * bin_size
    bead_end_bp   = bead_start_bp + bin_size

    # Telomere: first or last bead of the chromosome
    if bead_idx == 0 or bead_idx == n_beads_chrom - 1:
        return "telomere"

    # rDNA on Chr XII right arm
    if chrom_idx == RDNA_CHR_IDX:
        overlap_start = max(bead_start_bp, RDNA_START_BP)
        overlap_end   = min(bead_end_bp,   RDNA_END_BP)
        if overlap_end > overlap_start:
            return "rDNA"

    # Centromere: bead whose window covers the annotated CEN midpoint
    cen_bp = CENTROMERE_POS_BP[chrom_idx]
    if bead_start_bp <= cen_bp < bead_end_bp:
        return "centromere"

    return "bead"


@dataclass
class BeadMetadata:
    """
    Complete metadata for every bead in the simulation snapshot.

    Attributes
    ----------
    global_idx      : int             global bead index in the HOOMD snapshot
    chrom_idx       : int             chromosome index (0-15)
    local_bead_idx  : int             position within chromosome (0-indexed)
    bead_type       : str             one of BEAD_TYPES
    genomic_bin     : int             bin index for Hi-C matrix construction
                                      (same for all beads of the same chromosome
                                       and local position)
    """
    global_idx:     int
    chrom_idx:      int
    local_bead_idx: int
    bead_type:      str
    genomic_bin:    int  # flat index into the genome-wide Hi-C matrix


def build_bead_table(bin_size: int) -> List[BeadMetadata]:
    """
    Build the complete ordered list of BeadMetadata for all chromatin beads.

    The SPB particle is NOT included here — it is appended separately in build.py.
    Ordering: chromosomes I→XVI, beads 5'→3' within each chromosome.

    Parameters
    ----------
    bin_size : int
        Resolution in bp per bead.

    Returns
    -------
    list of BeadMetadata, length = total_n_beads(bin_size)
    """
    table: List[BeadMetadata] = []
    global_idx = 0
    # Cumulative bin offset: each chromosome starts its bins from 0 within that
    # chromosome, but for a genome-wide flat Hi-C matrix we need an offset.
    bin_offset = 0

    for chrom_idx in range(N_CHROMOSOMES):
        n = chrom_n_beads(chrom_idx, bin_size)
        for local_idx in range(n):
            btype = get_bead_type(chrom_idx, local_idx, n, bin_size)
            table.append(BeadMetadata(
                global_idx     = global_idx,
                chrom_idx      = chrom_idx,
                local_bead_idx = local_idx,
                bead_type      = btype,
                genomic_bin    = bin_offset + local_idx,
            ))
            global_idx += 1
        bin_offset += n

    return table


def bead_table_arrays(table: List[BeadMetadata]):
    """
    Extract numpy arrays from the bead table for fast indexing.

    Returns
    -------
    global_bin  : np.ndarray (N,)   flat genomic bin for each bead
    chrom_ids   : np.ndarray (N,)   chromosome index for each bead
    type_ids    : np.ndarray (N,)   integer type id (index into BEAD_TYPES)
    """
    type_map = {t: i for i, t in enumerate(BEAD_TYPES)}
    n = len(table)
    global_bin = np.array([b.genomic_bin for b in table], dtype=np.int32)
    chrom_ids  = np.array([b.chrom_idx   for b in table], dtype=np.int32)
    type_ids   = np.array([type_map[b.bead_type] for b in table], dtype=np.int32)
    return global_bin, chrom_ids, type_ids


def get_index_groups(table: List[BeadMetadata]):
    """
    Return index arrays for each bead type — used to configure HOOMD filters
    and force parameters.

    Returns
    -------
    dict mapping bead_type str → np.ndarray of global indices
    """
    groups = {t: [] for t in BEAD_TYPES}
    for b in table:
        groups[b.bead_type].append(b.global_idx)
    return {k: np.array(v, dtype=np.int32) for k, v in groups.items()}


def get_centromere_indices(table: List[BeadMetadata]) -> np.ndarray:
    """One centromere bead per chromosome — used to build SPB tether bonds."""
    return np.array([b.global_idx for b in table if b.bead_type == "centromere"],
                    dtype=np.int32)


def n_genomic_bins(bin_size: int) -> int:
    """Total number of genomic bins (= total chromatin beads, used for Hi-C matrix size)."""
    return total_n_beads(bin_size)
