"""
Force field setup for the mitotic yeast nucleus polymer model.

Force inventory
---------------
1. FENE + WCA backbone bonds       → chain connectivity + local excluded volume
2. ForceShiftedLJ pairwise         → global excluded volume (WCA for all)
                                      + rDNA self-attraction (full LJ for rDNA–rDNA)
3. Harmonic angles                 → bending rigidity (persistence length)
4. Sphere wall                     → nuclear envelope confinement
5. Harmonic centromere–SPB bond    → kinetochore microtubule attachment (Rabl)

There is intentionally NO explicit telomere–wall potential here: telomere
confinement is handled by the RATTLE manifold constraint in simulate.py,
exactly as in hoomd-meiosis.

References
----------
Kremer & Grest 1990 (FENE polymer model)
Guacci et al. 1997 / Jin et al. 1998 (centromere–SPB tethering)
Gotta et al. 1996 (telomere–nuclear envelope anchoring)
Jorgensen et al. 2007 (nuclear radius, yeast)
"""

from __future__ import annotations

import numpy as np
import hoomd
import hoomd.md

from .genome import BEAD_TYPES
from .protocol import Protocol


def setup_forces(
    sim: hoomd.Simulation,
    ptc: Protocol,
    groups: dict,
) -> list:
    """
    Configure and return all HOOMD force objects for the production run.

    Parameters
    ----------
    sim    : hoomd.Simulation  (needed for neighbor-list context)
    ptc    : Protocol          (all physics parameters)
    groups : dict              bead_type → global index array (from build.py)

    Returns
    -------
    list of HOOMD force objects, ready to pass to the integrator.
    """
    forces = []

    forces.append(_fene_bonds(ptc))
    forces.append(_pairwise_lj(ptc))
    forces.append(_harmonic_angles(ptc))
    forces.append(_sphere_wall(ptc))
    # The centromere–SPB harmonic bond is already encoded in the GSD snapshot
    # as a "cen_spb" bond type — it only needs a potential assigned here.
    forces.append(_cen_spb_bond(ptc))

    return forces


def setup_forces_soft(
    sim: hoomd.Simulation,
    ptc: Protocol,
    groups: dict,
) -> list:
    """
    Soft-force variant for FIRE pre-relaxation.

    Replaces the divergent WCA pair potential with a smooth Gaussian
    repulsion that is bounded at r=0. This lets FIRE remove steric
    overlaps from a randomly-placed initial configuration without the
    huge force spikes (and resulting bond stretching) that WCA produces
    when beads start within ~σ of each other.

    All other forces (FENE bonds, harmonic bonds/angles, sphere wall)
    are kept identical to the production setup.
    """
    forces = []

    forces.append(_fene_bonds(ptc))
    forces.append(_pairwise_gauss(ptc))   # ← soft replacement for WCA
    forces.append(_harmonic_angles(ptc))
    forces.append(_sphere_wall(ptc))
    forces.append(_cen_spb_bond(ptc))

    return forces


# ──────────────────────────────────────────────────────────────────────────────
# Soft Gaussian pair (FIRE pre-relaxation only)
# ──────────────────────────────────────────────────────────────────────────────

def _pairwise_gauss(ptc: Protocol) -> hoomd.md.pair.DPDConservative:
    """
    Soft linear repulsive pair potential for FIRE only (DPDConservative form).

    U(r) = 0.5 A r_c (1 − r/r_c)²,   F(r) = A (1 − r/r_c),   for r < r_c.

    Crucially, F(r=0) = A is *finite and maximal* at the origin — unlike a
    Gaussian, which has zero force at r=0 and so cannot push apart pairs that
    are essentially on top of each other (bridge-walk construction can produce
    these). With A ~ 100 kT/σ and r_c = 2^(1/6) σ, even maximally-overlapped
    pairs are pushed past σ within a handful of FIRE blocks.
    """
    r_cut = ptc.lj_sigma * 2 ** (1 / 6)

    nlist = hoomd.md.nlist.Cell(buffer=0.4)
    dpd   = hoomd.md.pair.DPDConservative(nlist=nlist, default_r_cut=r_cut)

    type_pairs = [
        (BEAD_TYPES[i], BEAD_TYPES[j])
        for i in range(len(BEAD_TYPES))
        for j in range(i, len(BEAD_TYPES))
    ]
    for t1, t2 in type_pairs:
        dpd.params[(t1, t2)] = dict(A=100.0)
        dpd.r_cut[(t1, t2)]  = r_cut

    return dpd


# ──────────────────────────────────────────────────────────────────────────────
# 1. FENE bonds (chain connectivity)
# ──────────────────────────────────────────────────────────────────────────────

def _fene_bonds(ptc: Protocol) -> hoomd.md.bond.FENEWCA:
    """
    Finitely Extensible Nonlinear Elastic bond (Kremer-Grest model).

    U_FENE(r) = -0.5 K R0² ln(1 - (r/R0)²)

    The WCA term in FENEWCA is set to epsilon_wca=0 because pairwise excluded
    volume is handled globally by the ForceShiftedLJ pair potential.
    This avoids double-counting and is the standard approach for bead-spring
    polymer simulations in HOOMD.

    "backbone" bonds  : inter-bead connectivity along each chromosome arm
    "cen_spb" bonds   : centromere→SPB tether (handled by _cen_spb_bond)
    """
    fene = hoomd.md.bond.FENEWCA()

    fene.params["backbone"] = dict(
        k       = ptc.k_fene,   # kT/σ² — stiffness (30 is standard Kremer-Grest)
        r0      = ptc.r0_fene,  # σ     — max extension (1.5 σ = 50% beyond equilibrium)
        epsilon = 0.0,           # WCA off: pair potential handles excluded volume
        sigma   = ptc.lj_sigma,
        delta   = 0.0,
    )
    # cen_spb bonds are handled by the Harmonic bond potential; set k=0 here to disable FENE on them.
    # r0 must be larger than any possible cen-SPB distance (HOOMD enforces r < r0 even when k=0).
    # Use 10 × nucleus_radius as a safe upper bound.
    fene.params["cen_spb"] = dict(
        k       = 0.0,
        r0      = 10.0 * ptc.nucleus_radius,
        epsilon = 0.0,
        sigma   = ptc.lj_sigma,
        delta   = 0.0,
    )

    return fene


# ──────────────────────────────────────────────────────────────────────────────
# 2. Pairwise LJ (WCA + nucleolus attraction)
# ──────────────────────────────────────────────────────────────────────────────

def _pairwise_lj(ptc: Protocol) -> hoomd.md.pair.ForceShiftedLJ:
    """
    ForceShiftedLJ for all non-bonded bead pairs.

    Default (WCA): r_cut = 2^(1/6) σ → purely repulsive.
    rDNA–rDNA:     r_cut = r_cut_nucleolus → includes the attractive LJ well,
                   driving nucleolus phase separation.

    ForceShiftedLJ shifts the *force* (not potential) to zero at r_cut,
    giving a smooth force profile without discontinuities.

    The neighbor list cell width (buffer=0.4 σ) should be tuned if simulations
    are slow due to excessive neighbor list rebuilds.
    """
    nlist = hoomd.md.nlist.Cell(buffer=0.4)

    lj = hoomd.md.pair.ForceShiftedLJ(nlist=nlist, default_r_cut=ptc.wca_r_cut)

    # Build all type×type combinations
    type_pairs = [
        (BEAD_TYPES[i], BEAD_TYPES[j])
        for i in range(len(BEAD_TYPES))
        for j in range(i, len(BEAD_TYPES))
    ]

    for t1, t2 in type_pairs:
        if t1 == "spb" or t2 == "spb":
            # SPB is effectively frozen (huge mass) — but we still need
            # excluded volume with chromatin to prevent overlap.
            lj.params[(t1, t2)] = dict(epsilon=ptc.lj_epsilon, sigma=ptc.lj_sigma)
            lj.r_cut[(t1, t2)]  = ptc.wca_r_cut
        elif t1 == "rDNA" and t2 == "rDNA":
            # rDNA self-attraction: full LJ (attractive well included).
            # epsilon_nucleolus > 1 kT drives nucleolus phase separation.
            # The cutoff must exceed 2^(1/6) σ to expose the attractive region.
            lj.params[(t1, t2)] = dict(epsilon=ptc.epsilon_nucleolus, sigma=ptc.lj_sigma)
            lj.r_cut[(t1, t2)]  = ptc.r_cut_nucleolus
        else:
            # All other pairs: standard WCA (repulsive only)
            lj.params[(t1, t2)] = dict(epsilon=ptc.lj_epsilon, sigma=ptc.lj_sigma)
            lj.r_cut[(t1, t2)]  = ptc.wca_r_cut

    return lj


# ──────────────────────────────────────────────────────────────────────────────
# 3. Harmonic angles (bending rigidity)
# ──────────────────────────────────────────────────────────────────────────────

def _harmonic_angles(ptc: Protocol) -> hoomd.md.angle.Harmonic:
    """
    Harmonic bending potential along the backbone.

    U_angle(θ) = 0.5 K (θ − θ0)²

    θ0 = π (180°): straight chain at rest.
    K  = k_angle in kT: controls effective persistence length.

    Physical scaling: Lp = K × bond_length / kT.
    At K=2 kT and bond_length=1 σ: Lp ≈ 2 σ ≈ 60 nm at 5 kb/bead.

    This is the PRIMARY calibration parameter — tune k_angle until the
    simulated P(s) slope matches the experimental Hi-C P(s) curve.
    """
    angle = hoomd.md.angle.Harmonic()
    angle.params["backbone_angle"] = dict(
        k  = ptc.k_angle,
        t0 = ptc.theta0_angle_rad,  # pre-converted to radians in Protocol
    )
    return angle


# ──────────────────────────────────────────────────────────────────────────────
# 4. Sphere wall (nuclear envelope)
# ──────────────────────────────────────────────────────────────────────────────

def _sphere_wall(ptc: Protocol) -> hoomd.md.external.wall.LJ:
    """
    Confine all chromatin beads inside a spherical nuclear envelope.

    Uses a LJ93 (9-3) wall potential, which is smoother than LJ126 and prevents
    beads from escaping while still allowing close approach to the wall.

    Telomere beads will be further constrained by the RATTLE manifold in
    simulate.py — the wall just provides a backstop.

    The SPB bead sits outside the wall potential (it is already at the wall edge
    by construction and its high mass keeps it there).
    """
    sphere = hoomd.wall.Sphere(radius=ptc.nucleus_radius)
    wall   = hoomd.md.external.wall.LJ(walls=[sphere])

    # Parameters for chromatin–wall interaction
    # r_extrap > 0 linearises the potential below this distance, capping the
    # force at its value at r=r_extrap. This is essential because telomeres
    # are placed at R-0.5σ (0.5σ from the wall surface), where a bare LJ
    # potential gives ~10⁵ kT/σ forces and shreds the FENE backbone bonds.
    # With r_extrap=1σ, the maximum wall force is bounded at ~24 kT/σ.
    wall_params = dict(
        epsilon = ptc.lj_epsilon,
        sigma   = ptc.lj_sigma,
        r_cut   = ptc.lj_sigma * 2 ** (1 / 6),
        r_extrap= ptc.lj_sigma,
    )

    for btype in BEAD_TYPES:
        if btype == "spb":
            # SPB is outside the confining sphere — set epsilon=0 to disable.
            wall.params[(btype,)] = dict(epsilon=0.0, sigma=ptc.lj_sigma,
                                         r_cut=ptc.lj_sigma, r_extrap=0.0)
        else:
            wall.params[(btype,)] = wall_params

    return wall


# ──────────────────────────────────────────────────────────────────────────────
# 5. Centromere–SPB harmonic bond
# ──────────────────────────────────────────────────────────────────────────────

def _cen_spb_bond(ptc: Protocol) -> hoomd.md.bond.Harmonic:
    """
    Harmonic spring between each centromere bead and the SPB particle.

    U(r) = 0.5 K r²   (r0 = 0, so equilibrium is at the SPB position)

    Models the kinetochore microtubule attachment.
    In S. cerevisiae G2/mitosis, each of the 16 centromeres is tethered to
    the SPB by a single kinetochore microtubule (one microtubule per CEN).

    k_centromere controls the tether stiffness:
      - Too low  → centromeres disperse (lose Rabl configuration)
      - Too high → centromeres collapse on top of SPB (unphysical)
    Calibrate against FISH data: CEN–SPB distance ~200-400 nm.
    """
    harmonic = hoomd.md.bond.Harmonic()
    harmonic.params["cen_spb"] = dict(
        k  = ptc.k_centromere,  # kT/σ²
        r0 = 0.0,               # equilibrium at SPB position
    )
    # "backbone" must also be defined to avoid HOOMD parameter errors
    # (all bond types in the snapshot need a potential)
    harmonic.params["backbone"] = dict(k=0.0, r0=1.0)  # disabled — FENE handles backbone
    return harmonic