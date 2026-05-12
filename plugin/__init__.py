"""Native ellipsoidal confinement + spherical wall forces for HOOMD-blue.

Two compiled forces exposed here:

    EllipsoidConfinement   drop-in replacement for the deprecated Python
                            nucleus.custom.NuclearFields. Soft anchor+exclusion
                            relative to an ellipsoid quadric.

    SphericalWallLJ        drop-in replacement for hoomd.md.external.wall.\
                            ForceShiftedLJ on a single inner sphere. Same math
                            (force-shifted LJ with per-type sigma/epsilon/r_cut)
                            but a tight C++ inner loop instead of HOOMD's
                            templated EvaluatorWalls pipeline; ~5x faster on
                            the project's beadcount.

Usage in run.py:

    from hoomd_ellipsoid import EllipsoidConfinement, SphericalWallLJ
"""

from __future__ import annotations

import hoomd
from hoomd.md.force import Force

from . import _ellipsoid


class EllipsoidConfinement(Force):
    """Soft ellipsoidal confinement force.

    Two contributions, both gated by the dimensionless quadric

        q = sum_i ((p_i - center_i) / axes_i)^2

    1. Anchor (active when q > 1, applied to ``nucleolar_typeids``):
            U = 0.5 * nucleolar_k * (q - 1)^2  -> force points inward.

    2. Exclusion (active when q < 1, applied to ``exclusion_typeids``):
            U = 0.5 * exclusion_k * (1 - q)^2  -> force points outward.

    Parameters
    ----------
    center : (3,) array-like
        Ellipsoid center in simulation (sigma) units.
    axes : (3,) array-like
        Semi-axis lengths (a, b, c).
    nucleolar_k : float, optional
        Anchor stiffness (>= 0). Default 0 (anchor disabled).
    nucleolar_typeids : sequence[int], optional
        Particle type indices that feel the anchor.
    exclusion_k : float, optional
        Exclusion stiffness (>= 0). Default 0 (exclusion disabled).
    exclusion_typeids : sequence[int], optional
        Particle type indices that feel the exclusion.
    """

    def __init__(
        self,
        center,
        axes,
        nucleolar_k: float = 0.0,
        nucleolar_typeids=(),
        exclusion_k: float = 0.0,
        exclusion_typeids=(),
    ):
        super().__init__()
        self._center = [float(v) for v in center]
        self._axes = [float(v) for v in axes]
        self._nucleolar_k = float(nucleolar_k)
        self._exclusion_k = float(exclusion_k)
        self._nucleolar_typeids = [int(t) for t in nucleolar_typeids]
        self._exclusion_typeids = [int(t) for t in exclusion_typeids]
        if len(self._center) != 3 or len(self._axes) != 3:
            raise ValueError("center and axes must each have length 3")

    def _attach_hook(self):
        # Pick CPU or GPU implementation based on the simulation device.
        on_gpu = isinstance(self._simulation.device, hoomd.device.GPU)
        if on_gpu and hasattr(_ellipsoid, "EllipsoidConfinementForceGPU"):
            cls = _ellipsoid.EllipsoidConfinementForceGPU
        else:
            cls = _ellipsoid.EllipsoidConfinementForce
        self._cpp_obj = cls(
            self._simulation.state._cpp_sys_def,
            self._center,
            self._axes,
            self._nucleolar_k,
            self._nucleolar_typeids,
            self._exclusion_k,
            self._exclusion_typeids,
        )
        super()._attach_hook()


class SphericalWallLJ(Force):
    """Inner-sphere force-shifted LJ wall, per particle type.

    Identical force/energy as ``hoomd.md.external.wall.ForceShiftedLJ`` on a
    single ``hoomd.wall.Sphere(radius=R, inside=True, open=False)`` with
    per-type ``(epsilon, sigma, r_cut)`` params. Implemented as a custom
    ForceCompute so that the per-particle loop is a tight C++ loop over
    precomputed per-typeid parameters instead of HOOMD's generic templated
    wall machinery, which dominates the non-pair force time for this project.

    Parameters
    ----------
    radius : float
        Inner-sphere radius (sigma units). The wall is centered at the origin.
    epsilon : sequence[float], length N_types
        Per-type LJ epsilon. Zero disables this type.
    sigma : sequence[float], length N_types
        Per-type LJ sigma (must be > 0 even when epsilon=0).
    r_cut : sequence[float], length N_types
        Per-type cutoff distance. Zero disables this type.

    Notes
    -----
    - Type indices are positional; pass values aligned with
      ``BEAD_TYPES`` from ``nucleus.genome``.
    - Virial is not written (the project does not use NPT or pressure
      diagnostics from the wall). The energy is written to ``force[i].w``
      using HOOMD's force-shifted LJ convention (same as ForceShiftedLJ).
    - Does not handle ``r_extrap``: the project's particles never sit on the
      wall, and the build phase already enforces this.
    """

    def __init__(self, radius, epsilon, sigma, r_cut):
        super().__init__()
        self._radius = float(radius)
        self._epsilon = [float(v) for v in epsilon]
        self._sigma = [float(v) for v in sigma]
        self._r_cut = [float(v) for v in r_cut]
        if not (len(self._epsilon) == len(self._sigma) == len(self._r_cut)):
            raise ValueError("epsilon / sigma / r_cut must have the same length")
        if self._radius <= 0.0:
            raise ValueError("radius must be > 0")

    def _attach_hook(self):
        on_gpu = isinstance(self._simulation.device, hoomd.device.GPU)
        if on_gpu and hasattr(_ellipsoid, "SphericalWallLJForceGPU"):
            cls = _ellipsoid.SphericalWallLJForceGPU
        else:
            cls = _ellipsoid.SphericalWallLJForce
        self._cpp_obj = cls(
            self._simulation.state._cpp_sys_def,
            self._radius,
            self._epsilon,
            self._sigma,
            self._r_cut,
        )
        super()._attach_hook()


__all__ = ["EllipsoidConfinement", "SphericalWallLJ"]
