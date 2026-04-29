"""Native ellipsoidal confinement force for HOOMD-blue.

Drop-in replacement for nucleus.custom.NuclearFields, but compiled and
GPU-native. Same physics, no Python overhead in the hot path.

Usage in run.py:

    from hoomd_ellipsoid import EllipsoidConfinement
    nuclear = EllipsoidConfinement(
        center=ptc.nucleolus_center,
        axes=(ptc.nucleolus_a, ptc.nucleolus_b, ptc.nucleolus_c),
        nucleolar_k=ptc.nucleolar_field_k,
        nucleolar_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NUCLEOLAR_TYPES],
        exclusion_k=ptc.nucleolus_exclusion_k,
        exclusion_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NON_NUCLEOLAR_CHROMATIN_TYPES],
    )
    forces = [pair, walls, ..., nuclear]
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


__all__ = ["EllipsoidConfinement"]
