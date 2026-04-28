from __future__ import annotations

import hoomd.md
import numpy as np
from tqdm import tqdm


class DisplayBar(hoomd.custom.Action):
    """Small tqdm progress bar updated by a HOOMD CustomUpdater."""

    def __init__(self, n, update_period):
        self.n = int(n)
        self.update_period = int(update_period)
        self._tqdm = tqdm(
            total=self.n,
            position=0,
            desc="Simulation",
            leave=True,
            colour="yellow",
            bar_format="{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}",
        )

    def act(self, timestep):
        remaining = self.n - self._tqdm.n
        if remaining > 0:
            self._tqdm.update(min(self.update_period, remaining))


class NuclearFields(hoomd.md.force.Custom):
    """
    Combined soft nucleolar-geometry Custom force.

    Contributions
    -------------
    nucleolar anchor
        Applied to rDNA and optionally nucleolar scaffold beads.
        Non-zero only outside the nucleolar ellipsoid.

            U = 0.5 * k * max(0, q - 1)^2
            q = sum_i ((p_i - center_i) / axis_i)^2

    nucleolus exclusion
        Applied to non-nucleolar chromatin in nucleole_type='field' mode.
        Non-zero only inside the nucleolar ellipsoid.

            U = 0.5 * k * max(0, 1 - q)^2

    Telomere confinement is NOT a field anymore: telomeres run on a
    hoomd.md.manifold.Sphere with rattle integrators, which is GPU-native
    and exact (no soft penalty drift).
    """

    def __init__(
        self,
        center,
        axes,
        nucleolar_k=0.0,
        nucleolar_typeids=(),
        exclusion_k=0.0,
        exclusion_typeids=(),
    ):
        super().__init__(aniso=False)

        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.axes = np.asarray(axes, dtype=np.float64).reshape(3)
        if np.any(self.axes <= 0.0):
            raise ValueError(f"NuclearFields axes must be > 0; got {self.axes}")

        # Precompute inverse axes. This avoids repeated divisions in the hot path.
        self.inv_axes = 1.0 / self.axes

        self.nucleolar_k = float(nucleolar_k)
        self.exclusion_k = float(exclusion_k)

        if self.nucleolar_k < 0.0:
            raise ValueError("nucleolar_k must be >= 0")
        if self.exclusion_k < 0.0:
            raise ValueError("exclusion_k must be >= 0")

        # Small stable arrays. These are safe to cache.
        self._nuc_typeids = np.asarray(list(nucleolar_typeids), dtype=np.int32)
        self._exclusion_typeids = np.asarray(list(exclusion_typeids), dtype=np.int32)

    def set_forces(self, timestep):
        """Compute the combined force (recomputed every HOOMD force evaluation)."""
        with self.cpu_local_force_arrays as arrays:
            arrays.force[:] = 0.0
            arrays.potential_energy[:] = 0.0

            # No copy: we only read these arrays inside the snapshot context.
            # This avoids an unnecessary full position/typeid copy each call.
            with self._state.cpu_local_snapshot as snap:
                pos = np.asarray(snap.particles.position)
                tid = np.asarray(snap.particles.typeid)

                if self.nucleolar_k > 0.0 and self._nuc_typeids.size:
                    self._apply_nucleolar_anchor(arrays, pos, tid)

                if self.exclusion_k > 0.0 and self._exclusion_typeids.size:
                    self._apply_nucleolus_exclusion(arrays, pos, tid)

    def _apply_nucleolar_anchor(self, arrays, pos, tid):
        """Pull nucleolar particles back inside the ellipsoid."""
        idx = np.flatnonzero(np.isin(tid, self._nuc_typeids))
        if idx.size == 0:
            return

        d = (pos[idx] - self.center) * self.inv_axes
        q = np.einsum("ij,ij->i", d, d, optimize=True)

        outside = q > 1.0
        if not np.any(outside):
            return

        sub = idx[outside]
        d_out = d[outside]
        q_out = q[outside]
        excess = q_out - 1.0

        grad_q = 2.0 * d_out * self.inv_axes
        amp = -self.nucleolar_k * excess

        arrays.force[sub] += amp[:, None] * grad_q
        arrays.potential_energy[sub] += 0.5 * self.nucleolar_k * excess * excess

    def _apply_nucleolus_exclusion(self, arrays, pos, tid):
        """Push selected chromatin particles out of the nucleolar ellipsoid."""
        idx = np.flatnonzero(np.isin(tid, self._exclusion_typeids))
        if idx.size == 0:
            return

        d = (pos[idx] - self.center) * self.inv_axes
        q = np.einsum("ij,ij->i", d, d, optimize=True)

        inside = q < 1.0
        if not np.any(inside):
            return

        sub = idx[inside]
        d_in = d[inside]
        q_in = q[inside]
        penetration = 1.0 - q_in

        grad_q = 2.0 * d_in * self.inv_axes
        amp = self.exclusion_k * penetration

        arrays.force[sub] += amp[:, None] * grad_q
        arrays.potential_energy[sub] += 0.5 * self.exclusion_k * penetration * penetration

