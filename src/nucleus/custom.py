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
    Combined soft nuclear-geometry Custom force.

    This class replaces the separate NucleolarField, NucleolusExclusionField
    and TelomerePeripheralField objects with one HOOMD Custom force.

    The goal is not to change the model. The goal is to reduce CPU overhead:
    one local snapshot read, one force buffer reset, and one Custom force call
    instead of three.

    Contributions
    -------------
    nucleolar anchor
        Applied to rDNA and optionally nucleolar scaffold beads.
        Non-zero only outside the nucleolar ellipsoid.

            U = 0.5 * k * max(0, q - 1)^2
            q = sum_i ((p_i - center_i) / axis_i)^2

        The force points inward.

    nucleolus exclusion
        Applied to non-nucleolar chromatin in nucleole_type='field' mode.
        Non-zero only inside the nucleolar ellipsoid.

            U = 0.5 * k * max(0, 1 - q)^2

        The force points outward.

    telomere peripheral field
        Applied to telomere beads.
        Non-zero only when r < target_radius.

            U = 0.5 * k * max(0, target_radius - r)^2

        The force points radially outward.
    """

    def __init__(
        self,
        center,
        axes,
        nucleolar_k=0.0,
        nucleolar_typeids=(),
        exclusion_k=0.0,
        exclusion_typeids=(),
        telomere_k=0.0,
        telomere_target_radius=0.0,
        telomere_typeids=(),
        period=1,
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
        self.telomere_k = float(telomere_k)
        self.telomere_target_radius = float(telomere_target_radius)

        if self.nucleolar_k < 0.0:
            raise ValueError("nucleolar_k must be >= 0")
        if self.exclusion_k < 0.0:
            raise ValueError("exclusion_k must be >= 0")
        if self.telomere_k < 0.0:
            raise ValueError("telomere_k must be >= 0")
        if self.telomere_k > 0.0 and self.telomere_target_radius <= 0.0:
            raise ValueError("telomere_target_radius must be > 0 when telomere_k > 0")

        self.period = int(period)
        if self.period < 1:
            raise ValueError(f"period must be >= 1; got {self.period}")

        # Small stable arrays. These are safe to cache.
        self._nuc_typeids = np.asarray(list(nucleolar_typeids), dtype=np.int32)
        self._exclusion_typeids = np.asarray(list(exclusion_typeids), dtype=np.int32)
        self._telo_typeids = np.asarray(list(telomere_typeids), dtype=np.int32)

        self._has_run_once = False

    def set_forces(self, timestep):
        """
        Compute the combined force.

        For period=1, forces are recomputed every HOOMD force evaluation.

        For period>1, the previous force buffer is intentionally left untouched
        on skipped steps. This is faster but approximate. Do not use period>1
        during FIRE minimization or for final validation.
        """
        if self._has_run_once and self.period > 1 and (int(timestep) % self.period) != 0:
            return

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

                if self.telomere_k > 0.0 and self._telo_typeids.size:
                    self._apply_telomere_periphery(arrays, pos, tid)

        self._has_run_once = True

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

    def _apply_telomere_periphery(self, arrays, pos, tid):
        """Apply a weak outward radial force on telomeres that are too central."""
        idx = np.flatnonzero(np.isin(tid, self._telo_typeids))
        if idx.size == 0:
            return

        p = pos[idx]
        r = np.linalg.norm(p, axis=1)

        inside = r < self.telomere_target_radius
        if not np.any(inside):
            return

        sub = idx[inside]
        p_in = p[inside]
        r_in = r[inside]

        safe_r = np.maximum(r_in, 1.0e-12)
        dr = self.telomere_target_radius - r_in
        direction = p_in / safe_r[:, None]

        arrays.force[sub] += self.telomere_k * dr[:, None] * direction
        arrays.potential_energy[sub] += 0.5 * self.telomere_k * dr * dr


# ---------------------------------------------------------------------------
# Backward-compatible wrappers
# ---------------------------------------------------------------------------
# These keep older run.py versions working. New code should instantiate
# NuclearFields directly through _make_custom_fields().
# ---------------------------------------------------------------------------

class NucleolarField(NuclearFields):
    """Backward-compatible wrapper around NuclearFields nucleolar anchor."""

    def __init__(self, k, center, axes, target_typeids):
        super().__init__(
            center=center,
            axes=axes,
            nucleolar_k=k,
            nucleolar_typeids=target_typeids,
            exclusion_k=0.0,
            telomere_k=0.0,
            period=1,
        )


class NucleolusExclusionField(NuclearFields):
    """Backward-compatible wrapper around NuclearFields nucleolus exclusion."""

    def __init__(self, k, center, axes, target_typeids):
        super().__init__(
            center=center,
            axes=axes,
            nucleolar_k=0.0,
            exclusion_k=k,
            exclusion_typeids=target_typeids,
            telomere_k=0.0,
            period=1,
        )


class TelomerePeripheralField(NuclearFields):
    """Backward-compatible wrapper around NuclearFields telomere field."""

    def __init__(self, k, target_radius, target_typeids):
        super().__init__(
            center=np.zeros(3, dtype=np.float64),
            axes=np.ones(3, dtype=np.float64),
            nucleolar_k=0.0,
            exclusion_k=0.0,
            telomere_k=k,
            telomere_target_radius=target_radius,
            telomere_typeids=target_typeids,
            period=1,
        )