from __future__ import annotations

import hoomd.md
import numpy as np
from tqdm import tqdm


class DisplayBar(hoomd.custom.Action):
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
        self._tqdm.update(min(self.update_period, self.n - self._tqdm.n))


class NucleolarField(hoomd.md.force.Custom):
    """
    Soft restoring field for nucleolar particles outside a clipped ellipsoid.

    U(p) = 0.5 * k * max(0, q(p) - 1)^2
    q(p) = sum_i ((p_i - center_i) / axis_i)^2

    The field is zero inside the ellipsoid. It does not create a hard wall; it
    only prevents the rDNA/scaffold phase from collapsing into an unconstrained
    sphere or leaking away from the anti-SPB nucleolar compartment.
    """

    def __init__(self, k, center, axes, target_typeids):
        super().__init__(aniso=False)
        self.k = float(k)
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.axes = np.asarray(axes, dtype=np.float64).reshape(3)
        self.target_typeids = np.asarray(list(target_typeids), dtype=np.int32)
        if np.any(self.axes <= 0.0):
            raise ValueError(f"NucleolarField axes must be > 0; got {self.axes}")

    def set_forces(self, timestep):
        with self.cpu_local_force_arrays as arrays:
            arrays.force[:] = 0.0
            arrays.potential_energy[:] = 0.0
            if self.k <= 0.0:
                return

            with self._state.cpu_local_snapshot as snap:
                pos = np.array(snap.particles.position, copy=True)
                tid = np.array(snap.particles.typeid, copy=True)

            mask = np.isin(tid, self.target_typeids)
            if not mask.any():
                return

            d_all = (pos[mask] - self.center) / self.axes
            q_all = np.sum(d_all * d_all, axis=1)
            outside = q_all > 1.0
            if not outside.any():
                return

            d_out = d_all[outside]
            q_out = q_all[outside]
            grad_q = 2.0 * d_out / self.axes
            amp = -self.k * (q_out - 1.0)
            f_out = amp[:, None] * grad_q
            u_out = 0.5 * self.k * (q_out - 1.0) ** 2

            local_idx = np.where(mask)[0][outside]
            arrays.force[local_idx] = f_out
            arrays.potential_energy[local_idx] = u_out


class NucleolusExclusionField(hoomd.md.force.Custom):
    """
    Soft ellipsoidal exclusion field for non-nucleolar chromatin.

    This field is the complement of NucleolarField. It penalizes selected
    particles only when they enter the nucleolar ellipsoid:

        U(p) = 0.5 * k * max(0, 1 - q(p))^2
        q(p) = sum_i ((p_i - center_i) / axis_i)^2

    It is intended for scaffold-free or hybrid nucleolus models where the
    nucleolus is represented as a physical excluded volume without filling the
    compartment with non-genomic particles. The force is zero outside the
    ellipsoid and points outward for particles inside it.
    """

    def __init__(self, k, center, axes, target_typeids):
        super().__init__(aniso=False)
        self.k = float(k)
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.axes = np.asarray(axes, dtype=np.float64).reshape(3)
        self.target_typeids = np.asarray(list(target_typeids), dtype=np.int32)
        if np.any(self.axes <= 0.0):
            raise ValueError(f"NucleolusExclusionField axes must be > 0; got {self.axes}")

    def set_forces(self, timestep):
        with self.cpu_local_force_arrays as arrays:
            arrays.force[:] = 0.0
            arrays.potential_energy[:] = 0.0
            if self.k <= 0.0:
                return

            with self._state.cpu_local_snapshot as snap:
                pos = np.array(snap.particles.position, copy=True)
                tid = np.array(snap.particles.typeid, copy=True)

            mask = np.isin(tid, self.target_typeids)
            if not mask.any():
                return

            d_all = (pos[mask] - self.center) / self.axes
            q_all = np.sum(d_all * d_all, axis=1)
            inside = q_all < 1.0
            if not inside.any():
                return

            d_in = d_all[inside]
            q_in = q_all[inside]
            grad_q = 2.0 * d_in / self.axes

            # U = 0.5 * k * (1 - q)^2 for q < 1
            # F = -dU/dx = k * (1 - q) * grad(q), pointing outward.
            amp = self.k * (1.0 - q_in)
            f_in = amp[:, None] * grad_q
            u_in = 0.5 * self.k * (1.0 - q_in) ** 2

            local_idx = np.where(mask)[0][inside]
            arrays.force[local_idx] = f_in
            arrays.potential_energy[local_idx] = u_in


class TelomerePeripheralField(hoomd.md.force.Custom):
    """
    Weak outward radial restoring force on telomeres that drift too far inward.

    This models the mitotic/interphase tendency of budding-yeast telomeres to be
    enriched near the nuclear periphery without pinning every telomere to a fixed
    membrane site. The force is zero once r >= target_radius.
    """

    def __init__(self, k, target_radius, target_typeids):
        super().__init__(aniso=False)
        self.k = float(k)
        self.target_radius = float(target_radius)
        self.target_typeids = np.asarray(list(target_typeids), dtype=np.int32)
        if self.target_radius <= 0.0:
            raise ValueError("target_radius must be > 0")

    def set_forces(self, timestep):
        with self.cpu_local_force_arrays as arrays:
            arrays.force[:] = 0.0
            arrays.potential_energy[:] = 0.0
            if self.k <= 0.0:
                return

            with self._state.cpu_local_snapshot as snap:
                pos = np.array(snap.particles.position, copy=True)
                tid = np.array(snap.particles.typeid, copy=True)

            mask = np.isin(tid, self.target_typeids)
            if not mask.any():
                return

            p = pos[mask]
            r = np.linalg.norm(p, axis=1)
            inside = r < self.target_radius
            if not inside.any():
                return

            p_in = p[inside]
            r_in = r[inside]
            safe_r = np.maximum(r_in, 1.0e-12)
            direction = p_in / safe_r[:, None]
            dr = self.target_radius - r_in
            f_out = self.k * dr[:, None] * direction
            u_out = 0.5 * self.k * dr * dr

            local_idx = np.where(mask)[0][inside]
            arrays.force[local_idx] = f_out
            arrays.potential_energy[local_idx] = u_out
