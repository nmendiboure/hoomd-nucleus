import hoomd
import hoomd.md
import h5py
import numpy as np
from tqdm import tqdm


class DisplayBar(hoomd.custom.Action):
    def __init__(self, n, update_period):
        self.n = n
        self.update_period = update_period
        self._tqdm = tqdm(
            total=n,
            position=0,
            desc="Simulation",
            leave=True,
            colour="yellow",
            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}'
        )

    def act(self, timestep):
        self._tqdm.update(self.update_period)


class HDF5Writer(hoomd.custom.Action):
    def __init__(self, hdf5_path, properties, mode='w'):
        self.hdf5_file = h5py.File(hdf5_path, mode)
        self.force_contributors = {}
        self.properties = set(properties)
        frames = list(self.hdf5_file.keys())
        self._cur_frame = max(map(int, frames)) + 1 if frames else 0

    def add_force(self, **kwargs):
        for name, force in kwargs.items():
            self.force_contributors[name] = force
            self.properties.add(('particles', name))

    def _set_property(self, base_group, prop):
        if prop[0] == 'particles' and prop[1] in self.force_contributors:
            force_name = prop[1]
            force = self.force_contributors[force_name]
            if hasattr(force, 'forces'):
                data = force.forces
            else:
                raise ValueError(f"Force '{force_name}' does not have 'forces' attribute.")
        else:
            data = self._state.get_snapshot()
            for name in prop:
                data = getattr(data, name)

        group = base_group
        for name in prop[:-1]:
            group = group.require_group(name)
        group.create_dataset(prop[-1], data=data)

    def act(self, timestep):
        snap = self._state.get_snapshot()
        if snap.communicator.rank != 0:
            return
        new_frame = self.hdf5_file.create_group(str(self._cur_frame))
        self._cur_frame += 1
        for prop in self.properties:
            self._set_property(new_frame, prop)

    def __del__(self):
        try:
            self.hdf5_file.close()
        except Exception:
            pass


class NucleolarField(hoomd.md.force.Custom):
    """
    Soft restoring force on selected bead types when they exit a target
    ellipsoidal region centred at `center` with half-axes `axes`.

    Potential per particle:
        U(p) = (k/2) * max(0, q(p) - 1) ** 2
    with
        q(p) = sum_i ((p_i - c_i) / a_i) ** 2.

    Force on selected particles with q > 1:
        F(p) = -k * (q - 1) * grad q,   grad q = 2 (p - c) / a^2.

    Particles inside the ellipsoid (q < 1) feel zero force / energy. Used to
    keep the nucleolar phase (rDNA + nuc_scaffold) anchored to the target
    geometry against the natural tendency of isotropic LJ attraction to
    relax into a sphere.

    Parameters
    ----------
    k               : float, spring constant
    center          : (3,) array, ellipsoid centre in box coordinates
    axes            : (3,) array, half-axes (a, b, c)
    target_typeids  : iterable of int, particle typeids the force acts on
                      (e.g. typeids of "rdna" and "nuc_scaffold")
    """

    def __init__(self, k, center, axes, target_typeids):
        super().__init__(aniso=False)
        self.k       = float(k)
        self.center  = np.asarray(center, dtype=np.float64).reshape(3)
        self.axes    = np.asarray(axes,   dtype=np.float64).reshape(3)
        self.target_typeids = np.asarray(
            list(target_typeids), dtype=np.int32
        )
        if (self.axes <= 0.0).any():
            raise ValueError(
                f"NucleolarField axes must be > 0; got {self.axes}"
            )

    def set_forces(self, timestep):
        with self.cpu_local_force_arrays as arrays:
            # Reset force / energy contributions
            arrays.force[:]            = 0.0
            arrays.potential_energy[:] = 0.0
            if self.k <= 0.0:
                return

            with self._state.cpu_local_snapshot as snap:
                pos = np.array(snap.particles.position, copy=True)
                tid = np.array(snap.particles.typeid,   copy=True)

            mask = np.isin(tid, self.target_typeids)
            if not mask.any():
                return

            # d_i = (p_i - c_i) / a_i ; q = sum_i d_i^2
            d_all = (pos[mask] - self.center) / self.axes
            q_all = np.sum(d_all * d_all, axis=1)
            outside = q_all > 1.0
            if not outside.any():
                return

            d_out  = d_all[outside]                    # (m, 3)
            q_out  = q_all[outside]                    # (m,)
            # grad q = 2 (p - c) / a^2 = 2 d_out / a
            grad_q = 2.0 * d_out / self.axes
            amp    = -self.k * (q_out - 1.0)           # (m,)
            f_out  = amp[:, None] * grad_q             # (m, 3)
            u_out  = 0.5 * self.k * (q_out - 1.0) ** 2 # (m,)

            global_idx = np.where(mask)[0][outside]
            arrays.force[global_idx]            = f_out
            arrays.potential_energy[global_idx] = u_out