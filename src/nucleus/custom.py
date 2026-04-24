import hoomd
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


class NucleolusForce(hoomd.md.force.Custom):
    """
    Harmonic restoring force that confines rDNA beads to a spherical nucleolus
    territory centred at `center` with radius `radius`.

    When a bead is inside the sphere the force is zero.  Outside, a force
    F = -k * (r - radius) * r_hat pulls it back toward the surface, equivalent
    to the harmonic potential U = 0.5 * k * (r - radius)^2.

    This separates volume control (set by nucleolus_volume_fraction and
    nucleolus_center_fraction) from local rDNA–rDNA cohesion (set by
    epsilon_rdna), so both can be tuned independently.
    """

    def __init__(self, rdna_ids, center, radius, k):
        super().__init__(aniso=False)
        self._rdna_ids = np.asarray(rdna_ids, dtype=np.int64)
        self._center   = np.asarray(center,   dtype=np.float64)
        self._radius   = float(radius)
        self._k        = float(k)

    def act(self, timestep):
        # Snapshot read must be closed before opening force arrays.
        with self._state.cpu_local_snapshot as snap:
            pos = np.array(snap.particles.position)

        r_vecs  = pos[self._rdna_ids] - self._center           # (M, 3)
        r_mag   = np.linalg.norm(r_vecs, axis=1, keepdims=True)  # (M, 1)
        excess  = np.maximum(r_mag - self._radius, 0.0)        # (M, 1)

        outside = excess.ravel() > 0
        f_vecs  = np.zeros_like(r_vecs)
        e_vals  = np.zeros(len(self._rdna_ids))

        if outside.any():
            r_safe           = np.where(r_mag > 1e-10, r_mag, 1.0)
            f_vecs[outside]  = (
                -(self._k * excess[outside] / r_safe[outside]) * r_vecs[outside]
            )
            e_vals[outside]  = (0.5 * self._k * excess[outside] ** 2).ravel()

        with self.cpu_local_force_arrays as fa:
            fa.force[self._rdna_ids]            += f_vecs
            fa.potential_energy[self._rdna_ids] += e_vals