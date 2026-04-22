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
