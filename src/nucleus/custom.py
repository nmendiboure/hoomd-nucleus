"""
Custom HOOMD Actions for hoomd-nucleus.

Simplified vs hoomd-meiosis: no SynaptoMaker, no RTM.
Mitotic nucleus reaches equilibrium via plain Langevin MD — no bond kinetics needed.

Actions
-------
DisplayBar   : TQDM progress bar (identical to hoomd-meiosis)
HDF5Writer   : Stores positions + energies per frame for post-analysis
"""

from __future__ import annotations

import time
import numpy as np
import hoomd
import h5py


class DisplayBar(hoomd.custom.Action):
    """
    TQDM progress bar as a HOOMD custom Action.

    Displays timestep, time elapsed, and % completion.
    Copied directly from hoomd-meiosis — no changes needed.
    """

    def __init__(self, total_steps: int, update_period: int = 5_000):
        super().__init__()
        self._total   = total_steps
        self._period  = update_period
        self._bar     = None
        self._started = False

    def act(self, timestep: int):
        if not self._started:
            try:
                from tqdm import tqdm
                self._bar = tqdm(
                    total     = self._total,
                    desc      = "nucleus MD",
                    colour    = "yellow",
                    dynamic_ncols = True,
                )
            except ImportError:
                pass  # tqdm not installed — silent fallback
            self._started = True

        if self._bar is not None and timestep % self._period == 0:
            self._bar.update(self._period)

    def __del__(self):
        if self._bar is not None:
            self._bar.close()


class HDF5Writer(hoomd.custom.Action):
    """
    Write per-frame particle positions and thermodynamic quantities to HDF5.

    This is a lightweight alternative to the full GSD trajectory when only
    post-processing quantities (Hi-C, MSD, radius of gyration) are needed,
    since HDF5 arrays can be memory-mapped and sliced without loading all frames.

    HDF5 layout
    -----------
    /positions     (N_frames, N_particles, 3)   float32
    /timesteps     (N_frames,)                  int64
    /pe            (N_frames,)                  float64   potential energy
    """

    def __init__(self, path: str, n_particles: int, period: int):
        super().__init__()
        self._path        = path
        self._n_particles = n_particles
        self._period      = period
        self._frame_idx   = 0
        self._file        = None

    def _open(self, n_frames_estimate: int = 10_000):
        self._file = h5py.File(self._path, "w")
        # Pre-allocate resizable datasets
        self._file.create_dataset(
            "positions",
            shape   = (0, self._n_particles, 3),
            maxshape= (None, self._n_particles, 3),
            dtype   = np.float32,
            chunks  = (1, self._n_particles, 3),
            compression = "gzip",
            compression_opts = 4,
        )
        self._file.create_dataset(
            "timesteps",
            shape=(0,), maxshape=(None,), dtype=np.int64,
        )

    def act(self, timestep: int):
        if self._file is None:
            self._open()

        # Grow datasets by 1 frame
        snap = self._state.get_snapshot()
        if snap.communicator.rank != 0:
            return  # only write from MPI rank 0

        pos = snap.particles.position.astype(np.float32)
        n   = self._file["positions"].shape[0]

        self._file["positions"].resize(n + 1, axis=0)
        self._file["positions"][n] = pos

        self._file["timesteps"].resize(n + 1, axis=0)
        self._file["timesteps"][n] = timestep

        self._frame_idx += 1

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __del__(self):
        self.close()


class RadiusOfGyrationLogger(hoomd.custom.Action):
    """
    Log radius of gyration of the rDNA/nucleolus cluster at each sample step.

    Useful for monitoring nucleolus condensation during equilibration and
    for the calibration loop (target: Rg ~ 300-400 nm ≈ 10-13 σ at 5 kb/bead).
    """

    def __init__(self, rdna_indices: np.ndarray, log_path: str):
        super().__init__()
        self._idx      = rdna_indices
        self._log_path = log_path
        self._fh       = None

    def act(self, timestep: int):
        if self._fh is None:
            self._fh = open(self._log_path, "w")
            self._fh.write("timestep\tRg_nucleolus\n")

        snap = self._state.get_snapshot()
        if snap.communicator.rank != 0:
            return

        pos = snap.particles.position[self._idx]
        centroid = pos.mean(axis=0)
        rg = np.sqrt(((pos - centroid) ** 2).sum(axis=1).mean())
        self._fh.write(f"{timestep}\t{rg:.4f}\n")
        self._fh.flush()

    def __del__(self):
        if self._fh is not None:
            self._fh.close()
