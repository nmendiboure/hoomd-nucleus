from __future__ import annotations

import os
import shutil

import hoomd
import numpy as np

from nucleus._log import MPI, SIZE, info


def _isolated_communicator():
    """Return a HOOMD communicator pinned to a single rank, or None.

    Two cases:
      - HOOMD compiled with MPI: when the driver runs under ``mpiexec -n N``,
        the default ``hoomd.device.*`` constructor grabs ``MPI.COMM_WORLD``
        and tries to domain-decompose across every rank. Pinning each rank
        to ``MPI.COMM_SELF`` keeps the simulations independent.
      - HOOMD serial build (e.g. the conda CPU package): the C++ side has no
        MPI symbols and ``hoomd.communicator.Communicator(mpi_comm=...)``
        raises "mpi_comm is not supported in serial builds". Returning None
        lets HOOMD fall back to its built-in serial communicator, which is
        exactly what we want — each rank runs its own independent simulator
        at the OS-process level.

    Detected by trying once and caching the outcome.
    """
    if MPI is None or SIZE <= 1:
        return None
    try:
        return hoomd.communicator.Communicator(mpi_comm=MPI.COMM_SELF)
    except RuntimeError:
        # Serial HOOMD build: nothing to do, every rank is already isolated.
        return None


# ---------------------------------------------------------------------------
# Simulation infrastructure
# ---------------------------------------------------------------------------

def check_barcode(barcode: str, data: str, config_path: str) -> bool:
    """Return True if a new FIRE calibration is needed."""
    barcode_dir = os.path.join(data, barcode)

    if os.path.exists(barcode_dir):
        cfg_copy = os.path.join(barcode_dir, "config.yaml")
        if not os.path.exists(cfg_copy):
            shutil.copy(config_path, cfg_copy)
        info("setup", f"barcode {barcode} reused")
        return False

    os.makedirs(barcode_dir, exist_ok=False)
    shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
    open(os.path.join(barcode_dir, barcode), "w").close()
    info("setup", f"barcode {barcode} new (FIRE will run)")
    return True


def get_device(notice_level: int = 2, device: str = "auto"):
    """Initialise HOOMD on the requested device.

    device:
        "auto" — try GPU, fall back to CPU.
        "gpu"  — force GPU (raises RuntimeError if unavailable).
        "cpu"  — force CPU.
    """
    choice = str(device).strip().lower()
    if choice not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"device must be 'auto', 'cpu' or 'gpu' (got '{device}')")

    comm = _isolated_communicator()
    kwargs = {"notice_level": notice_level}
    if comm is not None:
        kwargs["communicator"] = comm

    if choice == "cpu":
        dev = hoomd.device.CPU(**kwargs)
        info("setup", "device CPU (forced)")
        return dev

    if choice == "gpu":
        dev = hoomd.device.GPU(**kwargs)
        info("setup", f"device GPU forced ({dev.device})")
        return dev

    try:
        dev = hoomd.device.GPU(**kwargs)
        info("setup", f"device GPU ({dev.device})")
    except RuntimeError:
        dev = hoomd.device.CPU(**kwargs)
        info("setup", "device CPU")
    return dev


# ---------------------------------------------------------------------------
# Surface meshes (nucleus sphere, nucleolus ellipsoid) for visualisation
# ---------------------------------------------------------------------------

def write_ellipsoid_mesh(center, axes, path: str, *, n_lon: int = 128, n_lat: int = 64):
    """Write an ellipsoid surface as an OBJ file (OVITO, `nucleus render`).

    Vertices are in simulation coordinates (sigma units). A sphere is the case
    where the three axes are equal. For the nucleolus, call this only after
    build.set_chromosomes(): the automatic axes are computed there.
    """
    center = np.asarray(center, dtype=float).reshape(3)
    axes = np.asarray(axes, dtype=float).reshape(3)
    if np.any(axes <= 0.0):
        raise ValueError(f"Ellipsoid axes must be > 0; got {axes}")

    lat = np.linspace(0.0, np.pi, n_lat + 1)[:, None]
    lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)[None, :]
    unit = np.stack([
        np.sin(lat) * np.cos(lon),
        np.sin(lat) * np.sin(lon),
        np.cos(lat) * np.ones_like(lon),
    ], axis=-1)
    verts = (center + axes * unit).reshape(-1, 3)

    with open(path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for i in range(n_lat):
            for j in range(n_lon):
                k = (j + 1) % n_lon
                a, b = i * n_lon + j + 1, i * n_lon + k + 1    # OBJ is 1-indexed
                c, d = a + n_lon, b + n_lon
                if i > 0:                 # no degenerate triangle at the poles
                    f.write(f"f {a} {c} {b}\n")
                if i < n_lat - 1:
                    f.write(f"f {b} {c} {d}\n")
