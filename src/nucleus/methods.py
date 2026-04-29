from __future__ import annotations

import os
import shutil
import subprocess
import sys

import hoomd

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
# Blender sphere (optional visualisation mesh)
# ---------------------------------------------------------------------------

def check_blender_installation():
    try:
        subprocess.run(["blender", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Blender not found — skipping sphere mesh generation.")
        sys.exit(1)


def make_blender_sphere(radius: float, path: str):
    """Generate a smooth sphere mesh via Blender and save as OBJ."""
    import bpy
    check_blender_installation()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=256,
        ring_count=128,
        radius=radius,
        location=(0, 0, 0),
    )
    bpy.context.view_layer.objects.active = bpy.context.object
    bpy.context.object.select_set(True)
    bpy.ops.wm.obj_export(filepath=path)
    os.remove(path.replace(".obj", ".mtl"))
    print(f"Sphere mesh saved → {path}")


def make_blender_ellipsoid(center, axes, path: str, *, name: str = "nucleolus"):
    """Generate an ellipsoid mesh via Blender and save it as OBJ.

    The exported vertices are baked in simulation coordinates. For the nucleolus,
    call this only after build.set_chromosomes(), because auto axes are calibrated
    there and stored back onto the Protocol object.
    """
    import bpy
    import numpy as np

    check_blender_installation()

    center = np.asarray(center, dtype=float).reshape(3)
    axes = np.asarray(axes, dtype=float).reshape(3)
    if np.any(axes <= 0.0):
        raise ValueError(f"Ellipsoid axes must be > 0; got {axes}")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=256,
        ring_count=128,
        radius=1.0,
        location=tuple(center.tolist()),
    )
    obj = bpy.context.object
    obj.name = str(name)
    obj.scale = tuple(axes.tolist())
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Bake scale and translation into the mesh vertices. OVITO then sees an
    # ellipsoid already centered at the anti-SPB nucleolar position, not a unit
    # sphere at the origin with an object transform attached.
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bpy.ops.wm.obj_export(filepath=path)
    print(
        "Ellipsoid mesh saved → "
        f"{path} | center=({center[0]:.3g}, {center[1]:.3g}, {center[2]:.3g}) "
        f"axes=({axes[0]:.3g}, {axes[1]:.3g}, {axes[2]:.3g})"
    )
    os.remove(path.replace(".obj", ".mtl"))