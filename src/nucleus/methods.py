from __future__ import annotations

import os
import shutil
import subprocess
import sys

import hoomd

from nucleus._log import info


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


def get_device(notice_level: int = 2):
    """Initialise HOOMD on GPU if available, otherwise CPU."""
    try:
        device = hoomd.device.GPU(notice_level=notice_level)
        info("setup", f"device GPU ({device.device})")
    except RuntimeError:
        device = hoomd.device.CPU(notice_level=notice_level)
        info("setup", "device CPU")
    return device


# ---------------------------------------------------------------------------
# Physical / reduced time reporting
# ---------------------------------------------------------------------------

def get_tau_inertial(bead_length: float, bead_mass: float, T: float,
                     lj_mass: float = 1.0, lj_sigma: float = 1.0,
                     lj_kt: float = 1.0) -> float:
    """
    Inertial LJ time unit in seconds.

    This is useful as metadata, but it should not be treated as a calibrated
    chromatin clock. For biological contact lifetimes, calibrate reduced time
    against an experimental locus MSD and set seconds_per_tau in config.yaml.
    """
    kB = 1.380649e-23
    s = bead_length * lj_sigma
    m = bead_mass * lj_mass
    e = kB * T * lj_kt
    return ((m * s * s) / e) ** 0.5


def get_total_simu_time(seconds_per_tau: float, dt: float, n_steps: int) -> float:
    return seconds_per_tau * dt * n_steps


# Backward-compatible name used by older run.py versions.
def get_tau(bead_length: float, bead_mass: float, T: float,
            lj_mass: float = 1.0, lj_sigma: float = 1.0,
            lj_kt: float = 1.0) -> float:
    return round(get_tau_inertial(bead_length, bead_mass, T, lj_mass, lj_sigma, lj_kt), 6)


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
