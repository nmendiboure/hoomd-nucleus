import os
import shutil
import subprocess
import sys

import gsd.hoomd
import hoomd
import numpy as np


# ---------------------------------------------------------------------------
# Simulation infrastructure
# ---------------------------------------------------------------------------

def check_barcode(barcode: str, data: str, config_path: str) -> bool:
    """Return True if a new FIRE calibration is needed (new or changed config)."""
    barcode_dir = os.path.join(data, barcode)

    if os.path.exists(barcode_dir):
        last_barcode = os.path.basename(barcode_dir)
        if last_barcode != barcode:
            os.makedirs(barcode_dir)
            shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
            open(os.path.join(barcode_dir, barcode), "w").close()
            print(f"Config changed — new FIRE calibration needed.")
            return True
        print(f"Barcode {barcode} matches — skipping FIRE.")
        return False

    os.makedirs(barcode_dir)
    shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
    open(os.path.join(barcode_dir, barcode), "w").close()
    print(f"New barcode {barcode} — FIRE calibration needed.")
    return True


def get_device(notice_level: int = 2):
    """Initialise HOOMD on GPU if available, otherwise CPU."""
    try:
        device = hoomd.device.GPU(notice_level=notice_level)
        print("Running on GPU:", device.device)
    except RuntimeError:
        device = hoomd.device.CPU(notice_level=notice_level)
        print("Running on CPU")
    return device


def get_gsd_snapshot(snap):
    """Convert a HOOMD snapshot to an assignable GSD frame."""
    snap_gsd = gsd.hoomd.Frame()
    for attr in snap_gsd.__dict__:
        data_gsd = getattr(snap_gsd, attr)
        if hasattr(snap, attr):
            data = getattr(snap, attr)
            if hasattr(data_gsd, "__dict__"):
                for prop in data_gsd.__dict__:
                    if hasattr(data, prop):
                        setattr(data_gsd, prop, getattr(data, prop))
                    elif hasattr(data, prop.lstrip("_")):
                        setattr(data_gsd, prop, getattr(data, prop.lstrip("_")))
    return snap_gsd


# ---------------------------------------------------------------------------
# Physical units
# ---------------------------------------------------------------------------

def get_tau(bead_length: float, bead_mass: float, T: float,
            lj_mass: float = 1.0, lj_sigma: float = 1.0,
            lj_kt: float = 1.0) -> float:
    """Physical time unit (seconds) of one LJ time step."""
    kB = 1.38e-23
    s  = bead_length * lj_sigma
    m  = bead_mass  * lj_mass
    e  = kB * T * lj_kt
    return round(((m * s**2) / e) ** 0.5, 6)


def get_total_simu_time(tau: float, dt: float, n_steps: int) -> float:
    return tau * dt * n_steps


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
        segments=256, ring_count=128, radius=radius, location=(0, 0, 0)
    )
    bpy.context.view_layer.objects.active = bpy.context.object
    bpy.context.object.select_set(True)
    bpy.ops.wm.obj_export(filepath=path)
    print(f"Sphere mesh saved → {path}")
