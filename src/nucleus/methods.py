import os
import shutil
import subprocess
import sys

import gsd.hoomd
import hoomd
import numpy as np


def check_barcode(barcode: str, data: str, config_path: str) -> bool:
    barcode_dir = os.path.join(data, barcode)

    if os.path.exists(barcode_dir):
        print(f"Barcode dir {barcode_dir} exists.")
        last_barcode = os.path.basename(barcode_dir)
        if last_barcode != barcode:
            print(f"Barcodes {barcode_dir} do not match.")
            os.makedirs(barcode_dir)
            shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
            open(os.path.join(barcode_dir, barcode), 'w').close()
            print(f"Parameters have changed, need to re-do a FIRE calibration.")
            return True
        else:
            print(f"Barcodes {barcode} match.")
            print(f"No need to clear data directory or re-do a FIRE calibration.")
            return False
    else:
        print(f"Barcode dir {barcode_dir} does not exist.")
        print("Creating new barcode dir.")
        print(f"Need to re-do a FIRE calibration.")
        os.makedirs(barcode_dir)
        shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
        open(os.path.join(barcode_dir, barcode), 'w').close()
        return True


def check_blender_installation():
    try:
        subprocess.run(["blender", "--version"], capture_output=True, check=True)
        print(f"Blender is installed and available at "
              f"{subprocess.check_output(['which', 'blender']).decode().strip()}")
        print(f"Blender version: "
              f"{subprocess.check_output(['blender', '--version']).decode().strip()}")
    except FileNotFoundError:
        print("Blender is not installed. Please install Blender to use this script.")
        sys.exit(1)
    except subprocess.CalledProcessError:
        print("Blender is not installed correctly. Please reinstall Blender.")
        sys.exit(1)


def make_blender_sphere(radius: float, path: str):
    """Generate a smooth sphere mesh via Blender Python API and save as OBJ."""
    import bpy

    check_blender_installation()
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=256, ring_count=128, radius=radius, location=(0, 0, 0)
    )

    obj = bpy.context.object
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    bpy.ops.wm.obj_export(filepath=path)
    print(f"Sphere with radius {radius} saved to {path}")


def get_device(notice_level: int = 2):
    """Initialise HOOMD on the GPU if available, otherwise CPU."""
    try:
        device = hoomd.device.GPU(notice_level=notice_level)
        print("HOOMD is running on the following GPU(s):")
        print(device.device)
    except RuntimeError:
        device = hoomd.device.CPU(notice_level=notice_level)
        print("HOOMD is running on the CPU")
    return device


def get_gsd_snapshot(snap):
    """Convert HOOMD snapshots to assignable GSD snapshots, including private attributes."""
    snap_gsd = gsd.hoomd.Frame()
    for attr in snap_gsd.__dict__:
        data_gsd = getattr(snap_gsd, attr)
        if hasattr(snap, attr):
            data = getattr(snap, attr)
            if hasattr(data_gsd, '__dict__'):
                for prop in data_gsd.__dict__:
                    if hasattr(data, prop):
                        setattr(data_gsd, prop, getattr(data, prop))
                    elif hasattr(data, f"{prop.lstrip('_')}"):
                        setattr(data_gsd, prop, getattr(data, f"{prop.lstrip('_')}"))
    return snap_gsd


def get_tau(bead_length: float, bead_mass: float, T: float,
            lj_mass: float = 1., lj_sigma: float = 1., lj_kt: float = 1.) -> float:
    """Physical time unit (seconds) of one LJ time step."""
    kB = 1.38e-23
    s = bead_length * lj_sigma
    m = bead_mass * lj_mass
    e = kB * T * lj_kt
    return round(((m * s ** 2) / e) ** 0.5, 6)


def get_total_simu_time(tau, dt, n_steps):
    return tau * dt * n_steps


def random_point_on_sphere(radius: float) -> np.ndarray:
    """Uniform random point on the sphere of given radius."""
    theta = np.random.uniform(0, 2 * np.pi)
    phi = np.arccos(1 - 2 * np.random.uniform())
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.array([x, y, z])


def random_point_in_ball(center: np.ndarray, radius: float) -> np.ndarray:
    """Uniform random point in the ball of given radius centred on `center`."""
    d = np.random.normal(size=3)
    d /= np.linalg.norm(d)
    r = radius * np.random.uniform() ** (1 / 3)
    return center + r * d


def random_telomere_position(
        radius: float,
        near_cen: np.ndarray,
        max_chord: float,
        avoid: np.ndarray = None,
        avoid_cos: float = 0.3,
        max_trials: int = 500,
) -> np.ndarray:
    """
    Sample a telomere position.

    Preferred: on the nuclear envelope (r = radius) within `max_chord` of
    `near_cen` and not too close to the `avoid` direction (SPB).
    Fallback (short arms): random point within `max_chord` of `near_cen`,
    clamped inside the envelope. This guarantees the bridge walk can reach.
    """
    avoid_unit = None
    if avoid is not None and np.linalg.norm(avoid) > 1e-9:
        avoid_unit = avoid / np.linalg.norm(avoid)

    cen_r = np.linalg.norm(near_cen)

    # Fast check: if the closest envelope point is already further than max_chord,
    # don't even try the envelope — it is unreachable.
    if abs(cen_r - radius) <= max_chord:
        for _ in range(max_trials):
            d = np.random.normal(size=3)
            d /= np.linalg.norm(d)
            if avoid_unit is not None and np.dot(d, avoid_unit) > avoid_cos:
                continue
            candidate = d * radius
            if np.linalg.norm(candidate - near_cen) <= max_chord:
                return candidate

    # Fallback: sample within the ball of radius `max_chord` around the cen,
    # clamped inside the envelope.
    for _ in range(max_trials):
        offset = np.random.normal(size=3)
        offset /= np.linalg.norm(offset)
        r = max_chord * (0.5 + 0.5 * np.random.uniform())    # biased to the shell
        candidate = near_cen + r * offset
        if np.linalg.norm(candidate) < radius:
            return candidate

    # Last-resort deterministic fallback
    v = near_cen / max(np.linalg.norm(near_cen), 1e-9)
    return near_cen - 0.9 * max_chord * v


def bridge_random_walk(
        start: np.ndarray,
        end: np.ndarray,
        n_bonds: int,
        step: float = 1.0,
        R_sphere: float = None,
        bias_exponent: float = 2.0,
) -> np.ndarray:
    """
    Constrained bridge random walk from `start` to `end` with `n_bonds` steps.

    Each bond has length `step`. The walk is biased toward the target with
    strength proportional to (d / d_max)^bias_exponent, with a hard reachability
    check so that the chain always arrives at `end` with all bond lengths <= step.

    If R_sphere is provided, the walk is softly reflected toward the center
    when it would exit the sphere of radius R_sphere - 0.5.

    Returns positions including endpoints, shape (n_bonds + 1, 3).
    """
    positions = np.zeros((n_bonds + 1, 3), dtype=np.float64)
    positions[0] = start
    positions[-1] = end

    direct = np.linalg.norm(end - start)
    # straight line fallback
    if direct >= n_bonds * step:
        for i in range(1, n_bonds):
            t = i / n_bonds
            positions[i] = start + t * (end - start)
        return positions

    r_max = R_sphere - 0.5 if R_sphere is not None else None
    current = start.copy()
    for i in range(1, n_bonds):
        remaining = n_bonds - i
        to_target = end - current
        d = np.linalg.norm(to_target)
        target_dir = to_target / max(d, 1e-9)
        max_reach = remaining * step
        bias = min((d / max_reach) ** bias_exponent, 0.95) if max_reach > 0 else 1.0

        rnd = np.random.normal(size=3)
        rnd /= np.linalg.norm(rnd)
        direction = bias * target_dir + (1. - bias) * rnd
        n = np.linalg.norm(direction)
        direction = direction / n if n > 1e-9 else target_dir

        candidate = current + step * direction
        # reachability check
        if np.linalg.norm(end - candidate) > max_reach:
            candidate = current + step * target_dir

        # sphere constraint
        if r_max is not None and np.linalg.norm(candidate) > r_max:
            inward = -current / max(np.linalg.norm(current), 1e-9)
            direction = 0.5 * target_dir + 0.5 * inward
            n = np.linalg.norm(direction)
            direction = direction / n if n > 1e-9 else inward
            candidate = current + step * direction
            if np.linalg.norm(end - candidate) > max_reach:
                candidate = current + step * target_dir

        positions[i] = candidate
        current = candidate

    return positions
