import os
import shutil
import subprocess
import sys

import gsd.hoomd
import hoomd
import numpy as np


# -----------------------------------------------------------------------------
# Existing utilities preserved
# -----------------------------------------------------------------------------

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
            print("Parameters have changed, need to re-do a FIRE calibration.")
            return True
        print(f"Barcodes {barcode} match.")
        print("No need to clear data directory or re-do a FIRE calibration.")
        return False

    print(f"Barcode dir {barcode_dir} does not exist.")
    print("Creating new barcode dir.")
    print("Need to re-do a FIRE calibration.")
    os.makedirs(barcode_dir)
    shutil.copy(config_path, os.path.join(barcode_dir, "config.yaml"))
    open(os.path.join(barcode_dir, barcode), 'w').close()
    return True


def check_blender_installation():
    try:
        subprocess.run(["blender", "--version"], capture_output=True, check=True)
        print(
            f"Blender is installed and available at "
            f"{subprocess.check_output(['which', 'blender']).decode().strip()}"
        )
        print(
            f"Blender version: "
            f"{subprocess.check_output(['blender', '--version']).decode().strip()}"
        )
    except FileNotFoundError:
        print("Blender is not installed. Please install Blender to use this script.")
        sys.exit(1)
    except subprocess.CalledProcessError:
        print("Blender is not installed correctly. Please reinstall Blender.")
        sys.exit(1)


def make_blender_sphere(radius: float, path: str):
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
    try:
        device = hoomd.device.GPU(notice_level=notice_level)
        print("HOOMD is running on the following GPU(s):")
        print(device.device)
    except RuntimeError:
        device = hoomd.device.CPU(notice_level=notice_level)
        print("HOOMD is running on the CPU")
    return device


def get_tau(bead_length: float, bead_mass: float, T: float,
            lj_mass: float = 1.0, lj_sigma: float = 1.0, lj_kt: float = 1.0) -> float:
    kB = 1.38e-23
    s = bead_length * lj_sigma
    m = bead_mass * lj_mass
    e = kB * T * lj_kt
    return round(((m * s ** 2) / e) ** 0.5, 6)


def get_total_simu_time(tau, dt, n_steps):
    return tau * dt * n_steps


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------

def unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return vec / norm


def random_unit_vector() -> np.ndarray:
    vec = np.random.normal(size=3)
    return unit_vector(vec)


def random_point_on_sphere(radius: float) -> np.ndarray:
    return random_unit_vector() * radius


def random_point_in_ball(center: np.ndarray, radius: float) -> np.ndarray:
    direction = random_unit_vector()
    r = radius * np.random.uniform() ** (1.0 / 3.0)
    return center + r * direction


def clamp_to_sphere(point: np.ndarray, radius: float, margin: float) -> np.ndarray:
    max_r = max(radius - margin, 1e-6)
    norm = np.linalg.norm(point)
    if norm <= max_r:
        return point
    return point * (max_r / norm)


def in_nucleolus(point: np.ndarray, center: np.ndarray, radius: float) -> bool:
    return np.linalg.norm(point - center) <= radius


def far_from_others(point: np.ndarray, others: list[np.ndarray], min_dist: float) -> bool:
    if min_dist <= 0.0 or len(others) == 0:
        return True
    for other in others:
        if np.linalg.norm(point - other) < min_dist:
            return False
    return True


def sample_centromere_position(
        spb: np.ndarray,
        shell_radius: float,
        nucleus_radius: float,
        margin: float,
        placed: list[np.ndarray],
        min_dist: float,
        max_tries: int = 500) -> np.ndarray:

    for _ in range(max_tries):
        candidate = clamp_to_sphere(random_point_in_ball(spb, shell_radius), nucleus_radius, margin)
        if far_from_others(candidate, placed, min_dist):
            return candidate
    return clamp_to_sphere(spb + shell_radius * random_unit_vector(), nucleus_radius, margin)


def sample_telomere_position(
        cen_pos: np.ndarray,
        arm_len: int,
        nucleus_radius: float,
        shell_thickness: float,
        margin: float,
        avoid_direction: np.ndarray | None,
        bias_away_from_spb: float,
        nucleolus_center: np.ndarray,
        nucleolus_radius: float,
        prefer_nucleolus: bool,
        placed: list[np.ndarray],
        min_dist: float,
        max_tries: int = 1000) -> np.ndarray:

    shell_r_min = max(nucleus_radius - shell_thickness - margin, 0.5)
    shell_r_max = max(nucleus_radius - margin, shell_r_min + 1e-6)
    max_reach = max(arm_len, 1) * 0.98
    avoid_unit = None if avoid_direction is None else unit_vector(avoid_direction)

    best = None
    best_score = -1e18

    for _ in range(max_tries):
        direction = random_unit_vector()
        radius = np.random.uniform(shell_r_min, shell_r_max)
        candidate = direction * radius

        if np.linalg.norm(candidate - cen_pos) > max_reach:
            continue

        score = 0.0
        radial_fraction = np.linalg.norm(candidate) / max(nucleus_radius, 1e-9)
        score += 2.0 * radial_fraction

        if avoid_unit is not None:
            score -= bias_away_from_spb * max(np.dot(direction, avoid_unit), 0.0)

        inside_nucleolus = in_nucleolus(candidate, nucleolus_center, nucleolus_radius)
        if prefer_nucleolus:
            score += 3.0 if inside_nucleolus else -1.5
        else:
            score += 0.3 if not inside_nucleolus else -0.8

        score -= 0.05 * np.linalg.norm(candidate - cen_pos)

        if far_from_others(candidate, placed, min_dist):
            return candidate

        if score > best_score:
            best = candidate
            best_score = score

    if best is not None:
        return best

    fallback = cen_pos + unit_vector(cen_pos) * min(max_reach * 0.8, shell_r_max)
    return clamp_to_sphere(fallback, nucleus_radius, margin)


def grow_cubic_bridge(
        start: np.ndarray,
        end: np.ndarray,
        n_bonds: int,
        bond_length: float,
        nucleus_radius: float,
        margin: float,
        noise: float) -> np.ndarray:

    positions = np.zeros((n_bonds + 1, 3), dtype=np.float64)
    positions[0] = start
    positions[-1] = end

    if n_bonds == 0:
        return positions

    line = end - start
    direction = unit_vector(line)
    aux = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(direction, aux)) > 0.9:
        aux = np.array([0.0, 1.0, 0.0])
    e1 = unit_vector(np.cross(direction, aux))
    e2 = unit_vector(np.cross(direction, e1))

    for i in range(1, n_bonds):
        t = i / n_bonds
        base = (1.0 - t) * start + t * end
        envelope = np.sin(np.pi * t)
        amp1 = np.random.normal(scale=noise * envelope)
        amp2 = np.random.normal(scale=noise * envelope)
        candidate = base + amp1 * e1 + amp2 * e2
        positions[i] = clamp_to_sphere(candidate, nucleus_radius, margin)

    # rescale segment-wise to keep backbone distances close to bond_length
    for _ in range(3):
        for i in range(1, n_bonds):
            prev_pos = positions[i - 1]
            next_pos = positions[i + 1]
            target_prev = prev_pos + bond_length * unit_vector(positions[i] - prev_pos)
            target_next = next_pos + bond_length * unit_vector(positions[i] - next_pos)
            positions[i] = clamp_to_sphere(0.5 * (target_prev + target_next), nucleus_radius, margin)

    return positions


def place_chromosome_arm(start: np.ndarray, end: np.ndarray, n_bonds: int,
                         bond_length: float, nucleus_radius: float, margin: float,
                         placed: list[np.ndarray], min_dist: float,
                         nucleolus_center: np.ndarray, nucleolus_radius: float,
                         allow_nucleolus: bool, noise: float) -> np.ndarray:
    """
    Polychrom-inspired compromise:
    start from a smooth bridge between anchors, then reject/repair only when local
    packing is too aggressive. This gives homogeneous volume filling without the
    fragility of a pure self-avoiding growth process.
    """
    if n_bonds == 0:
        return np.asarray([start], dtype=np.float64)

    relax_schedule = [1.0, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0]

    for relax in relax_schedule:
        min_dist_eff = min_dist * relax
        bridge = grow_cubic_bridge(
            start=start,
            end=end,
            n_bonds=n_bonds,
            bond_length=bond_length,
            nucleus_radius=nucleus_radius,
            margin=margin,
            noise=noise,
        )

        valid = True
        for point in bridge[1:-1]:
            if not allow_nucleolus and in_nucleolus(point, nucleolus_center, nucleolus_radius):
                valid = False
                break
            if not far_from_others(point, placed, min_dist_eff):
                valid = False
                break
        if valid:
            return bridge

    return grow_cubic_bridge(
        start=start,
        end=end,
        n_bonds=n_bonds,
        bond_length=bond_length,
        nucleus_radius=nucleus_radius,
        margin=margin,
        noise=0.15 * noise,
    )


def count_overlaps(positions: np.ndarray, cutoff: float) -> int:
    if cutoff <= 0.0:
        return 0
    n = len(positions)
    bad = 0
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(positions[i] - positions[j]) < cutoff:
                bad += 1
    return bad
