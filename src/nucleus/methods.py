"""
Utility functions for hoomd-nucleus.

  make_blender_sphere()  : generate nucleus OBJ mesh for OVITO visualisation
                           (identical to hoomd-meiosis/methods.py)
  check_blender()        : verify Blender is in PATH
  physical_time()        : convert LJ time steps to physical seconds
  print_summary()        : human-readable simulation summary
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Blender sphere (for OVITO nucleus boundary visualisation)
# ──────────────────────────────────────────────────────────────────────────────

BLENDER_SCRIPT = """
import bpy, math

# Remove default cube
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Add UV sphere with sufficient polygons for smooth appearance
bpy.ops.mesh.primitive_uv_sphere_add(
    radius   = {radius},
    segments = 256,
    ring_count = 128,
    location = (0, 0, 0),
)

# Export as Wavefront OBJ
bpy.ops.wm.obj_export(
    filepath          = r'{path}',
    export_selected_objects = True,
    export_normals    = True,
    export_uv         = False,
    export_materials  = False,
)
print("Sphere exported to {path}")
"""


def check_blender() -> bool:
    """Return True if Blender is available in PATH."""
    try:
        result = subprocess.run(
            ["blender", "--version"],
            capture_output=True,
            check=True,
        )
        version = result.stdout.decode().split("\n")[0]
        print(f"  Blender found: {version}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def make_blender_sphere(radius: float, obj_path: str):
    """
    Generate a sphere OBJ mesh at the given radius using the Blender Python API.

    The sphere represents the nuclear envelope boundary and can be imported
    into OVITO for visualisation alongside the polymer trajectory.

    Parameters
    ----------
    radius   : nucleus radius in LJ σ units
    obj_path : output path for the .obj file
    """
    if not check_blender():
        print("  Blender not found — skipping sphere generation.")
        print("  Install Blender and ensure it is in PATH to enable this feature.")
        return

    # Write the Blender Python script to a temp file
    script_content = BLENDER_SCRIPT.format(
        radius=radius,
        path=os.path.abspath(obj_path),
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False
    ) as tmp:
        tmp.write(script_content)
        tmp_path = tmp.name

    try:
        subprocess.run(
            [
                "blender",
                "--background",         # headless (no GUI)
                "--python", tmp_path,
            ],
            check=True,
            capture_output=True,
        )
        print(f"  Sphere mesh → {obj_path}")
    except subprocess.CalledProcessError as e:
        print(f"  WARNING: Blender sphere generation failed: {e.stderr.decode()[:200]}")
    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────────────
# Physical time conversion
# ──────────────────────────────────────────────────────────────────────────────

def physical_time(ptc, n_steps: int) -> float:
    """
    Convert a number of Langevin MD steps to physical time in seconds.

    τ_phys = bead_length × sqrt(bead_mass / kT)
    t_phys = n_steps × dt_langevin × τ_phys

    Parameters
    ----------
    ptc     : Protocol
    n_steps : number of MD timesteps

    Returns
    -------
    time in seconds
    """
    return n_steps * ptc.dt_langevin * ptc.tau_phys


# ──────────────────────────────────────────────────────────────────────────────
# Human-readable simulation summary
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(ptc):
    """Print a formatted summary of simulation parameters with physical units."""
    from .genome import total_n_beads, N_CHROMOSOMES

    n_beads = total_n_beads(ptc.bin_size)
    t_equil = physical_time(ptc, ptc.n_equil_steps)
    t_prod  = physical_time(ptc, ptc.n_sample_steps)
    n_frames= ptc.n_sample_steps // ptc.sample_period

    phys_R  = ptc.nucleus_radius * ptc.bead_length * 1e9  # nm

    print(f"""
┌───────────────────────────────────────────────────────────────────────────────────────
│                               hoomd-nucleus  simulation summary                       
├───────────────────────────────────────────────────────────────────────────────────────
│  Genome:          S. cerevisiae R64, {N_CHROMOSOMES} chromosomes                      
│  Resolution:      {ptc.bin_size:,} bp/bead                                            
│  Chromatin beads: {n_beads:,}  (+1 SPB)                                               
│  Nuclear radius:  {ptc.nucleus_radius:.1f} σ  ≈  {phys_R:.0f} nm                      
│  SPB position:    ({ptc.spb_position[0]:.1f}, 0, 0) σ                                 
├───────────────────────────────────────────────────────────────────────────────────────
│  Force field:                                                                         
│    FENE:          k={ptc.k_fene:.0f} kT/σ², R0={ptc.r0_fene:.1f} σ                    
│    Angle:         k={ptc.k_angle:.1f} kT,  θ0={ptc.theta0_angle:.0f}°                 
│    rDNA:          ε={ptc.epsilon_nucleolus:.1f} kT,  rc={ptc.r_cut_nucleolus:.1f} σ            
│    CEN-SPB:       k={ptc.k_centromere:.0f} kT/σ²                                      
│    HiC cutoff:    {ptc.hic_cutoff:.1f} σ                                              
├───────────────────────────────────────────────────────────────────────────────────────
│  MD timescales:                                                                             
│    τ_phys:        {ptc.tau_phys:.2e} s/step                                           
│    Equilibration: {t_equil:.2e} s  ({ptc.n_equil_steps:,} steps)                      
│    Production:    {t_prod:.2e} s  ({ptc.n_sample_steps:,} steps)                      
│    Saved frames:  {n_frames}                                                          
└───────────────────────────────────────────────────────────────────────────────────────
""")
