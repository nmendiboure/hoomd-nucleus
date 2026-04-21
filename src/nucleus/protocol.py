"""
Configuration loader for hoomd-nucleus.

Reads config.yaml, validates parameters, converts units, and generates a
reproducible SHA-256 barcode (UID) from the parameter set — identical to the
pattern used in hoomd-meiosis/protocol.py.

The barcode is used to:
  - Name the output directory under data/
  - Skip FIRE calibration if a calibration.gsd already exists for the same params
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import yaml


class Protocol:
    """
    Validated, unit-converted parameter container loaded from a YAML file.

    Usage
    -----
    ptc = Protocol("config.yaml")
    print(ptc.nucleus_radius, ptc.k_fene, ptc.uid)
    """

    def __init__(self, config_path: str):
        self.config_path = str(config_path)
        self._raw: dict = {}

        # Initialize all parameters to sentinel values so that missing keys
        # cause an AttributeError rather than a silent wrong value.
        self._init_defaults()
        self._load()
        self._validate()
        self._convert_units()
        self._make_barcode()

    # ──────────────────────────────────────────────────────────────────────────
    # Public properties
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def uid(self) -> str:
        return self._uid

    # ──────────────────────────────────────────────────────────────────────────
    # Internal setup
    # ──────────────────────────────────────────────────────────────────────────

    def _init_defaults(self):
        """All parameters default to None — any missing key will be caught in _validate."""
        attrs = [
            # reproducibility
            "seed",
            # resolution
            "bin_size",
            # nuclear geometry
            "nucleus_radius", "spb_wall_fraction",
            # physical units
            "bead_length", "bead_mass", "temperature",
            # FENE bond
            "k_fene", "r0_fene",
            # harmonic angle
            "k_angle", "theta0_angle",
            # excluded volume
            "lj_epsilon", "lj_sigma",
            # centromere-SPB tether
            "k_centromere",
            # telomere surface
            "k_telomere",
            # nucleolus
            "epsilon_nucleolus", "r_cut_nucleolus",
            # Hi-C
            "hic_input", "hic_resolution", "hic_cutoff",
            # FIRE
            "dt_fire", "n_fire_blocks", "n_fire_steps", "fire_dump_period",
            # Langevin
            "dt_langevin", "n_equil_steps", "n_sample_steps", "sample_period",
            # misc
            "blender", "notice_level",
        ]
        for a in attrs:
            setattr(self, a, None)

    def _load(self):
        """Parse YAML and populate attributes."""
        with open(self.config_path, "r") as f:
            self._raw = yaml.safe_load(f)

        for key, value in self._raw.items():
            if hasattr(self, key):
                setattr(self, key, value)
            # Unknown keys are silently ignored — allows forward-compat comments.

    def _validate(self):
        """Check that required parameters are present and physically sensible."""
        required = [
            "seed", "bin_size",
            "nucleus_radius", "spb_wall_fraction",
            "bead_length", "bead_mass", "temperature",
            "k_fene", "r0_fene",
            "k_angle", "theta0_angle",
            "lj_epsilon", "lj_sigma",
            "k_centromere", "k_telomere",
            "epsilon_nucleolus", "r_cut_nucleolus",
            "hic_resolution", "hic_cutoff",
            "dt_fire", "n_fire_blocks", "n_fire_steps", "fire_dump_period",
            "dt_langevin", "n_equil_steps", "n_sample_steps", "sample_period",
        ]
        for key in required:
            if getattr(self, key) is None:
                raise ValueError(f"[Protocol] Missing required parameter: '{key}' in {self.config_path}")

        if self.r_cut_nucleolus <= 2 ** (1 / 6):
            raise ValueError(
                f"r_cut_nucleolus={self.r_cut_nucleolus} must be > 2^(1/6)≈1.122 "
                "to include the attractive well of the LJ potential."
            )

        if not (0.5 < self.spb_wall_fraction < 1.0):
            raise ValueError("spb_wall_fraction must be in (0.5, 1.0)")

        if self.hic_input is not None and not os.path.exists(self.hic_input):
            raise FileNotFoundError(f"hic_input file not found: {self.hic_input}")

    def _convert_units(self):
        """In-place unit conversions."""
        # Angle from degrees → radians (HOOMD md.angle.Harmonic expects radians)
        self.theta0_angle_rad = np.deg2rad(self.theta0_angle)

        # WCA cutoff: r_cut = 2^(1/6) σ (purely repulsive Lennard-Jones)
        self.wca_r_cut = 2 ** (1 / 6) * self.lj_sigma

        # SPB position in Cartesian coordinates (fixed at (-spb_wall_fraction × R, 0, 0))
        self.spb_position = np.array([
            -self.spb_wall_fraction * self.nucleus_radius,
            0.0,
            0.0,
        ])

        # Physical time unit tau = sigma × sqrt(mass / epsilon)
        # tau_phys (seconds) = bead_length × sqrt(bead_mass / (kB × temperature))
        kB = 1.380649e-23  # J/K
        kT_joules = kB * self.temperature
        self.tau_phys = self.bead_length * np.sqrt(self.bead_mass / kT_joules)  # seconds

    def _make_barcode(self):
        """
        Compute a 10-digit integer UID from a SHA-256 hash of all physics parameters.

        The UID identifies a unique parameter set and is used to name the output
        directory. Changing any parameter produces a different UID, so output
        directories from different runs never collide.

        Non-physics parameters (blender, notice_level, n_fire_*, sample_period)
        are excluded from the hash so that tweaking diagnostic settings does not
        invalidate cached FIRE calibrations.
        """
        physics_params = [
            self.seed, self.bin_size,
            self.nucleus_radius, self.spb_wall_fraction,
            self.k_fene, self.r0_fene,
            self.k_angle, self.theta0_angle,
            self.lj_epsilon, self.lj_sigma,
            self.k_centromere, self.k_telomere,
            self.epsilon_nucleolus, self.r_cut_nucleolus,
            self.hic_cutoff, self.dt_langevin,
            self.n_equil_steps, self.n_sample_steps,
        ]
        blob = "_".join(str(p) for p in physics_params)
        digest = hashlib.sha256(blob.encode()).hexdigest()
        # Take the first 10 hex chars → 40-bit integer (collision probability negligible)
        self._uid = str(int(digest[:10], 16))

    # ──────────────────────────────────────────────────────────────────────────
    # Convenience
    # ──────────────────────────────────────────────────────────────────────────

    def output_dir(self, base: str = "data") -> Path:
        """Return Path to the output directory for this parameter set."""
        return Path(base) / self._uid

    def __repr__(self) -> str:
        return (
            f"Protocol(uid={self._uid}, bin_size={self.bin_size} bp, "
            f"R={self.nucleus_radius} σ, k_angle={self.k_angle} kT, "
            f"ε_nucl={self.epsilon_nucleolus} kT)"
        )
