from __future__ import annotations

import hashlib
import os
import random
from typing import Any

import numpy as np
import yaml


class Protocol:
    """YAML-backed configuration object for the V1 yeast nucleus model."""

    def __init__(self, path: str):
        # Geometry / genome
        self.seed = 0
        self.bin_size = 5000
        self.nucleus_radius = 20.0
        self.spb_wall_fraction = 0.95
        self.rabl_cen_shell = 5.0
        self.blender = False
        self.notice_level = 2

        # Nucleolar region. If nucleolus_auto_axes=True, a/b/c are ignored and
        # a clipped ellipsoid is scaled until the discrete lattice fraction is
        # close to nucleolus_target_fraction.
        self.nucleolus_auto_axes = True
        self.nucleolus_target_fraction = 0.30
        self.nucleolus_center_fraction = 0.55
        self.nucleolus_axis_ratio = [1.0, 1.0, 1.0]
        self.nucleolus_a = 14.0
        self.nucleolus_b = 14.0
        self.nucleolus_c = 14.0
        self.nucleolus_pack_margin = 1.15

        # Non-genomic nucleolar material. "auto" sets the count from the target
        # occupancy of S_nuc. Legacy n_rdna_extra is accepted as an alias.
        self.nucleolar_scaffold_count = "auto"
        self.nucleolar_scaffold_occupancy = 0.28
        self.n_rdna_extra = None

        # Initial configuration knobs
        self.init_jitter = 0.04
        self.saw_bias_strength = 1.0
        self.saw_bridge_strength = 2.0
        self.saw_attempts = 96
        self.rabl_anti_spb_bias = 1.0
        self.rabl_lateral_bias = 0.6

        # Bonded interactions
        self.k_fene = 30.0
        self.r0_fene = 1.5
        self.k_cen_spb = 40.0
        self.r0_cen_spb = 1.0
        self.k_angle = 2.0
        self.r0_angle = 180.0

        # LJ / WCA reduced units
        self.lj_epsilon = 1.0
        self.lj_sigma = 1.0
        self.lj_mass = 1.0
        self.lj_r_cut = 1.122462048309373
        self.lj_kt = 1.0

        # Nucleolar phase interactions
        self.epsilon_nucleolus = 1.0
        self.r_cut_nucleolus = 2.5
        self.epsilon_chromatin_nucleolus = 0.35
        self.r_cut_chromatin_nucleolus = 1.6
        self.nucleolar_field_k = 20.0

        # Optional weak mitotic telomere peripheral tendency
        self.telomere_peripheral_k = 0.25
        self.telomere_target_radius_fraction = 0.88

        # Physical metadata. The simulation is run in reduced units. Use
        # seconds_per_tau only after calibrating against experimental MSD.
        self.temp = 300.0
        self.bead_length = 5.0e-8
        self.bead_mass = 5.0e-9
        self.seconds_per_tau = 0.0
        self.langevin_gamma = 1.0

        # FIRE calibration
        self.dt_fire = 0.0005
        self.force_fire = True
        self.fire_tol = 1.0e-2
        self.fire_max_displacement = 0.05
        self.n_fire_core_blocks = 80
        self.n_fire_full_blocks = 40
        self.n_fire_steps = 1000
        self.fire_dump_period = 200

        # Backward-compatible alias. If only n_fire_blocks is present in old
        # configs, it will be split into core + full stages.
        self.n_fire_blocks = None

        # Langevin production run
        self.dt_langevin = 0.005
        self.n_run_steps = 100000
        self.run_dump_period = 1000

        self._uid = 0
        self._raw_config: dict[str, Any] = {}

        self._load(path)
        self._convert_power10_strings()
        self._normalise_legacy_fields()
        self._validate()
        self._set_seed(int(self.seed))
        self._convert_degrees_to_radians()

        self.spb_position = np.array(
            [-self.spb_wall_fraction * self.nucleus_radius, 0.0, 0.0],
            dtype=float,
        )
        self.nucleolus_center = np.array(
            [self.nucleolus_center_fraction * self.nucleus_radius, 0.0, 0.0],
            dtype=float,
        )
        self._make_barcode()

    @property
    def uid(self):
        return self._uid

    def _load(self, path: str):
        if not os.path.exists(path):
            raise ValueError(f"Config file not found: '{path}'")
        if not path.endswith((".yaml", ".yml")):
            raise ValueError("Config must be a .yaml or .yml file.")
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError("Config YAML must contain a key/value mapping.")
        self._raw_config = data
        for attr, value in data.items():
            setattr(self, attr, value)

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)

    def _convert_power10_strings(self):
        for attr, value in list(self.__dict__.items()):
            if isinstance(value, str):
                stripped = value.strip()
                if stripped.lower() == "auto":
                    continue
                try:
                    # Handles "5e-8" and simple numeric strings.
                    if any(ch in stripped.lower() for ch in ("e", ".")):
                        setattr(self, attr, float(stripped))
                except ValueError:
                    pass

    def _normalise_legacy_fields(self):
        if self.n_rdna_extra is not None and "nucleolar_scaffold_count" not in self._raw_config:
            self.nucleolar_scaffold_count = self.n_rdna_extra

        if self.n_fire_blocks is not None:
            blocks = int(self.n_fire_blocks)
            self.n_fire_core_blocks = max(1, int(round(0.65 * blocks)))
            self.n_fire_full_blocks = max(0, blocks - self.n_fire_core_blocks)

    def _validate(self):
        if self.seed is None:
            raise ValueError("Please provide a seed in the config file.")
        if int(self.bin_size) <= 0:
            raise ValueError("bin_size must be > 0")
        if float(self.nucleus_radius) <= 3.0:
            raise ValueError("nucleus_radius must be > 3 sigma")
        if not (0.0 < float(self.spb_wall_fraction) < 1.0):
            raise ValueError("spb_wall_fraction must be in (0, 1)")
        if float(self.rabl_cen_shell) <= 0.0:
            raise ValueError("rabl_cen_shell must be > 0")
        if not (0.0 < float(self.nucleolus_center_fraction) < 1.0):
            raise ValueError("nucleolus_center_fraction must be in (0, 1)")
        if bool(self.nucleolus_auto_axes):
            if not (0.05 <= float(self.nucleolus_target_fraction) <= 0.60):
                raise ValueError("nucleolus_target_fraction should be between 0.05 and 0.60")
        else:
            if min(float(self.nucleolus_a), float(self.nucleolus_b), float(self.nucleolus_c)) <= 0.0:
                raise ValueError("nucleolus_a/b/c must be > 0 when nucleolus_auto_axes=False")

        ratio = np.asarray(self.nucleolus_axis_ratio, dtype=float)
        if ratio.shape != (3,) or np.any(ratio <= 0.0):
            raise ValueError("nucleolus_axis_ratio must be a list of three positive numbers")
        self.nucleolus_axis_ratio = ratio.tolist()

        if str(self.nucleolar_scaffold_count).lower() != "auto":
            if int(self.nucleolar_scaffold_count) < 0:
                raise ValueError("nucleolar_scaffold_count must be >= 0 or 'auto'")
        if not (0.0 <= float(self.nucleolar_scaffold_occupancy) <= 0.85):
            raise ValueError("nucleolar_scaffold_occupancy must be in [0, 0.85]")
        if float(self.nucleolus_pack_margin) < 1.0:
            raise ValueError("nucleolus_pack_margin must be >= 1.0")
        if float(self.init_jitter) < 0.0:
            raise ValueError("init_jitter must be >= 0")
        if float(self.r0_fene) <= 1.05:
            raise ValueError("r0_fene should be safely above the initial bond length of 1 sigma")
        if float(self.dt_fire) <= 0.0 or float(self.dt_langevin) <= 0.0:
            raise ValueError("dt_fire and dt_langevin must be > 0")
        if int(self.n_run_steps) < 0:
            raise ValueError("n_run_steps must be >= 0")

    def _convert_degrees_to_radians(self):
        self.r0_angle = float(np.radians(float(self.r0_angle)))

    def _make_barcode(self):
        payload = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k not in {"spb_position", "nucleolus_center"}
        }
        serial = yaml.safe_dump(payload, sort_keys=True, default_flow_style=False)
        h = hashlib.sha256(serial.encode()).hexdigest()
        self._uid = int(h[:10], 16) % 10**10
