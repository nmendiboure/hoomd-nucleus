import datetime
import hashlib
import os
import random

import numpy as np
import yaml


class Protocol:

    def __init__(self, path: str):
        # Geometry / genome
        self.seed              = 0
        self.bin_size          = 10000
        self.nucleus_radius    = 0.0
        self.spb_wall_fraction = 0.0
        self.rabl_cen_shell    = 0.0
        self.blender           = False
        self.notice_level      = 2

        # Nucleolar region (ellipsoid centred on anti-SPB pole)
        self.nucleolus_center_fraction = 0.0
        self.nucleolus_a               = 0.0
        self.nucleolus_b               = 0.0
        self.nucleolus_c               = 0.0
        self.nucleolus_pack_margin     = 1.3
        self.n_rdna_extra              = 0

        # Bonded interactions
        self.k_fene     = 0.0
        self.r0_fene    = 0.0
        self.k_cen_spb  = 0.0
        self.r0_cen_spb = 0.0
        self.k_angle    = 0.0
        self.r0_angle   = 0.0   # stored in radians after load

        # LJ / WCA reduced units
        self.lj_epsilon = 0.0
        self.lj_sigma   = 0.0
        self.lj_mass    = 0.0
        self.lj_r_cut   = 0.0
        self.lj_kt      = 0.0

        # rDNA self-attraction (drives nucleolar self-organization)
        self.epsilon_rdna = 0.0
        self.r_cut_rdna   = 0.0

        # Weak dna ↔ rdna cross-attraction + optional soft nucleolar field
        self.epsilon_dna_rdna  = 0.0
        self.r_cut_dna_rdna    = 0.0
        self.nucleolar_field_k = 0.0

        # Physical parameters
        self.temp        = 0.0
        self.bead_length = 0.0
        self.bead_mass   = 0.0

        # FIRE calibration
        self.dt_fire          = 0.0
        self.force_fire       = False
        self.n_fire_blocks    = 0
        self.n_fire_steps     = 0
        self.fire_dump_period = 0

        # Langevin production run
        self.dt_langevin     = 0.0
        self.n_run_steps     = 0
        self.run_dump_period = 0

        self._uid = 0

        self._load(path)

        if self.seed is None:
            raise ValueError("Please provide a seed in the config file.")
        self._set_seed(self.seed)
        self._make_barcode()
        self._convert_degrees_to_radians()
        self._convert_power10_strings()

        self.spb_position = np.array(
            [-self.spb_wall_fraction * self.nucleus_radius, 0.0, 0.0]
        )
        self.nucleolus_center = np.array(
            [self.nucleolus_center_fraction * self.nucleus_radius, 0.0, 0.0]
        )

    @property
    def uid(self):
        return self._uid

    def _load(self, path: str):
        if not os.path.exists(path):
            raise ValueError(f"Config file not found: '{path}'")
        if not path.endswith(".yaml"):
            raise ValueError("Config must be a .yaml file.")
        with open(path) as f:
            data = yaml.safe_load(f)
        for attr, value in data.items():
            setattr(self, attr, value)

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)

    def _make_barcode(self):
        today = str(datetime.date.today()).replace("-", "")
        params = (
            f"{self.seed}{self.bin_size}{self.nucleus_radius}"
            f"{self.spb_wall_fraction}{self.rabl_cen_shell}"
            f"{self.nucleolus_center_fraction}"
            f"{self.nucleolus_a}{self.nucleolus_b}{self.nucleolus_c}"
            f"{self.nucleolus_pack_margin}{self.n_rdna_extra}"
            f"{self.k_fene}{self.r0_fene}"
            f"{self.k_cen_spb}{self.r0_cen_spb}"
            f"{self.k_angle}{self.r0_angle}"
            f"{self.lj_epsilon}{self.lj_sigma}{self.lj_mass}"
            f"{self.lj_r_cut}{self.lj_kt}"
            f"{self.epsilon_rdna}{self.r_cut_rdna}"
            f"{self.epsilon_dna_rdna}{self.r_cut_dna_rdna}"
            f"{self.nucleolar_field_k}"
            f"{self.temp}{self.bead_length}{self.bead_mass}"
            f"{self.dt_fire}{self.n_fire_blocks}{self.n_fire_steps}"
            f"{self.dt_langevin}{self.n_run_steps}"
        )
        h = int(hashlib.sha256(params.encode()).hexdigest(), 16)
        self._uid = (int(today) + h) % 10**10

    def _convert_degrees_to_radians(self):
        self.r0_angle = np.radians(self.r0_angle)

    def _convert_power10_strings(self):
        for attr in ("bead_length", "bead_mass"):
            v = getattr(self, attr)
            if isinstance(v, str) and "e" in v:
                setattr(self, attr, float(v))