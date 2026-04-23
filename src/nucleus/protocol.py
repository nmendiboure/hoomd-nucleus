import datetime
import hashlib
import os
import random

import numpy as np
import yaml


class Protocol(object):
    def __init__(self, path):
        # geometry / genome
        self.seed = 0
        self.bin_size = 10000
        self.nucleus_radius = 0.0
        self.spb_wall_fraction = 0.0
        self.rabl_cen_shell = 0.0
        self.blender = False
        self.notice_level = 2

        # bonded / angle
        self.k_fene = 0.0
        self.r0_fene = 0.0
        self.k_cen_spb = 0.0
        self.r0_cen_spb = 0.0
        self.k_angle_harmonic = 0.0
        self.r0_angle_harmonic = 0.0

        # LJ reduced units
        self.lj_epsilon = 0.0
        self.lj_sigma = 0.0
        self.lj_mass = 0.0
        self.lj_r_cut = 0.0
        self.lj_kt = 0.0

        # rdna / nucleolus
        self.epsilon_rdna = 0.0
        self.r_cut_rdna = 0.0
        self.nucleolus_fraction = 0.33
        self.nucleolus_axis = [1.0, 0.0, 0.0]
        self.nucleolus_bias = 0.35
        self.nucleolus_soft_pull = 0.03

        # initialization
        self.backbone_bond_length = 1.0
        self.backbone_margin = 0.8
        self.min_initial_separation = 0.75
        self.init_max_tries = 300
        self.telomere_shell_thickness = 1.5
        self.telomere_bias_away_from_spb = 0.25
        self.bridge_noise = 0.35

        # FIRE / pre-relaxation
        self.pre_relax_epsilon = 0.25
        self.pre_relax_steps = 5000
        self.displacement_cap = 0.02

        # physical
        self.temp = 0.0
        self.bead_length = 0.0
        self.bead_mass = 0.0

        # fire
        self.dt_fire = 0.0
        self.force_fire = False
        self.n_fire_blocks = 0
        self.n_fire_steps = 0
        self.fire_dump_period = 0

        # langevin
        self.dt_langevin = 0.0
        self.n_run_steps = 0
        self.run_dump_period = 0

        self._uid = 0

        self._load(path)

        if self.seed is None:
            raise ValueError("Please provide a seed for the random number generator.")
        self._set_seed(self.seed)

        self._make_barcode()
        self._convert_degrees_to_radians()
        self._convert_power10_string_to_float()
        self._set_derived_geometry()

    @property
    def uid(self):
        return self._uid

    def _load(self, path):
        if not os.path.exists(path):
            raise ValueError(f"Impossible to find the configuration file '{path}'.")
        if not path.endswith('.yaml'):
            raise ValueError("Please provide a valid configuration file in yaml format.")

        with open(path, 'r', encoding='utf-8') as file:
            data = yaml.safe_load(file)

        for attr, value in data.items():
            setattr(self, attr, value)

    @staticmethod
    def _set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)

    def _make_barcode(self):
        today = str(datetime.date.today()).replace('-', '')
        params_string = (
            f"{self.seed}{self.bin_size}{self.nucleus_radius}"
            f"{self.spb_wall_fraction}{self.rabl_cen_shell}"
            f"{self.k_fene}{self.r0_fene}{self.k_cen_spb}{self.r0_cen_spb}"
            f"{self.k_angle_harmonic}{self.r0_angle_harmonic}"
            f"{self.lj_epsilon}{self.lj_sigma}{self.lj_mass}{self.lj_r_cut}{self.lj_kt}"
            f"{self.epsilon_rdna}{self.r_cut_rdna}{self.nucleolus_fraction}{self.nucleolus_bias}"
            f"{self.backbone_bond_length}{self.min_initial_separation}{self.telomere_shell_thickness}"
            f"{self.pre_relax_epsilon}{self.pre_relax_steps}{self.displacement_cap}"
            f"{self.temp}{self.bead_length}{self.bead_mass}"
            f"{self.dt_fire}{self.n_fire_blocks}{self.n_fire_steps}"
            f"{self.dt_langevin}{self.n_run_steps}"
        )
        hash_int = int(hashlib.sha256(params_string.encode()).hexdigest(), 16)
        combined = int(today) + hash_int
        self._uid = combined % 10 ** 10

    def _convert_degrees_to_radians(self):
        self.r0_angle_harmonic = np.radians(self.r0_angle_harmonic)

    def _convert_power10_string_to_float(self):
        for attr in ("bead_length", "bead_mass"):
            v = getattr(self, attr)
            if isinstance(v, str) and 'e' in v:
                setattr(self, attr, float(v))

    def _set_derived_geometry(self):
        self.spb_position = np.array([
            -self.spb_wall_fraction * self.nucleus_radius, 0.0, 0.0
        ], dtype=np.float64)

        axis = np.asarray(self.nucleolus_axis, dtype=np.float64)
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis = axis / norm
        self.nucleolus_axis = axis

        self.nucleolus_radius = self.nucleus_radius * np.cbrt(max(min(self.nucleolus_fraction, 0.95), 0.01))
        center_distance = max(self.nucleus_radius - self.nucleolus_radius - self.backbone_margin, 0.0)
        self.nucleolus_center = axis * center_distance
