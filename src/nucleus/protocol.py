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

        # Static cohesin-like loop ensemble. Loops are added at the start of
        # each production run (after FIRE) and ramped to full stiffness over
        # `loops_ramp_steps` steps. Resampling per replicate is the source of
        # inter-cellular variability.
        self.loops_enable = False
        self.loops_n_per_chr = "auto"
        self.loops_mean_spacing_kb = 40.0
        self.loops_distribution = "exponential"
        self.loops_size_min_kb = 10.0
        self.loops_size_max_kb = 100.0
        self.loops_size_mean_kb = 25.0
        self.loops_size_sigma_kb = 15.0
        self.loops_exclude_cen_kb = 10.0
        self.loops_exclude_telo_kb = 5.0
        self.loops_exclude_rdna = True
        self.loops_forbid_span_cen = True
        # Strict non-overlap: every pair of loops on the same chromosome must
        # be disjoint AND separated by at least loops_min_gap_kb of DNA. This
        # forbids both nesting and interlocking in one rule.
        self.loops_min_gap_kb = 5.0
        self.loops_max_attempts_per_loop = 200
        self.loops_resample_per_replicate = True
        # Cohesin rings hold the two anchors much more tightly than thermal
        # noise. k=30 ≈ k_fene matches a near-rigid topological constraint
        # while remaining numerically tame after ramping. The effective anchor
        # separation is ~1.05–1.10 sigma due to WCA competition with r0.
        self.loops_bond_k = 30.0
        self.loops_bond_r0 = 1.0
        self.loops_ramp_steps = 4000
        self.loops_ramp_chunks = 20

        # Physical metadata. The simulation is run in reduced units. Use
        # seconds_per_tau only after calibrating against experimental MSD.
        self.temp = 300.0
        self.bead_length = 5.0e-8
        self.bead_mass = 5.0e-9
        self.seconds_per_tau = 0.0
        self.langevin_gamma = 1.0

        # FIRE calibration. With fire_tol=1e-2, 15-20 blocks per stage is
        # usually enough — convergence happens well before the cap.
        self.dt_fire = 0.0005
        self.force_fire = True
        self.fire_tol = 1.0e-2
        self.fire_max_displacement = 0.05
        self.n_fire_core_blocks = 20
        self.n_fire_full_blocks = 15
        self.n_fire_steps = 1000
        self.fire_dump_period = 200

        # Backward-compatible alias. If only n_fire_blocks is present in old
        # configs, it will be split into core + full stages.
        self.n_fire_blocks = None

        # Production run
        self.dt_langevin = 0.005
        self.n_run_steps = 100000
        self.run_dump_period = 1000
        self.production_replicates = 1
        self.production_seed_offset = 1
        self.production_seed_stride = 1
        self.production_overwrite = True

        # Synthetic Hi-C post-processing (gaussian kernel, truncated at
        # hic_contact_radius). Yeast Hi-C is sparse, especially away from
        # chr XII; a soft gaussian with r_cut ~2.5-3.0 sigma gives smoother
        # maps than a binary cutoff without changing the underlying physics.
        self.hic_enable = True
        self.hic_contact_radius = 2.5
        self.hic_gaussian_sigma = 1.0
        self.hic_frame_start = 0
        self.hic_frame_stop = None
        self.hic_frame_stride = 1
        self.hic_ignore_diagonal = True
        self.hic_ignore_neighbors = 1
        self.hic_normalize = "probability"
        self.hic_output_prefix = "hic"
        self.hic_block_size = 512
        self.hic_plot_enable = True
        self.hic_plot_dpi = 300
        self.hic_plot_formats = ["png", "pdf"]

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
                if stripped.lower() in {"auto", "none", "null"}:
                    continue
                try:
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

        if isinstance(self.hic_plot_formats, str):
            self.hic_plot_formats = [self.hic_plot_formats]

        norm_formats = []
        for fmt in self.hic_plot_formats:
            if fmt is None:
                continue
            s = str(fmt).strip().lower().lstrip(".")
            if s:
                norm_formats.append(s)
        if not norm_formats:
            norm_formats = ["png"]
        self.hic_plot_formats = norm_formats

        if isinstance(self.hic_frame_stop, str) and self.hic_frame_stop.lower() in {"none", "null", ""}:
            self.hic_frame_stop = None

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
        if int(self.production_replicates) <= 0:
            raise ValueError("production_replicates must be >= 1")
        if int(self.production_seed_stride) <= 0:
            raise ValueError("production_seed_stride must be >= 1")
        if int(self.hic_frame_start) < 0:
            raise ValueError("hic_frame_start must be >= 0")
        if self.hic_frame_stop is not None and int(self.hic_frame_stop) <= int(self.hic_frame_start):
            raise ValueError("hic_frame_stop must be null or > hic_frame_start")
        if int(self.hic_frame_stride) <= 0:
            raise ValueError("hic_frame_stride must be >= 1")
        if float(self.hic_contact_radius) <= 0.0:
            raise ValueError("hic_contact_radius must be > 0")
        if float(self.hic_gaussian_sigma) <= 0.0:
            raise ValueError("hic_gaussian_sigma must be > 0")
        if int(self.hic_ignore_neighbors) < 0:
            raise ValueError("hic_ignore_neighbors must be >= 0")
        if str(self.hic_normalize).lower() not in {"counts", "probability"}:
            raise ValueError("hic_normalize must be 'counts' or 'probability'")
        if int(self.hic_block_size) <= 0:
            raise ValueError("hic_block_size must be > 0")
        if int(self.hic_plot_dpi) <= 0:
            raise ValueError("hic_plot_dpi must be > 0")

        if bool(self.loops_enable):
            if str(self.loops_n_per_chr).lower() != "auto" and int(self.loops_n_per_chr) < 0:
                raise ValueError("loops_n_per_chr must be >= 0 or 'auto'")
            if float(self.loops_mean_spacing_kb) <= 0.0:
                raise ValueError("loops_mean_spacing_kb must be > 0")
            if str(self.loops_distribution).lower() not in {"exponential", "gaussian"}:
                raise ValueError("loops_distribution must be 'exponential' or 'gaussian'")
            if float(self.loops_size_min_kb) <= 0.0:
                raise ValueError("loops_size_min_kb must be > 0")
            if float(self.loops_size_max_kb) <= float(self.loops_size_min_kb):
                raise ValueError("loops_size_max_kb must be > loops_size_min_kb")
            if not (float(self.loops_size_min_kb) <= float(self.loops_size_mean_kb) <= float(self.loops_size_max_kb)):
                raise ValueError("loops_size_mean_kb must be in [size_min_kb, size_max_kb]")
            if float(self.loops_size_sigma_kb) <= 0.0:
                raise ValueError("loops_size_sigma_kb must be > 0")
            if float(self.loops_exclude_cen_kb) < 0.0 or float(self.loops_exclude_telo_kb) < 0.0:
                raise ValueError("loops_exclude_*_kb must be >= 0")
            if float(self.loops_min_gap_kb) < 0.0:
                raise ValueError("loops_min_gap_kb must be >= 0")
            if int(self.loops_max_attempts_per_loop) <= 0:
                raise ValueError("loops_max_attempts_per_loop must be >= 1")
            if float(self.loops_bond_k) < 0.0:
                raise ValueError("loops_bond_k must be >= 0")
            if float(self.loops_bond_r0) <= 0.0:
                raise ValueError("loops_bond_r0 must be > 0")
            if int(self.loops_ramp_steps) < 0 or int(self.loops_ramp_chunks) <= 0:
                raise ValueError("loops_ramp_steps must be >= 0 and loops_ramp_chunks >= 1")

    def _convert_degrees_to_radians(self):
        self.r0_angle = float(np.radians(float(self.r0_angle)))

    def _make_barcode(self):
        excluded = {
            "spb_position",
            "nucleolus_center",
            # Production sampling / postprocessing options do not change the
            # relaxed physical model and must not force a new barcode.
            "production_replicates",
            "production_seed_offset",
            "production_seed_stride",
            "production_overwrite",
            "hic_enable",
            "hic_contact_radius",
            "hic_gaussian_sigma",
            "hic_frame_start",
            "hic_frame_stop",
            "hic_frame_stride",
            "hic_ignore_diagonal",
            "hic_ignore_neighbors",
            "hic_normalize",
            "hic_output_prefix",
            "hic_block_size",
            "hic_plot_enable",
            "hic_plot_dpi",
            "hic_plot_formats",
        }
        payload = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k not in excluded
        }
        serial = yaml.safe_dump(payload, sort_keys=True, default_flow_style=False)
        h = hashlib.sha256(serial.encode()).hexdigest()
        self._uid = int(h[:10], 16) % 10**10