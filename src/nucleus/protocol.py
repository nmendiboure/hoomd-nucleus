from __future__ import annotations

import hashlib
import math
import os
import random
from typing import Any

import numpy as np
import yaml

from nucleus._log import warn


class Protocol:
    """YAML-backed configuration for the yeast nucleus model."""

    def __init__(self, path: str):
        # Geometry
        self.seed = 0
        self.bin_size = 5000
        # Nucleus size: resolved by _resolve_nucleus_geometry() into a
        # final `nucleus_radius` in sigma units. Two modes (see _resolve):
        #   A) Biological: nucleus_radius_um (microns) + nucleus_phi
        #      (chromatin volume fraction)  ->  sigma derived from packing.
        #   B) Explicit: nucleus_radius in sigma units (overrides A).
        self.nucleus_radius = None
        self.nucleus_radius_um = 1.0
        self.nucleus_phi = 0.10
        # Diagnostics filled in by _resolve_nucleus_geometry.
        self.sigma_nm = None
        self.phi_effective = None

        # Inter-replicate phi jitter: each replicate samples a phi from a
        # distribution to model inter-cellular variability in nuclear size /
        # chromatin compaction. Disabled by default (single phi for all reps,
        # i.e. nucleus_phi above). When enabled, the central nucleus_phi is
        # ignored and the per-replicate phi is drawn deterministically from
        # the rep_idx seed.
        self.phi_jitter_enable = False
        self.phi_jitter_distribution = "uniform"   # 'uniform' or 'gaussian'
        self.phi_jitter_min = 0.10
        self.phi_jitter_max = 0.20
        self.phi_jitter_std = 0.025                # only for 'gaussian'
        self.spb_wall_fraction = 0.95
        self.rabl_cen_shell = 5.0
        self.blender = False
        self.notice_level = 2
        self.device = "auto"

        # Nucleolus geometry
        self.nucleolus_auto_axes = True
        self.nucleolus_target_fraction = 0.30
        self.nucleolus_center_fraction = 0.55
        self.nucleolus_axis_ratio = [1.0, 1.0, 1.0]
        self.nucleolus_a = 14.0
        self.nucleolus_b = 14.0
        self.nucleolus_c = 14.0

        # Off-chain rDNA copies fill the nucleolar ellipsoid. Typed `rdna`,
        # not bonded to chr XII, contribute to Hi-C signal at the chr XII
        # rDNA bins (folded via bead_to_matrix), share rdna-rdna pair
        # attraction and the nucleolar anchor field with the genomic chain.
        self.nucleolar_copies_count = "auto"
        self.nucleolar_copies_occupancy = 0.28

        # Initial configuration (off-lattice biased Brownian-bridge builder).
        # The build is overlap-tolerant: residual contacts are relaxed by
        # the harmonic backbone + WCA pair forces during FIRE.
        self.min_separation = 0.85   # soft min distance between intermediate beads
        self.init_step_sigma = 0.5   # Gaussian noise per bridge step (sigma units)

        # Bonds and angles
        self.k_backbone = 30.0
        self.r0_backbone = 1.0
        self.k_cen_spb = 40.0
        self.r0_cen_spb = 1.0
        self.k_angle = 2.0
        self.r0_angle = 180.0

        # WCA reduced units (do not change)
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
        self.nucleolar_field_k = 5.0
        # Analytical exclusion field: pushes dna/cen/telo out of the
        # nucleolar ellipsoid. The off-chain rDNA copies provide additional
        # WCA-based exclusion from inside the ellipsoid; this analytical
        # field is the primary boundary enforcement.
        self.nucleolus_exclusion_k = 5.0

        # Telomere confinement: a soft radial tether implemented as the
        # attractive branch of a per-type Lennard-Jones wall. The wall
        # potential exposes its minimum at distance d = R_nuc * (1 -
        # telomere_target_radius_fraction) from the membrane, so telomeres
        # equilibrate around r = telomere_target_radius_fraction * R_nuc
        # while keeping a divergent r^-12 repulsion at the membrane itself.
        # telomere_tether_epsilon (in kT) sets the depth of the well: small
        # values (~0.05) give loose, mostly nucleoplasmic telomeres; large
        # values (~1.0) approach a hard tether. ~0.1 reproduces the G2/M
        # zone-I residence fraction (~70-90%, Hediger 2002, Bupp 2008) and
        # the radial RMS fluctuations seen in single-particle tracking.
        self.telomere_target_radius_fraction = 0.88
        self.telomere_tether_epsilon = 0.1

        # Telomere-telomere attraction (Sir3-mediated clustering). A
        # ForceShiftedLJ override on the (telo, telo) pair, gated together
        # with the other production-only attractions (rdna-rdna,
        # chromatin-rdna): off during the FIRE core phase, on for FIRE full
        # and production. Without it, peripheral telomeres spread roughly
        # uniformly on the tether shell; with it, they form the ~6-8 foci
        # of ~4 telomeres each observed in G2/M (Gotta 1996, Hoze & Holcman
        # 2013). Set telomere_pair_epsilon to 0.0 to disable. ~0.5 kT
        # reproduces the equilibrium cluster size; larger values (~1.0)
        # approach the quiescence hypercluster regime (Guidi 2015).
        self.telomere_pair_epsilon = 0.5
        self.telomere_pair_r_cut = 2.5

        # Static smc loops (10 user knobs, biological constraints hard-coded)
        self.loops_enable = False
        self.loops_mean_spacing_kb = 40.0
        self.loops_size_min_kb = 10.0
        self.loops_size_max_kb = 100.0
        self.loops_size_mean_kb = 25.0
        self.loops_exclude_cen_kb = 10.0
        self.loops_exclude_telo_kb = 5.0
        self.loops_min_gap_kb = 5.0
        self.loops_bond_k = 30.0

        # Physical metadata (seconds_per_tau requires MSD calibration)
        self.seconds_per_tau = 0.0
        self.langevin_gamma = 1.0

        # FIRE calibration. The core phase uses a softened WCA so
        # build-time overlaps relax gently before the full pair force is
        # switched on in the full phase.
        self.fire_core_epsilon_scale = 0.05
        self.dt_fire = 0.0005
        self.force_fire = True
        self.fire_tol = 1.0e-2
        self.fire_max_displacement = 0.05
        self.n_fire_core_blocks = 20
        self.n_fire_full_blocks = 15
        self.n_fire_steps = 1000
        self.fire_dump_period = 200

        # Neighbor list (Cell). Larger buffer = fewer rebuilds at the cost of
        # more pairs in the list. 0.5 is a good default for Langevin at dt=0.005;
        # GPU runs typically benefit from 0.6–0.8.
        self.nlist_buffer = 0.5

        # Production
        self.dt_langevin = 0.005
        self.n_run_steps = 100000
        self.run_dump_period = 1000
        self.production_replicates = 1
        self.production_overwrite = True
        # Number of automatic retries per replicate when the simulation
        # crashes (typical: a particle escaping the box during FIRE because
        # of an unlucky initial overlap). Each retry uses freshly perturbed
        # seeds derived from rep_idx + attempt. 0 = no retry, fail fast.
        self.max_retries = 2
        # Debug mode: when debug_rep_idx is set to an integer, the run
        # executes ONLY that one replicate (with the seeds derived from
        # base_seed + rep_idx + attempt) and lets the exception propagate
        # so a failure is fully traceable in pdb / a debugger. Retries are
        # bypassed. Hi-C aggregation is skipped. MPI is forced sequential.
        # Set debug_rep_idx to None for normal multi-replicate runs.
        self.debug_rep_idx = None
        self.debug_attempt = 0

        # Synthetic Hi-C postprocessing
        self.hic_enable = True
        self.hic_contact_radius = 2.5
        # Optional Gaussian smoothing kernel exp(-d^2 / (2 sigma^2)) inside
        # hic_contact_radius. None (or <= 0) disables it and falls back to a
        # binary 0/1 kernel. Useful to densify single-replicate maps without
        # increasing frame count.
        self.hic_gaussian_sigma = None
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

        # Hi-C postprocessing: multi-resolution rebinning, .mcool export,
        # contact-probability P(s).
        # hic_rebin holds the *target* bin sizes in bp. Each value must be a
        # multiple of the native bin_size and >= bin_size. Empty = native only.
        self.hic_rebin = []
        self.hic_export_cooler = False
        self.hic_compute_ps = False
        self.hic_plot_oe = False

        # Hi-C matrix balancing (ICE). Requires hic_export_cooler=true.
        # When enabled, each resolution in the .mcool gets a `weight` column
        # via cooler.balance_cooler and a balanced heatmap is plotted next to
        # the raw one (map_<res>_raw and map_<res>_balanced).
        self.hic_balance_enable = False
        self.hic_balance_mad_max = 5
        self.hic_balance_min_nnz = 10
        self.hic_balance_ignore_diags = 2
        self.hic_balance_tol = 1.0e-5
        self.hic_balance_max_iters = 200
        self.hic_balance_cis_only = False

        self._uid = 0
        self._raw_config: dict[str, Any] = {}

        self._load(path)
        self._convert_power10_strings()
        self._normalise_fields()
        self._resolve_nucleus_geometry()
        self._validate()
        self._set_seed(int(self.seed))
        self._convert_degrees_to_radians()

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

    def _resolve_nucleus_geometry(self):
        """Resolve nucleus_radius (sigma units) from the user inputs.

        Mode A (biological, default)
            nucleus_radius is None  ->  derive from nucleus_radius_um +
            nucleus_phi by chromatin-volume conservation
                  N * (pi/6) * sigma^3 = phi * (4/3) * pi * R_um^3.

        Mode B (explicit)
            nucleus_radius is set  ->  used as-is (floored). nucleus_phi
            is ignored; phi_effective is reported instead.

        Canonical values (snapped for barcode stability and readability):
            nucleus_radius_um  -> rounded to 0.1 micron
            nucleus_radius     -> floored to an integer in sigma units
        sigma_nm and phi_effective are then recomputed from these two,
        so the printed geometry is internally consistent.
        """
        import nucleus.genome as gn

        N = gn.total_n_chromatin_beads(int(self.bin_size))
        R_sigma_in = self.nucleus_radius
        R_um_in = self.nucleus_radius_um
        phi = self.nucleus_phi

        if R_sigma_in is not None:
            # Mode B: explicit sigma, floored. R_um (rounded) anchors
            # sigma_nm; if absent, sigma_nm is unknown.
            R_sigma_int = int(math.floor(float(R_sigma_in)))
            if R_sigma_int < 1:
                raise ValueError("nucleus_radius must floor to >= 1 sigma")
            if R_um_in is not None and float(R_um_in) > 0.0:
                R_um = round(float(R_um_in), 1)
                self.nucleus_radius_um = R_um
                self.sigma_nm = R_um * 1000.0 / R_sigma_int
            else:
                self.sigma_nm = None
            self.nucleus_radius = float(R_sigma_int)
            self.phi_effective = N / (8.0 * R_sigma_int ** 3)
            return

        if R_um_in is None or phi is None:
            raise ValueError(
                "Set either nucleus_radius (sigma units) explicitly, OR both "
                "nucleus_radius_um (e.g. 1.0) and nucleus_phi (e.g. 0.10)."
            )
        R_um = round(float(R_um_in), 1)
        phi = float(phi)
        if R_um <= 0.0:
            raise ValueError("nucleus_radius_um must be > 0 (rounded to 0.1)")
        if not (0.001 <= phi <= 0.45):
            raise ValueError("nucleus_phi must be in [0.001, 0.45]")

        R_um_nm = R_um * 1000.0
        sigma_target_nm = (8.0 * phi / N) ** (1.0 / 3.0) * R_um_nm
        R_sigma_int = int(math.floor(R_um_nm / sigma_target_nm))
        if R_sigma_int < 1:
            raise ValueError("derived nucleus_radius < 1 sigma; raise R_um or lower phi")

        # Re-anchor on the snapped values so sigma_nm and phi_effective
        # match exactly what the build will see.
        self.nucleus_radius_um = R_um
        self.nucleus_radius = float(R_sigma_int)
        self.sigma_nm = R_um_nm / R_sigma_int
        self.phi_effective = N / (8.0 * R_sigma_int ** 3)

    def _normalise_fields(self):
        if isinstance(self.hic_plot_formats, str):
            self.hic_plot_formats = [self.hic_plot_formats]
        norm = []
        for fmt in self.hic_plot_formats or []:
            s = str(fmt).strip().lower().lstrip(".") if fmt is not None else ""
            if s:
                norm.append(s)
        self.hic_plot_formats = norm or ["png"]

        if isinstance(self.hic_frame_stop, str) and self.hic_frame_stop.lower() in {"none", "null", ""}:
            self.hic_frame_stop = None

        # hic_rebin: accept None/scalar/list, normalise to a sorted, deduped
        # list of ints. The native bin_size is implicit and not required here.
        rebin = self.hic_rebin
        if rebin is None:
            rebin_list = []
        elif isinstance(rebin, (int, float)):
            rebin_list = [int(rebin)]
        elif isinstance(rebin, str):
            s = rebin.strip().lower()
            rebin_list = [] if s in {"", "none", "null"} else [int(rebin)]
        else:
            rebin_list = [int(x) for x in rebin]
        self.hic_rebin = sorted({int(x) for x in rebin_list})

    def _validate(self):
        if self.seed is None:
            raise ValueError("seed must be set in the config file")
        if str(self.device).strip().lower() not in {"auto", "cpu", "gpu"}:
            raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
        self.device = str(self.device).strip().lower()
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
                raise ValueError("nucleolus_target_fraction must be in [0.05, 0.60]")
        elif min(float(self.nucleolus_a), float(self.nucleolus_b), float(self.nucleolus_c)) <= 0.0:
            raise ValueError("nucleolus_a/b/c must be > 0 when nucleolus_auto_axes=False")

        ratio = np.asarray(self.nucleolus_axis_ratio, dtype=float)
        if ratio.shape != (3,) or np.any(ratio <= 0.0):
            raise ValueError("nucleolus_axis_ratio must be three positive numbers")
        self.nucleolus_axis_ratio = ratio.tolist()

        if str(self.nucleolar_copies_count).lower() != "auto" and int(self.nucleolar_copies_count) < 0:
            raise ValueError("nucleolar_copies_count must be >= 0 or 'auto'")
        if not (0.0 <= float(self.nucleolar_copies_occupancy) <= 0.85):
            raise ValueError("nucleolar_copies_occupancy must be in [0, 0.85]")
        if bool(self.phi_jitter_enable):
            dist = str(self.phi_jitter_distribution).strip().lower()
            if dist not in {"uniform", "gaussian"}:
                raise ValueError("phi_jitter_distribution must be 'uniform' or 'gaussian'")
            self.phi_jitter_distribution = dist
            lo = float(self.phi_jitter_min)
            hi = float(self.phi_jitter_max)
            if not (0.001 <= lo < hi <= 0.45):
                raise ValueError("phi_jitter_min/max must satisfy 0.001 <= min < max <= 0.45")
            if dist == "gaussian" and float(self.phi_jitter_std) <= 0.0:
                raise ValueError("phi_jitter_std must be > 0 for the gaussian distribution")
        if float(self.nucleolar_field_k) < 0.0:
            raise ValueError("nucleolar_field_k must be >= 0")
        if float(self.nucleolus_exclusion_k) < 0.0:
            raise ValueError("nucleolus_exclusion_k must be >= 0")

        if not (0.0 < float(self.fire_core_epsilon_scale) <= 1.0):
            raise ValueError("fire_core_epsilon_scale must be in (0, 1]")
        if not (0.0 < float(self.telomere_target_radius_fraction) < 1.0):
            raise ValueError("telomere_target_radius_fraction must be in (0, 1)")
        if float(self.telomere_tether_epsilon) <= 0.0:
            raise ValueError("telomere_tether_epsilon must be > 0")
        if float(self.telomere_pair_epsilon) < 0.0:
            raise ValueError("telomere_pair_epsilon must be >= 0 (0 disables)")
        if float(self.telomere_pair_r_cut) <= 2 ** (1 / 6) * float(self.lj_sigma):
            raise ValueError(
                "telomere_pair_r_cut must be > 2^(1/6) * lj_sigma so the "
                "attractive branch of LJ is exposed"
            )
        if not (0.0 < float(self.min_separation) <= 1.0):
            raise ValueError("min_separation must be in (0, 1]")
        if float(self.init_step_sigma) <= 0.0:
            raise ValueError("init_step_sigma must be > 0")
        if float(self.nlist_buffer) <= 0.0:
            raise ValueError("nlist_buffer must be > 0")
        if float(self.k_backbone) <= 0.0:
            raise ValueError("k_backbone must be > 0")
        if float(self.r0_backbone) <= 0.0:
            raise ValueError("r0_backbone must be > 0")
        if float(self.dt_fire) <= 0.0 or float(self.dt_langevin) <= 0.0:
            raise ValueError("dt_fire and dt_langevin must be > 0")
        if int(self.n_run_steps) < 0:
            raise ValueError("n_run_steps must be >= 0")
        if int(self.production_replicates) <= 0:
            raise ValueError("production_replicates must be >= 1")
        if int(self.max_retries) < 0:
            raise ValueError("max_retries must be >= 0")
        if self.debug_rep_idx is not None and int(self.debug_rep_idx) < 0:
            raise ValueError("debug_rep_idx must be >= 0 or None")
        if int(self.debug_attempt) < 0:
            raise ValueError("debug_attempt must be >= 0")
        if int(self.hic_frame_start) < 0:
            raise ValueError("hic_frame_start must be >= 0")
        if self.hic_frame_stop is not None and int(self.hic_frame_stop) <= int(self.hic_frame_start):
            raise ValueError("hic_frame_stop must be null or > hic_frame_start")
        if int(self.hic_frame_stride) <= 0:
            raise ValueError("hic_frame_stride must be >= 1")
        if float(self.hic_contact_radius) <= 0.0:
            raise ValueError("hic_contact_radius must be > 0")
        if self.hic_gaussian_sigma is not None and float(self.hic_gaussian_sigma) <= 0.0:
            raise ValueError("hic_gaussian_sigma must be null or > 0")
        if int(self.hic_ignore_neighbors) < 0:
            raise ValueError("hic_ignore_neighbors must be >= 0")
        if str(self.hic_normalize).lower() not in {"counts", "probability"}:
            raise ValueError("hic_normalize must be 'counts' or 'probability'")
        if int(self.hic_block_size) <= 0:
            raise ValueError("hic_block_size must be > 0")
        if int(self.hic_plot_dpi) <= 0:
            raise ValueError("hic_plot_dpi must be > 0")

        if bool(self.hic_balance_enable):
            if int(self.hic_balance_mad_max) < 0:
                raise ValueError("hic_balance_mad_max must be >= 0")
            if int(self.hic_balance_min_nnz) < 0:
                raise ValueError("hic_balance_min_nnz must be >= 0")
            if int(self.hic_balance_ignore_diags) < 0:
                raise ValueError("hic_balance_ignore_diags must be >= 0")
            if float(self.hic_balance_tol) <= 0.0:
                raise ValueError("hic_balance_tol must be > 0")
            if int(self.hic_balance_max_iters) <= 0:
                raise ValueError("hic_balance_max_iters must be > 0")
            if not bool(self.hic_export_cooler):
                warn("hic",
                     "hic_balance_enable=true requires hic_export_cooler=true; "
                     "balancing will be skipped.")

        # hic_rebin: each target must be strictly coarser than the native
        # bin_size. Non-multiples are accepted: native beads are folded onto
        # target bins via their genomic center (same convention as cooler
        # uses on experimental Hi-C), so e.g. 5 kb on a 2 kb native is
        # well-defined and produces a clean matrix. Targets <= bin_size are
        # silently dropped with a warning rather than raising, so a config
        # listing several resolutions across multiple runs (with different
        # bin_size) does not have to be hand-edited each time.
        bin_size = int(self.bin_size)
        valid_rebin: list[int] = []
        for target in self.hic_rebin:
            target = int(target)
            if target < bin_size:
                warn(
                    "hic",
                    f"hic_rebin entry {target} is smaller than bin_size {bin_size}; "
                    f"ignored (rebinning cannot increase resolution beyond the native one).",
                )
                continue
            if target == bin_size:
                warn(
                    "hic",
                    f"hic_rebin entry {target} equals bin_size; ignored (already the "
                    f"native resolution).",
                )
                continue
            valid_rebin.append(target)
        self.hic_rebin = sorted(set(valid_rebin))

        if bool(self.loops_enable):
            # Cohesin loops in S. cerevisiae have a median size of ~10 kb,
            # so a bin coarser than 4 kb cannot resolve them. Disable them
            # rather than letting the user generate uninterpretable output.
            if int(self.bin_size) > 4000:
                warn("loops",
                     f"bin_size = {int(self.bin_size)} bp > 4000: cohesin "
                     f"loops (median ~10 kb) are sub-resolution; disabling.")
                self.loops_enable = False
        if bool(self.loops_enable):
            if float(self.loops_mean_spacing_kb) <= 0.0:
                raise ValueError("loops_mean_spacing_kb must be > 0")
            if float(self.loops_size_min_kb) <= 0.0:
                raise ValueError("loops_size_min_kb must be > 0")
            if float(self.loops_size_max_kb) <= float(self.loops_size_min_kb):
                raise ValueError("loops_size_max_kb must be > loops_size_min_kb")
            if not (float(self.loops_size_min_kb) <= float(self.loops_size_mean_kb) <= float(self.loops_size_max_kb)):
                raise ValueError("loops_size_mean_kb must lie in [size_min_kb, size_max_kb]")
            if float(self.loops_exclude_cen_kb) < 0.0 or float(self.loops_exclude_telo_kb) < 0.0:
                raise ValueError("loops_exclude_*_kb must be >= 0")
            if float(self.loops_min_gap_kb) < 0.0:
                raise ValueError("loops_min_gap_kb must be >= 0")
            if float(self.loops_bond_k) < 0.0:
                raise ValueError("loops_bond_k must be >= 0")

    def _convert_degrees_to_radians(self):
        self.r0_angle = float(np.radians(float(self.r0_angle)))

    def _make_barcode(self):
        # Sampling and post-processing knobs do not affect the equilibrated
        # physical state and must be excluded from the cache key.
        excluded = {
            "nucleolus_center",
            "device",
            "notice_level",
            "production_replicates",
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
            "hic_rebin",
            "hic_export_cooler",
            "hic_compute_ps",
            "hic_plot_oe",
            "hic_balance_enable",
            "hic_balance_mad_max",
            "hic_balance_min_nnz",
            "hic_balance_ignore_diags",
            "hic_balance_tol",
            "hic_balance_max_iters",
            "hic_balance_cis_only",
        }
        payload = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k not in excluded
        }
        serial = yaml.safe_dump(payload, sort_keys=True, default_flow_style=False)
        h = hashlib.sha256(serial.encode()).hexdigest()
        self._uid = int(h[:10], 16) % 10**10