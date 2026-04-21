"""
Calibration of polymer parameters against an experimental Hi-C map.

Strategy
--------
Hierarchical calibration, from coarse to fine:

  Level 1 — P(s) slope → k_angle
    The contact probability vs genomic distance curve is the cleanest 1D
    summary of chromatin compaction. Fit k_angle to match the slope.

  Level 2 — Nucleolus Rg → epsilon_nucleolus
    The radius of gyration of the rDNA cluster (measured from the Rg log)
    should match microscopy data (~300–400 nm ≈ 10–13 σ at 30 nm/bead).

  Level 3 — Centromere clustering → k_centromere
    Average CEN–SPB distance from the trajectory should match FISH data
    (~200–400 nm ≈ 7–13 σ).

  Level 4 — Full map Pearson r → all parameters together (optional, slow)
    Sobol sampling over {k_angle, epsilon_nucleolus, k_centromere, hic_cutoff}
    with a surrogate model (reuse Genomatch's surrogate.py if available).

This module provides the scaffolding and loss functions.
The outer loop (Sobol + surrogate) can be plugged in from Genomatch.

Usage
-----
  python -m nucleus.calibrate --config config.yaml --hic yeast.cool
"""

from __future__ import annotations

import copy
import tempfile
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from .protocol import Protocol
from .hic import (
    load_cool, compute_hic_ensemble, ps_curve, ps_slope, pearson_log,
)


# ──────────────────────────────────────────────────────────────────────────────
# Loss functions (scalar, to minimise)
# ──────────────────────────────────────────────────────────────────────────────

def loss_ps_slope(
    sim_hic: np.ndarray,
    table,
    bin_size: int,
    target_slope: float = 1.0,
) -> float:
    """
    L1 distance between simulated and target P(s) slope (primary calibration).

    Target slope depends on growth phase:
      - Interphase S. cerevisiae: α ≈ 0.8–1.2  (Duan et al. 2010)
      - G2 specifically: similar to interphase
    """
    distances, ps_vals = ps_curve(sim_hic, table, bin_size)
    alpha = ps_slope(distances, ps_vals, s_min=1e4, s_max=5e5)
    if np.isnan(alpha):
        return 1e6  # penalise failed fits
    return abs(alpha - target_slope)


def loss_full_pearson(sim_hic: np.ndarray, exp_hic: np.ndarray) -> float:
    """
    Negative Pearson r in log space (minimise → maximise correlation).
    """
    return -pearson_log(sim_hic, exp_hic)


def loss_nucleolus_rg(rg_log_path: str, target_rg: float = 12.0) -> float:
    """
    L1 distance between mean nucleolus Rg from the run and target.

    target_rg in σ units (≈ 300–400 nm / 30 nm·σ⁻¹ = 10–13 σ).
    """
    try:
        import pandas as pd
        df = pd.read_csv(rg_log_path, sep="\t")
        mean_rg = df["Rg_nucleolus"].mean()
        return abs(mean_rg - target_rg)
    except Exception:
        return 1e6


# ──────────────────────────────────────────────────────────────────────────────
# Calibration runner
# ──────────────────────────────────────────────────────────────────────────────

def run_calibration_simulation(
    base_config_path: str,
    param_overrides: dict,
    n_short_steps: int = 200_000,
    base_dir: str = "data/calibration",
) -> tuple[np.ndarray, str, str]:
    """
    Run a short simulation with overridden parameters and return the Hi-C map.

    Used inside the calibration loop. Each call:
      1. Writes a temporary config.yaml with overridden parameters
      2. Runs simulate.run() (abbreviated: fewer steps)
      3. Returns (hic_mean, out_dir, rg_log_path)

    Parameters
    ----------
    base_config_path : original config.yaml
    param_overrides  : dict of parameters to override (e.g. {"k_angle": 3.5})
    n_short_steps    : production steps for calibration (much less than full run)

    Returns
    -------
    hic_mean : np.ndarray  mean contact map from the short run
    out_dir  : str         path to output directory
    rg_log   : str         path to nucleolus Rg log
    """
    # Load and patch config
    with open(base_config_path) as f:
        cfg = yaml.safe_load(f)

    cfg["n_sample_steps"]  = n_short_steps
    cfg["n_equil_steps"]   = n_short_steps // 5
    cfg["sample_period"]   = max(1000, n_short_steps // 50)

    cfg.update(param_overrides)

    # Write to a temp file
    tmp_dir = tempfile.mkdtemp()
    tmp_cfg = str(Path(tmp_dir) / "config_cal.yaml")
    with open(tmp_cfg, "w") as f:
        yaml.dump(cfg, f)

    try:
        from .simulate import run as sim_run
        out_dir = sim_run(tmp_cfg, base_dir=base_dir)

        hic_mean = np.load(str(out_dir / "hic_mean.npy"))
        rg_log   = str(out_dir / "nucleolus_rg.log")

        return hic_mean, str(out_dir), rg_log

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class HierarchicalCalibrator:
    """
    Multi-level calibration against experimental Hi-C.

    Example
    -------
    cal = HierarchicalCalibrator("config.yaml", "yeast_hic.mcool", resolution=5000)
    best_params = cal.calibrate(n_trials_per_level=10)
    cal.write_best_config("config_calibrated.yaml", best_params)
    """

    def __init__(
        self,
        config_path: str,
        hic_path: str,
        resolution: int = 5_000,
        target_ps_slope: float = 1.0,
        target_rg_sigma: float = 12.0,
    ):
        self.config_path     = config_path
        self.hic_path        = hic_path
        self.resolution      = resolution
        self.target_ps_slope = target_ps_slope
        self.target_rg_sigma = target_rg_sigma

        print(f"Loading experimental Hi-C from {hic_path} …")
        self.exp_hic = load_cool(hic_path, resolution=resolution)
        print(f"  Matrix shape: {self.exp_hic.shape}")

        self.ptc = Protocol(config_path)

    # ── Level 1: P(s) slope → k_angle ─────────────────────────────────────

    def calibrate_k_angle(
        self,
        k_angle_range: tuple = (0.5, 8.0),
        n_trials: int = 8,
    ) -> float:
        """
        Grid search over k_angle to match the P(s) slope.

        Returns best k_angle value.
        """
        from .genome import build_bead_table
        table = build_bead_table(self.ptc.bin_size)

        candidates = np.linspace(*k_angle_range, n_trials)
        best_loss  = np.inf
        best_k     = candidates[0]

        print(f"\n[Level 1] Calibrating k_angle in {k_angle_range} ({n_trials} trials) …")
        for k in candidates:
            hic, out_dir, rg_log = run_calibration_simulation(
                self.config_path,
                {"k_angle": float(k)},
            )
            loss = loss_ps_slope(hic, table, self.ptc.bin_size, self.target_ps_slope)
            print(f"  k_angle={k:.2f}  →  P(s) slope loss={loss:.4f}")
            if loss < best_loss:
                best_loss = loss
                best_k    = k

        print(f"  Best k_angle: {best_k:.2f}  (loss={best_loss:.4f})")
        return float(best_k)

    # ── Level 2: nucleolus Rg → epsilon_nucleolus ─────────────────────────

    def calibrate_epsilon_nucleolus(
        self,
        eps_range: tuple = (1.0, 8.0),
        n_trials: int = 6,
        k_angle: Optional[float] = None,
    ) -> float:
        """
        Grid search over epsilon_nucleolus to match the target nucleolus Rg.

        Returns best epsilon_nucleolus.
        """
        candidates = np.linspace(*eps_range, n_trials)
        best_loss  = np.inf
        best_eps   = candidates[0]
        overrides  = {} if k_angle is None else {"k_angle": k_angle}

        print(f"\n[Level 2] Calibrating ε_nucleolus in {eps_range} ({n_trials} trials) …")
        for eps in candidates:
            hic, out_dir, rg_log = run_calibration_simulation(
                self.config_path,
                {**overrides, "epsilon_nucleolus": float(eps)},
            )
            loss = loss_nucleolus_rg(rg_log, self.target_rg_sigma)
            print(f"  ε_nucl={eps:.2f}  →  Rg loss={loss:.4f}")
            if loss < best_loss:
                best_loss = loss
                best_eps  = eps

        print(f"  Best ε_nucleolus: {best_eps:.2f}  (loss={best_loss:.4f})")
        return float(best_eps)

    # ── Level 3+4: full map Pearson → all params ───────────────────────────

    def calibrate_full(
        self,
        param_grid: Optional[dict] = None,
        n_sobol: int = 20,
        best_k_angle: float = 2.0,
        best_eps_nucl: float = 3.0,
    ) -> dict:
        """
        Sobol search over {k_angle, epsilon_nucleolus, k_centromere, hic_cutoff}
        to maximise Pearson r against the experimental Hi-C.

        Returns dict of best parameters.
        """
        from scipy.stats.qmc import Sobol

        bounds = param_grid or {
            "k_angle"          : (max(0.5, best_k_angle - 1.5), best_k_angle + 2.0),
            "epsilon_nucleolus": (max(1.0, best_eps_nucl - 1.0), best_eps_nucl + 2.0),
            "k_centromere"     : (5.0, 40.0),
            "hic_cutoff"       : (1.2, 3.0),
        }

        keys   = list(bounds.keys())
        lows   = np.array([bounds[k][0] for k in keys])
        highs  = np.array([bounds[k][1] for k in keys])

        sampler = Sobol(d=len(keys), scramble=True, seed=self.ptc.seed)
        samples = sampler.random(n_sobol)
        params  = lows + samples * (highs - lows)

        best_r      = -np.inf
        best_params = {}

        print(f"\n[Level 3+4] Sobol search: {n_sobol} trials …")
        for i, row in enumerate(params):
            overrides = {k: float(v) for k, v in zip(keys, row)}
            print(f"  Trial {i+1}/{n_sobol}: {overrides}")

            hic, out_dir, rg_log = run_calibration_simulation(
                self.config_path, overrides,
            )
            r = pearson_log(hic, self.exp_hic)
            print(f"    Pearson r = {r:.4f}")

            if r > best_r:
                best_r      = r
                best_params = overrides

        print(f"\n  Best Pearson r: {best_r:.4f}")
        print(f"  Best params:    {best_params}")
        return best_params

    def calibrate(self, n_trials_per_level: int = 8) -> dict:
        """Run full hierarchical calibration and return best parameter dict."""
        k_angle  = self.calibrate_k_angle(n_trials=n_trials_per_level)
        eps_nucl = self.calibrate_epsilon_nucleolus(n_trials=n_trials_per_level, k_angle=k_angle)
        best     = self.calibrate_full(
            n_sobol       = n_trials_per_level * 3,
            best_k_angle  = k_angle,
            best_eps_nucl = eps_nucl,
        )
        return best

    def write_best_config(self, output_path: str, best_params: dict):
        """Write a new config.yaml with the best calibrated parameters."""
        with open(self.config_path) as f:
            cfg = yaml.safe_load(f)
        cfg.update(best_params)
        with open(output_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"\nCalibrated config written to: {output_path}")
