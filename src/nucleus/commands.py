"""
CLI commands for hoomd-nucleus (docopt style, matching hoomd-meiosis).

Usage
-----
  nucleus run       --config=FILE [--data=DIR]
  nucleus calibrate --config=FILE --hic=FILE [--resolution=INT] [--trials=INT]
  nucleus hic       --config=FILE --gsd=FILE [--skip=INT]
  nucleus summary   --config=FILE
  nucleus (-h | --help)

Options
-------
  --config=FILE      Path to config.yaml                [default: config.yaml]
  --data=DIR         Output directory                   [default: data]
  --hic=FILE         Experimental Hi-C file (.cool or .mcool)
  --resolution=INT   Hi-C resolution in bp              [default: 5000]
  --trials=INT       Number of calibration trials       [default: 8]
  --gsd=FILE         Path to trajectory GSD file
  --skip=INT         Use 1 frame per N (Hi-C extraction) [default: 1]
  -h --help          Show this help
"""

from __future__ import annotations

import sys


def main():
    try:
        from docopt import docopt
    except ImportError:
        print("docopt not installed. Run: pip install docopt")
        sys.exit(1)

    args = docopt(__doc__)

    if args["run"]:
        _cmd_run(args)
    elif args["calibrate"]:
        _cmd_calibrate(args)
    elif args["hic"]:
        _cmd_hic(args)
    elif args["summary"]:
        _cmd_summary(args)


def _cmd_run(args: dict):
    from .simulate import run
    from .methods  import print_summary
    from .protocol import Protocol

    config = args["--config"] or "config.yaml"
    data   = args["--data"]   or "data"

    ptc = Protocol(config)
    print_summary(ptc)
    run(config, base_dir=data)


def _cmd_calibrate(args: dict):
    from .calibrate import HierarchicalCalibrator

    config     = args["--config"]     or "config.yaml"
    hic_path   = args["--hic"]
    resolution = int(args["--resolution"] or 5000)
    n_trials   = int(args["--trials"]     or 8)

    if hic_path is None:
        print("ERROR: --hic is required for calibration.")
        sys.exit(1)

    cal = HierarchicalCalibrator(config, hic_path, resolution=resolution)
    best = cal.calibrate(n_trials_per_level=n_trials)
    cal.write_best_config("config_calibrated.yaml", best)


def _cmd_hic(args: dict):
    from .protocol import Protocol
    from .build    import build_snapshot
    from .hic      import extract_ensemble_maps, save_ensemble
    from .genome   import total_n_beads
    import numpy as np

    config   = args["--config"] or "config.yaml"
    gsd_path = args["--gsd"]
    skip     = int(args["--skip"] or 1)

    if gsd_path is None:
        print("ERROR: --gsd is required.")
        sys.exit(1)

    ptc = Protocol(config)
    _, table, _, n_bins = build_snapshot(ptc)

    maps = extract_ensemble_maps(gsd_path, table, n_bins, ptc.hic_cutoff, skip=skip)
    out  = gsd_path.replace(".gsd", "_hic_ensemble.npy")
    save_ensemble(maps, out)


def _cmd_summary(args: dict):
    from .protocol import Protocol
    from .methods  import print_summary

    config = args["--config"] or "config.yaml"
    ptc = Protocol(config)
    print_summary(ptc)
