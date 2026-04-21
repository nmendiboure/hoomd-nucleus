"""
hoomd-nucleus CLI entry point.

Commands
--------
  nucleus run       --config config.yaml
  nucleus calibrate --config config.yaml --hic yeast.mcool
  nucleus hic       --config config.yaml --gsd data/uid/trajectory.gsd
  nucleus summary   --config config.yaml

See commands.py for implementation.
"""

from .commands import main

if __name__ == "__main__":
    main()
