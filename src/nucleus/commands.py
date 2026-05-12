from docopt import docopt

import nucleus.compare as compare_mod
import nucleus.hic as hic
import nucleus.run as run


class AbstractCommand:
    """Base class for CLI subcommands."""

    def __init__(self, command_args, global_args):
        self.args = docopt(self.__doc__, argv=command_args)
        self.global_args = global_args

    def execute(self):
        raise NotImplementedError


class Run(AbstractCommand):
    """
    Run the simulation.

    Usage:
        run -i INPUT [-o OUTPUT]

    Arguments:
        -i INPUT, --input INPUT      Path to YAML configuration input file.

    Options:
        -o OUTPUT, --output OUTPUT   Path to the output directory.
    """

    def execute(self):
        run.run(
            config_path=self.args["--input"],
            outdir=self.args["--output"],
        )


class Hic(AbstractCommand):
    """
    Generate an aggregated synthetic Hi-C map from one barcode simulation directory.

    Usage:
        hic -i INPUT

    Arguments:
        -i INPUT, --input INPUT      Barcode directory containing configuration.npz
                                    and trajectory_*.gsd files.
    """

    def execute(self):
        hic.make_hic_from_directory(self.args["--input"])


class Compare(AbstractCommand):
    """
    Compare a simulated balanced Hi-C map to an experimental one at a given resolution.

    Usage:
        compare -s SIM -e EXP -r RES -o OUT

    Arguments:
        -s SIM, --sim SIM          Simulated .mcool (or .cool URI) path.
        -e EXP, --exp EXP          Experimental .mcool (or .cool URI) path.
        -r RES, --resolution RES   Bin size in bp (must exist in both coolers).
        -o OUT, --output OUT       Output prefix (without extension).
    """

    def execute(self):
        compare_mod.compare_balanced_maps(
            sim_cool=self.args["--sim"],
            exp_cool=self.args["--exp"],
            resolution=int(self.args["--resolution"]),
            out_prefix=self.args["--output"],
        )
