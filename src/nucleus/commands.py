from docopt import docopt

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
