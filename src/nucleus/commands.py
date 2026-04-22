from docopt import docopt

import nucleus.run as run


class AbstractCommand:
    """Base class for the commands"""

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

        -i INPUT, --input INPUT                 Path to YAML configuration input file.

    Options:

        -o OUTDIR, --output OUTPUT              Path to the output directory
    """

    def execute(self):
        run.run(config_path=self.args["--input"], outdir=self.args["--output"])
