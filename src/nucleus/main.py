#! /usr/bin/env python
# Based on Rémy Greinhofer (rgreinho) tutorial on subcommands in docopt
# https://github.com/rgreinho/docopt-subcommands-example

"""

usage:
    nucleus [-hv] <command> [<args>...]

options:
    -h, --help                  shows the help
    -v, --version               shows the version

The subcommands are:
    run                     run the simulation.
    hic                     generate Hi-C maps from simulation output.
    compare                 compare a simulated balanced map to an experimental one.
    render                  render a GSD trajectory to PNG / PNG-sequence / MP4.


"""

from docopt import docopt
from docopt import DocoptExit
import nucleus.commands as cmd
from nucleus.version import __version__


def main():
    args = docopt(__doc__, version=__version__, options_first=True)
    command_name = args.pop("<command>").capitalize()

    command_args = args.pop("<args>")
    if command_args is None:
        command_args = {}

    try:
        command_class = getattr(cmd, command_name)
    except AttributeError:
        print("Unknown command.")
        raise DocoptExit()
    command = command_class(command_args, args)
    command.execute()


if __name__ == "__main__":
    main()
