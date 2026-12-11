from docopt import docopt

import nucleus.compare as compare_mod
import nucleus.hic as hic
import nucleus.render as render_mod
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
        -o OUTPUT, --output OUTPUT   Results go to OUTPUT/data
                                     (default: ./data).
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


class Render(AbstractCommand):
    """
    Render a GSD trajectory to PNG (single frame) or to a PNG sequence.

    Usage:
        render -i INPUT -o OUTPUT [--frame N] [--animate] [--mp4]
               [--width W] [--height H] [--samples S] [--fps FPS]
               [--azimuth DEG] [--elevation DEG]
               [--dna-radius R] [--cen-radius R] [--telo-radius R]
               [--rdna-radius R] [--spb-radius R]
               [--no-pathtrace] [--no-envelope] [--no-mesh]

    Arguments:
        -i INPUT, --input INPUT     Path to a trajectory_*.gsd file.
        -o OUTPUT, --output OUTPUT  Output path (file for a single frame,
                                    directory for --animate).

    Options:
        --frame N         Frame index (negative ok). Default: -1 (last frame).
        --animate         Render every frame to OUTPUT/frame_<NNNNN>.png.
        --mp4             With --animate, also encode OUTPUT/animation.mp4
                          via imageio-ffmpeg (must be installed).
        --width W         Output width in pixels. [default: 1200]
        --height H        Output height in pixels. [default: 1200]
        --samples S       Path-tracing samples per pixel. [default: 16]
        --fps FPS         MP4 frame rate. [default: 12]
        --azimuth DEG     Camera orbit around the vertical axis, in degrees.
                          Negative brings the SPB pole (-x) toward the viewer;
                          positive brings the nucleolus (+x) forward. [default: 25]
        --elevation DEG   Camera tilt above the equator, in degrees. [default: 15]
        --dna-radius R    Sphere radius (sigma units) for the bulk chromatin
                          beads. Omit to use the module default (0.5).
        --cen-radius R    Sphere radius (sigma units) for the centromere beads.
                          Omit to use the module default (0.65).
        --telo-radius R   Sphere radius (sigma units) for the telomere beads.
                          Omit to use the module default (0.8).
        --rdna-radius R   Sphere radius (sigma units) for the rDNA/nucleolus
                          beads. Omit to use the module default (0.55).
        --spb-radius R    Sphere radius (sigma units) for the SPB bead. Omit to
                          use the module default (1.4).
        --no-pathtrace    Use the fast preview rasteriser instead of pathtrace.
        --no-envelope     Skip the faint transparent nucleus envelope.
        --no-mesh         Skip the nucleolar ellipsoid mesh (if present).
    """

    def execute(self):
        frame_str = self.args.get("--frame")
        render_mod.render_cli(
            traj_path=self.args["--input"],
            output=self.args["--output"],
            frame=(int(frame_str) if frame_str else None),
            animate=bool(self.args.get("--animate")),
            width=int(self.args.get("--width") or 1200),
            height=int(self.args.get("--height") or 1200),
            samples=int(self.args.get("--samples") or 16),
            fps=int(self.args.get("--fps") or 12),
            no_pathtrace=bool(self.args.get("--no-pathtrace")),
            no_envelope=bool(self.args.get("--no-envelope")),
            no_mesh=bool(self.args.get("--no-mesh")),
            azimuth=(float(self.args["--azimuth"]) if self.args.get("--azimuth") else None),
            elevation=(float(self.args["--elevation"]) if self.args.get("--elevation") else None),
            dna_radius=(float(self.args["--dna-radius"]) if self.args.get("--dna-radius") else None),
            cen_radius=(float(self.args["--cen-radius"]) if self.args.get("--cen-radius") else None),
            telo_radius=(float(self.args["--telo-radius"]) if self.args.get("--telo-radius") else None),
            rdna_radius=(float(self.args["--rdna-radius"]) if self.args.get("--rdna-radius") else None),
            spb_radius=(float(self.args["--spb-radius"]) if self.args.get("--spb-radius") else None),
            encode_mp4=bool(self.args.get("--mp4")),
        )
