"""
Trajectory rendering for hoomd-nucleus.

Wraps the `fresnel` ray-tracing renderer (same authors as HOOMD-blue, native
GSD support, gratuit) into a single high-level API plus the `nucleus render`
CLI. The goal is "you point it at a trajectory_*.gsd and it produces a
publication-quality PNG (or PNG sequence) out of the box".

Default colour scheme follows the canonical schematic legend, with a thin
black outline on every bead so the white backbone reads:

    dna   white                       the bulk chromatin backbone
    cen   pink                        the centromere cluster near the SPB
    telo  blue                        the peripheral telomere foci
    rdna  pale yellow                 the nucleolar rDNA condensate
    spb   green, larger               the spindle-pole-body anchor

The nucleus envelope can optionally be drawn as a faint transparent sphere
to give the viewer a sense of confinement; the nucleolar ellipsoid mesh
(produced by build.set_chromosomes when `blender: true`) can also be loaded
if present.

Two rendering paths:

    preview        rasteriser-style, very fast, no caustics or AO.
                   Used for animation frames and quick checks.
    pathtrace      Monte-Carlo path tracer, slow but produces soft
                   shadows / subtle ambient bounces. Used for the single
                   hero frame (default for `nucleus render` with one frame).

`nucleus render` usage examples
-------------------------------

    nucleus render -i trajectory_000.gsd -o still.png
    nucleus render -i trajectory_000.gsd -o still.png --frame 0
    nucleus render -i trajectory_000.gsd -o anim/  --animate
    nucleus render -i trajectory_000.gsd -o still.png --no-nucleus --width 1600

See `nucleus render --help` for the full option list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import gsd.hoomd
import numpy as np

import nucleus.genome as gn


# ---------------------------------------------------------------------------
# Default visual style
# ---------------------------------------------------------------------------
#
# Colours are sRGB tuples in [0, 1]. fresnel.color.linear() linearises them
# at render time. Picked from a single warm-cool palette tuned against a
# neutral grey background so the nucleolus / telomere / centromere clusters
# all read at a glance.

# Colour code fixed to match the canonical schematic legend:
#   Backbone DNA -> white   Centromere -> pink   Telomere -> blue
#   rDNA/Nucleolus -> pale yellow   SPB -> green
# The white backbone is only legible thanks to the black bead outline
# (_OUTLINE_WIDTH), exactly as in the 2D schematic.
_TYPE_COLOR_SRGB: dict[str, tuple[float, float, float]] = {
    "dna":  (1.00, 1.00, 1.00),   # white  (backbone DNA)
    "cen":  (0.82, 0.55, 0.63),   # pink   (centromere), slightly deeper rose
    "telo": (0.18, 0.43, 0.71),   # blue   (telomere)
    "rdna": (0.97, 0.95, 0.74),   # pale yellow (rDNA / nucleolus)
    "spb":  (0.24, 0.72, 0.26),   # green  (SPB)
}

# Thin black silhouette outline on every bead, in sigma units. This is what
# makes the white backbone read against the near-white background, and gives
# the whole render the crisp "inked" look of the schematic.
_OUTLINE_WIDTH: float = 0.05

# Per-type bead radii in sigma units. The polymer beads sit at sigma=1, so a
# radius of 0.5 means spheres are tangent at the equilibrium bond length.
# Special types are inflated above 0.5 so the small clusters (16 cen, 32 telo,
# 1 spb) read clearly against the ~6000 bulk dna spheres — without inflation
# they get visually absorbed in the chromatin background even at 4K renders.
_TYPE_RADIUS: dict[str, float] = {
    "dna":  0.5,
    "cen":  0.65,    # 16-bead cluster near SPB; needs to pop (tune via
                     # --cen-radius; below ~0.6 it blends into the dna)
    "telo": 0.80,    # 32 peripheral foci
    "rdna": 0.55,    # ~2000 beads, big enough on their own
    "spb":  1.4,     # single bead; visually anchors the SPB pole
                     # (still ~1.6x the cen cluster so it reads as the pole,
                     #  but not so big it swamps the chromatin — tune via
                     #  --spb-radius)
}

# Background colour. A very slight off-white keeps the white-sphere
# default from looking like a missing-data white-out.
_BG_COLOUR_SRGB = (0.97, 0.97, 0.97)

# Per-type transparency. Bulk chromatin gets a little spec_trans so the
# cen/telo/spb highlights inside the chromatin volume read through.
_TYPE_SPEC_TRANS: dict[str, float] = {
    "dna":  0.35,
    "cen":  0.0,
    "telo": 0.0,
    "rdna": 0.10,
    "spb":  0.0,
}

# In preview mode (no path tracing) fresnel ignores spec_trans, so a
# transparent dna would render as fully opaque slate and bury everything
# else. We use an opaque-but-non-transparent variant for previews.
_TYPE_SPEC_TRANS_PREVIEW: dict[str, float] = {t: 0.0 for t in _TYPE_SPEC_TRANS}

# Default camera: look at the SPB-nucleolus axis (the simulation's x axis)
# from the +z side with a small turn around y (azimuth) and small tilt
# around x (elevation). World x maps to image x at azimuth=0, so the SPB
# (negative x) lands on the LEFT of the frame and the nucleolus (positive
# x) on the RIGHT — the canonical "yeast Rabl" orientation.
_CAM_AZIMUTH_DEG = 25.0
_CAM_ELEVATION_DEG = 15.0


@dataclass
class RenderConfig:
    """All knobs in one place. Sane defaults from the constants above."""
    width: int = 1200
    height: int = 1200
    pathtrace: bool = True
    samples: int = 16
    light_samples: int = 16
    # Whether to draw the nucleus envelope and nucleolus ellipsoid as
    # faint transparent context. The envelope is always available
    # (sphere of radius R); the nucleolus mesh is loaded only if its
    # OBJ is found next to the trajectory.
    show_nucleus_envelope: bool = True
    show_nucleolus_mesh: bool = True
    envelope_alpha: float = 0.06
    bg_colour: tuple[float, float, float] = _BG_COLOUR_SRGB
    azimuth_deg: float = _CAM_AZIMUTH_DEG
    elevation_deg: float = _CAM_ELEVATION_DEG
    margin: float = 0.05
    # Per-type overrides. Empty = use module defaults.
    colours: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    radii: dict[str, float] = field(default_factory=dict)
    spec_trans: dict[str, float] = field(default_factory=dict)

    def colour_for(self, type_name: str) -> tuple[float, float, float]:
        return self.colours.get(type_name, _TYPE_COLOR_SRGB.get(type_name, (0.5, 0.5, 0.5)))

    def radius_for(self, type_name: str) -> float:
        return float(self.radii.get(type_name, _TYPE_RADIUS.get(type_name, 0.5)))

    def spec_trans_for(self, type_name: str) -> float:
        table = _TYPE_SPEC_TRANS if self.pathtrace else _TYPE_SPEC_TRANS_PREVIEW
        return float(self.spec_trans.get(type_name, table.get(type_name, 0.0)))


# ---------------------------------------------------------------------------
# Frame loading
# ---------------------------------------------------------------------------

def _load_frame(traj_path: str, frame_index: int) -> gsd.hoomd.Frame:
    with gsd.hoomd.open(name=traj_path, mode="r") as traj:
        n = len(traj)
        if n == 0:
            raise ValueError(f"trajectory has no frames: {traj_path}")
        # Translate negative indices Python-style.
        idx = frame_index if frame_index >= 0 else n + frame_index
        if not (0 <= idx < n):
            raise IndexError(f"frame {frame_index} out of range (n={n}) for {traj_path}")
        return traj[idx]


def _frame_groups(frame: gsd.hoomd.Frame, cfg: RenderConfig):
    """Group particles by type. Returns list of (type_name, positions, colour,
    radius, spec_trans) tuples in the order found in the frame.
    """
    pos = np.asarray(frame.particles.position, dtype=np.float32)
    typeid = np.asarray(frame.particles.typeid, dtype=np.int32)
    type_names = list(frame.particles.types)
    groups = []
    for t_idx, t_name in enumerate(type_names):
        mask = typeid == t_idx
        if not mask.any():
            continue
        groups.append((
            t_name,
            pos[mask],
            cfg.colour_for(t_name),
            cfg.radius_for(t_name),
            cfg.spec_trans_for(t_name),
        ))
    return groups


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------

def _make_scene(frame: gsd.hoomd.Frame, cfg: RenderConfig,
                envelope_radius: float | None = None,
                nucleolus_mesh_path: str | None = None):
    """Build a fresnel Scene with the particles + optional context geometry."""
    import fresnel

    scene = fresnel.Scene()
    scene.background_color = fresnel.color.linear(cfg.bg_colour)
    scene.background_alpha = 1.0

    # --- Particles, one geometry layer per bead type ----------------------
    # Separate layers let us give each type its own material (transparency
    # in particular): the dna chromatin gets spec_trans>0 so the highlight
    # types buried in the bulk (cen, spb) read through.
    for t_name, t_pos, t_colour, t_radius, t_st in _frame_groups(frame, cfg):
        layer = fresnel.geometry.Sphere(scene, N=t_pos.shape[0], outline_width=_OUTLINE_WIDTH)
        layer.position[:] = t_pos
        layer.radius[:] = np.full(t_pos.shape[0], t_radius, dtype=np.float32)
        layer.color[:] = fresnel.color.linear([t_colour] * t_pos.shape[0])
        layer.material = fresnel.material.Material(
            color=fresnel.color.linear(t_colour),
            primitive_color_mix=1.0,
            roughness=0.55,
            specular=0.4,
            spec_trans=float(t_st),
            metal=0.0,
        )
        # Solid black silhouette, unlit, like the ink outline in the schematic.
        layer.outline_material = fresnel.material.Material(
            color=(0.0, 0.0, 0.0), solid=1.0,
        )

    # --- Optional: nucleus envelope ---------------------------------------
    # Drawn as a single big sphere behind everything. fresnel can't do
    # wireframe but a translucent solid reads as confinement when path
    # tracing is on. The preview rasteriser does NOT honour spec_trans, so
    # the envelope would occlude everything — skip it in preview mode.
    if cfg.show_nucleus_envelope and envelope_radius is not None and cfg.pathtrace:
        env = fresnel.geometry.Sphere(scene, N=1, outline_width=0.0)
        env.position[:] = [(0.0, 0.0, 0.0)]
        env.radius[:] = [float(envelope_radius)]
        env.color[:] = fresnel.color.linear([(0.85, 0.88, 0.92)])
        env.material = fresnel.material.Material(
            color=fresnel.color.linear((0.85, 0.88, 0.92)),
            primitive_color_mix=1.0,
            roughness=0.9,
            specular=0.0,
            spec_trans=1.0 - float(cfg.envelope_alpha),
        )

    # --- Optional: nucleolus mesh -----------------------------------------
    # Same caveat as the envelope: spec_trans is meaningless in preview mode.
    if cfg.show_nucleolus_mesh and nucleolus_mesh_path and os.path.exists(nucleolus_mesh_path) and cfg.pathtrace:
        verts, faces = _load_obj_mesh(nucleolus_mesh_path)
        if verts is not None and faces is not None:
            tri = verts[faces]                # (n_tri, 3, 3)
            mesh = fresnel.geometry.Mesh(scene, vertices=tri.reshape(-1, 3))
            mesh.color[:] = fresnel.color.linear([(0.95, 0.78, 0.55)] * (tri.size // 3))
            mesh.material = fresnel.material.Material(
                color=fresnel.color.linear((0.95, 0.78, 0.55)),
                primitive_color_mix=0.0,
                roughness=0.6,
                spec_trans=0.85,
            )

    # --- Camera + lights --------------------------------------------------
    # Start with a "front" camera that maps world x to screen x (SPB on the
    # left, nucleolus on the right), then orbit it for a 3D feel.
    fitted = fresnel.camera.Orthographic.fit(scene, view='front', margin=cfg.margin)
    scene.camera = fitted
    scene.lights = fresnel.light.lightbox()
    _orbit_camera(scene, cfg.azimuth_deg, cfg.elevation_deg)
    return scene


def _orbit_camera(scene, azimuth_deg: float, elevation_deg: float) -> None:
    """Rotate the camera around the scene centre."""
    import math
    cam = scene.camera
    look_at = np.asarray(cam.look_at, dtype=np.float64)
    pos = np.asarray(cam.position, dtype=np.float64)
    up = np.asarray(cam.up, dtype=np.float64)

    centre = look_at
    radius_vec = pos - centre

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)

    # Rotate around world-up (y).
    cy, sy = math.cos(az), math.sin(az)
    R_y = np.array([[ cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    radius_vec = R_y @ radius_vec

    # Then around the new right (x of rotated frame, approximated as world x).
    cx, sx = math.cos(el), math.sin(el)
    R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    radius_vec = R_x @ radius_vec

    cam.position = (centre + radius_vec).tolist()
    cam.up = (R_x @ up).tolist()


def _load_obj_mesh(path: str):
    """Tiny OBJ loader: vertices + triangle faces only. Returns (V, F)."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
                elif line.startswith("f "):
                    # OBJ faces are 1-indexed; format can be "i", "i/t", "i/t/n"
                    idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
                    # Triangulate fan if it's a quad/polygon.
                    for k in range(1, len(idx) - 1):
                        faces.append([idx[0], idx[k], idx[k + 1]])
    except OSError:
        return None, None
    if not verts or not faces:
        return None, None
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_frame(
    traj_path: str,
    output_path: str,
    *,
    frame: int = -1,
    cfg: RenderConfig | None = None,
    envelope_radius: float | None = None,
    nucleolus_mesh_path: str | None = None,
) -> str:
    """Render one frame of a GSD trajectory to a PNG."""
    import fresnel
    import PIL.Image as PILImage

    cfg = cfg or RenderConfig()
    fr = _load_frame(traj_path, frame)
    scene = _make_scene(
        fr, cfg,
        envelope_radius=envelope_radius,
        nucleolus_mesh_path=nucleolus_mesh_path,
    )

    if cfg.pathtrace:
        out = fresnel.pathtrace(
            scene, w=cfg.width, h=cfg.height,
            samples=cfg.samples, light_samples=cfg.light_samples,
        )
    else:
        out = fresnel.preview(scene, w=cfg.width, h=cfg.height)

    # fresnel.ImageArray doesn't implement the numpy array protocol; slicing
    # with [:] yields the proper (H, W, 4) uint8 ndarray.
    pixels = out[:]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    PILImage.fromarray(pixels, mode="RGBA").save(output_path)
    return output_path


def render_animation(
    traj_path: str,
    output_dir: str,
    *,
    frames: Sequence[int] | None = None,
    cfg: RenderConfig | None = None,
    envelope_radius: float | None = None,
    nucleolus_mesh_path: str | None = None,
    filename_pattern: str = "frame_{:05d}.png",
    encode_mp4: bool = False,
    fps: int = 12,
) -> list[str]:
    """Render multiple frames to a directory. When `encode_mp4` is true and
    `imageio_ffmpeg` is available, also writes <output_dir>/animation.mp4.
    """
    cfg = cfg or RenderConfig()
    if cfg.pathtrace and cfg.samples > 8 and frames is None:
        # Path-tracing every frame at 16 samples is overkill for animation.
        cfg = RenderConfig(**{**cfg.__dict__, "pathtrace": False})

    os.makedirs(output_dir, exist_ok=True)

    with gsd.hoomd.open(name=traj_path, mode="r") as traj:
        n_frames = len(traj)

    if frames is None:
        frame_indices = list(range(n_frames))
    else:
        frame_indices = [(i if i >= 0 else n_frames + i) for i in frames]

    paths: list[str] = []
    for k, idx in enumerate(frame_indices):
        out_path = os.path.join(output_dir, filename_pattern.format(k))
        render_frame(
            traj_path, out_path,
            frame=idx, cfg=cfg,
            envelope_radius=envelope_radius,
            nucleolus_mesh_path=nucleolus_mesh_path,
        )
        paths.append(out_path)
        print(f"[render] frame {k + 1:>4}/{len(frame_indices)} -> {os.path.basename(out_path)}")

    if encode_mp4:
        mp4_path = os.path.join(output_dir, "animation.mp4")
        try:
            _encode_mp4_from_pngs(paths, mp4_path, fps=fps)
            print(f"[render] encoded animation -> {mp4_path}")
        except Exception as exc:
            print(f"[render] mp4 encoding skipped: {exc}")

    return paths


def _encode_mp4_from_pngs(png_paths: Iterable[str], out_path: str, *, fps: int) -> None:
    """Use imageio (with the ffmpeg plugin) to stitch a PNG sequence."""
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError(
            "encoding requires imageio + imageio-ffmpeg; "
            "install with 'pip install imageio imageio-ffmpeg'"
        ) from exc
    with imageio.get_writer(out_path, fps=int(fps), codec="libx264", quality=8) as writer:
        for p in png_paths:
            writer.append_data(imageio.imread(p))


# ---------------------------------------------------------------------------
# Convenience helpers for the CLI
# ---------------------------------------------------------------------------

def _autodiscover_context(traj_path: str) -> tuple[float | None, str | None]:
    """Locate the nucleus radius and nucleolus mesh next to the trajectory.

    Returns (envelope_radius, nucleolus_mesh_path). Either may be None.
    """
    traj_dir = os.path.dirname(os.path.abspath(traj_path))
    envelope_radius: float | None = None
    mesh_path: str | None = None

    npz = os.path.join(traj_dir, "configuration.npz")
    if os.path.exists(npz):
        with np.load(npz, allow_pickle=False) as data:
            # nucleus_radius is not in configuration.npz directly, but we can
            # recover it from the box dimensions written into the GSD frame
            # via the trajectory itself. Skip here; caller does it via frame.
            pass

    cfg_yaml = os.path.join(traj_dir, "config.yaml")
    if os.path.exists(cfg_yaml):
        # Light parse: just look for the `nucleus_radius` field.
        try:
            import yaml
            with open(cfg_yaml) as f:
                cfg = yaml.safe_load(f) or {}
            R = cfg.get("nucleus_radius")
            if R is not None and R != "null":
                envelope_radius = float(R)
        except Exception:
            pass

    if envelope_radius is None:
        # Fall back to box: HOOMD stores box dim, we know box = 4*R.
        try:
            with gsd.hoomd.open(name=traj_path, mode="r") as traj:
                box = traj[0].configuration.box
                envelope_radius = float(box[0]) / 4.0
        except Exception:
            envelope_radius = None

    obj = os.path.join(traj_dir, "nucleolus_ellipsoid.obj")
    if os.path.exists(obj):
        mesh_path = obj

    return envelope_radius, mesh_path


def render_cli(
    traj_path: str,
    output: str,
    *,
    frame: int | None = None,
    animate: bool = False,
    width: int = 1200,
    height: int = 1200,
    samples: int = 16,
    no_pathtrace: bool = False,
    no_envelope: bool = False,
    no_mesh: bool = False,
    azimuth: float | None = None,
    elevation: float | None = None,
    dna_radius: float | None = None,
    cen_radius: float | None = None,
    telo_radius: float | None = None,
    rdna_radius: float | None = None,
    spb_radius: float | None = None,
    fps: int = 12,
    encode_mp4: bool = False,
) -> list[str]:
    """High-level entry point used by the `nucleus render` subcommand."""
    envelope_radius, mesh_path = _autodiscover_context(traj_path)

    cfg = RenderConfig(
        width=int(width),
        height=int(height),
        samples=int(samples),
        pathtrace=not bool(no_pathtrace),
        show_nucleus_envelope=not bool(no_envelope),
        show_nucleolus_mesh=not bool(no_mesh),
        azimuth_deg=(_CAM_AZIMUTH_DEG if azimuth is None else float(azimuth)),
        elevation_deg=(_CAM_ELEVATION_DEG if elevation is None else float(elevation)),
    )
    # Per-type radius overrides. Only the ones the caller passed land in
    # cfg.radii; the rest fall back to the module defaults in _TYPE_RADIUS.
    _radius_overrides = {
        "dna": dna_radius,
        "cen": cen_radius,
        "telo": telo_radius,
        "rdna": rdna_radius,
        "spb": spb_radius,
    }
    for _t_name, _r in _radius_overrides.items():
        if _r is not None:
            cfg.radii[_t_name] = float(_r)

    if animate:
        return render_animation(
            traj_path, output,
            cfg=cfg,
            envelope_radius=envelope_radius,
            nucleolus_mesh_path=mesh_path,
            fps=fps,
            encode_mp4=encode_mp4,
        )
    out = render_frame(
        traj_path, output,
        frame=(-1 if frame is None else int(frame)),
        cfg=cfg,
        envelope_radius=envelope_radius,
        nucleolus_mesh_path=mesh_path,
    )
    print(f"[render] wrote {out}")
    return [out]
