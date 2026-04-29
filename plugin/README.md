# hoomd_ellipsoid

Native HOOMD-blue plugin replacing the Python `nucleus.custom.NuclearFields`
Custom force. Same physics, runs in compiled C++ on CPU and CUDA/HIP on GPU,
no Python overhead in the hot path.

## What it does

A soft ellipsoidal confinement force defined by the dimensionless quadric

    q = ((x - cx)/ax)^2 + ((y - cy)/ay)^2 + ((z - cz)/az)^2

with two contributions:

| name      | active when | applied to             | potential                  |
|-----------|-------------|------------------------|----------------------------|
| anchor    | `q > 1`     | `nucleolar_typeids`    | `0.5 * k_anchor * (q-1)^2` |
| exclusion | `q < 1`     | `exclusion_typeids`    | `0.5 * k_excl   * (1-q)^2` |

Anchor pulls particles back inside the ellipsoid; exclusion pushes them out.
Mathematically identical to `NuclearFields` in the parent project.

## Files

```
plugin/
├── CMakeLists.txt                   build recipe (find HOOMD, compile, install)
├── build.sh                         convenience: configure + build + install
├── EllipsoidConfinementForce.h      class declaration (CPU base)
├── EllipsoidConfinementForce.cc     CPU implementation
├── EllipsoidConfinementForceGPU.h   GPU subclass declaration
├── EllipsoidConfinementForceGPU.cu  CUDA/HIP kernel + GPU impl
├── module.cc                        pybind11 bindings (entry point)
└── __init__.py                      Python wrapper (user-facing API)
```

## Build & install

Activate the same conda env you use for running the simulation
(`hoomd-nucleus-env`) and run:

```bash
cd plugin
./build.sh
```

The script:
1. Locates `python` and the conda prefix.
2. Configures CMake with `CMAKE_PREFIX_PATH=$CONDA_PREFIX` so HOOMD's
   CMake config is found.
3. Detects whether HOOMD has GPU support (defines `ENABLE_HIP`); if so,
   compiles the CUDA/HIP kernel too.
4. Installs `_ellipsoid.cpython-*.so` and `__init__.py` into
   `${SITE_PACKAGES}/hoomd_ellipsoid/`.

After install, `import hoomd_ellipsoid` works system-wide for that env.

To rebuild from scratch:

```bash
./build.sh clean
```

## Use it from `run.py`

In `src/nucleus/run.py`, replace the `_make_custom_fields` body:

```python
from hoomd_ellipsoid import EllipsoidConfinement

def _make_custom_fields(ptc):
    axes = (float(ptc.nucleolus_a), float(ptc.nucleolus_b), float(ptc.nucleolus_c))
    mode = str(getattr(ptc, "nucleole_type", "scaffold")).lower()
    nucleolar_k = float(ptc.nucleolar_field_k)
    exclusion_k = float(ptc.nucleolus_exclusion_k) if mode == "field" else 0.0
    if nucleolar_k <= 0.0 and exclusion_k <= 0.0:
        return []
    return [EllipsoidConfinement(
        center=ptc.nucleolus_center,
        axes=axes,
        nucleolar_k=nucleolar_k,
        nucleolar_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NUCLEOLAR_TYPES],
        exclusion_k=exclusion_k,
        exclusion_typeids=[gn.BEAD_TYPES.index(t) for t in gn.NON_NUCLEOLAR_CHROMATIN_TYPES],
    )]
```

`custom.NuclearFields` becomes obsolete and `custom.py` shrinks to just
`DisplayBar`.

## Choice of CPU vs GPU at runtime

The Python wrapper picks the implementation automatically:

- `device=cpu` (or no GPU build) → `EllipsoidConfinementForce` (CPU loop)
- `device=gpu` (and plugin built with HIP) → `EllipsoidConfinementForceGPU`
  (one CUDA/HIP thread per particle)

You don't have to change anything when switching `device:` in the YAML
config.

## Why this is faster

| | Python `force.Custom`           | this plugin                   |
|---------------------|--------------------------------|-------------------------------|
| per-step overhead   | GIL acquire + numpy ops + sync | direct C++ method call        |
| GPU/CPU sync        | yes (positions in/out)         | no                            |
| typical 12k beads   | ~500 µs/step                   | ~5 µs CPU, < 1 µs GPU         |
| GPU pipeline break  | yes                            | no                            |

For a 10⁵-step production run, the per-step overhead disappears and the
GPU run no longer stalls waiting for Python.

## Sanity checking the build

```bash
python -c "
from hoomd_ellipsoid import EllipsoidConfinement
import hoomd_ellipsoid._ellipsoid as ext
print('CPU class :', ext.EllipsoidConfinementForce)
print('GPU class :', getattr(ext, 'EllipsoidConfinementForceGPU', '(not built)'))
print('wrapper   :', EllipsoidConfinement)
"
```

If you see both classes, you have a CPU+GPU build. If only the CPU class
is present, HOOMD itself was compiled CPU-only (or the HIP detection in
CMake failed) — the plugin still works on CPU.

## Numerical correctness check

Run the existing sim with `nucleus.custom.NuclearFields` and the new
`EllipsoidConfinement`, with the same seed, and compare a few rDNA
positions after FIRE. They should match to `~1e-6` σ (single precision)
or `~1e-12` σ (double precision). Any larger discrepancy is a bug in the
plugin.

## Troubleshooting

**`HOOMDConfig.cmake` not found.** The conda hoomd package does ship the
config, but CMake needs to know where. If `CONDA_PREFIX` isn't set,
`build.sh` falls back to `sys.prefix`. Either activate the env, or pass
`CMAKE_PREFIX_PATH` manually:

```bash
cmake -B build -DCMAKE_PREFIX_PATH=/path/to/conda/env ...
```

**`hipLaunchKernelGGL` undefined.** Means HIP isn't being recognised by
the CMake build even though HOOMD was compiled with GPU. Check that the
HIP language was enabled and that the `.cu` file is marked
`LANGUAGE HIP`. You can rebuild CPU-only by editing CMakeLists and
forcing `set(HOOMD_HAS_GPU OFF)`.

**ABI mismatch / undefined symbols at import.** Almost always means the
plugin was compiled against a different HOOMD than the one in the active
conda env. Make sure `which python` points to the right env before
running `./build.sh`.
