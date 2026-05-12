# Recompiling HOOMD-blue for hoomd-nucleus performance

The biggest single-rep speedup available to this project is **rebuilding
HOOMD-blue from source with `-march=native`**. The conda-forge HOOMD CPU
package is shipped with SSE3-only baseline x86_64 codegen so it runs on any
machine — but it leaves AVX2/FMA/AVX-VNNI unused on every modern CPU. The
pair force (58 % of the MD step in this project) is by far the most
vectorisation-sensitive piece, so the impact is substantial.

This document is a one-shot recipe. Expected gain on this codebase /
hardware: **30 – 50 %** on top of the in-tree optimisations already
landed (which gave another ~10 %), for a combined ~40 – 55 % speedup vs.
the conda-forge HOOMD baseline.

## What we know about the current install

```
hoomd.version.version       = 6.1.1
hoomd.version.compile_flags = "DOUBLE[SINGLE] SSE SSE2 SSE3"
hoomd.version.gpu_enabled   = False
hoomd.version.mpi_enabled   = False     (TBB / OpenMP not linked either)
```

i.e. single-thread CPU, SSE3-only SIMD, double precision. On a CPU with
AVX2 + FMA available (`grep -E '^flags' /proc/cpuinfo | head -1`), this
leaves the pair-force throughput at ~50 % of what the hardware can do.

## Recipe (~30 minutes wall-clock)

Use a **second conda env** so the existing one stays intact. The plugin
will be rebuilt against the new HOOMD.

```bash
# 1. Build env (mirror of environment.yml but without the conda-forge hoomd)
mamba create -n hoomd-nucleus-fast python=3.11 \
    cmake>=3.18 cxx-compiler eigen=3.4.* pybind11>=2.12 \
    mpich=4.* mpi4py=4.* \
    gsd=5.0.* h5py=3.11.* matplotlib=3.9.* numpy=2.0.* pyyaml=6.0.* \
    scipy=1.13.* tqdm=4.67.* ipython jupyter \
    -c conda-forge -y

mamba activate hoomd-nucleus-fast
pip install bpy==4.2.* cooler~=0.10 docopt~=0.6.2

# 2. Build HOOMD from source with native CPU codegen.
mkdir -p ~/src && cd ~/src
git clone --recursive --branch v6.1.1 https://github.com/glotzerlab/hoomd-blue.git
cd hoomd-blue

# Critical flags:
#   -march=native -mtune=native: AVX2 / FMA on the bench machine.
#   -O3 -DNDEBUG:                normal release optimisation.
# Do NOT add -ffast-math: it reorders FP operations and would break the
# bit-equivalence claim in the project's correctness contract.
export CXXFLAGS="-O3 -DNDEBUG -march=native -mtune=native"
export CFLAGS="$CXXFLAGS"

cmake -B build -S . \
    -DENABLE_GPU=OFF \
    -DENABLE_MPI=OFF \
    -DENABLE_TBB=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"

cmake --build build -j"$(nproc)"
cmake --install build

# Sanity:
python -c "import hoomd; print(hoomd.version.version, hoomd.version.compile_flags)"
# expected ->   6.1.1   DOUBLE SSE SSE2 SSE3 ... AVX2 FMA ...

# 3. Rebuild the project's plugin against this HOOMD (it already enables
# -march=native in its CMakeLists, so no extra flags needed).
cd /path/to/hoomd-nucleus
pip install -e .
cd plugin && ./build.sh clean
```

After this, the same `nucleus run -i config.yaml` will pick up the new
HOOMD with no code change. The bench (`python perf/bench.py`) should
report ~30–50 % less production-phase time than the conda baseline.

## Optional: TBB-multithreaded HOOMD

Adding `-DENABLE_TBB=ON` plus a `tbb-devel` install lets a single
replicate use multiple cores via TBB's `parallel_for`. The catch for this
project is the workflow: production runs use one MPI rank per replicate
(`mpiexec -n 20`), so the 20 cores are already fully booked by replicate-
level parallelism. TBB threads per rank would oversubscribe and lose to
context switching.

It IS useful when you run a single replicate interactively (debug mode,
`debug_rep_idx: 0` in the YAML, `mpiexec -n 1`) — there the TBB build
nets another ~2–4× per replicate. Not the production hot path.

## Why not single precision?

HOOMD 6.x exposes a compile-time `HOOMD_LONGREAL_SIZE` flag (32 = single,
64 = double). Single precision halves memory bandwidth, doubles SIMD
throughput, and on this codebase would gain another ~30 %. But the
project's spatial scale (1 σ resolution, ~20 σ box) is borderline for
float32, and the chromatin force fields (LJ + harmonic) accumulate small
errors over 4×10⁵ Langevin steps. We recommend trying float32 only after
the user has independently verified that Hi-C maps from a single-rep
float32 trajectory match the float64 ensemble within statistical noise.

## What the in-tree optimisations gave you

These are already landed and require no rebuild beyond running
`./plugin/build.sh clean` once:

| change                                       |  Δ MD step  |
|----------------------------------------------|------------:|
| `SphericalWallLJ` custom plugin (this repo)  |  − 23 %  wall force cost (≈ −5 % full step) |
| Plugin `-march=native` (AVX2/FMA on plugin)  |  − 25 %  ellipsoid plugin cost (≈ −1 % full step) |
| Removed `time.sleep(0.2)` post-production    |  cleanup |
| **Cumulative speedup, single replicate**     |  **− 10.4 %** (119.6 s → 107.2 s on the bench config) |

So the in-tree changes save ~10 %. The HOOMD recompile is the path to the
next +30–50 %.
