#!/usr/bin/env bash
# Compile HOOMD-blue from source into a conda env with native CPU code-gen.
#
# Called by `make hoomd-fast`; safe to invoke directly too:
#   bash scripts/build_hoomd.sh <env_prefix> <hoomd_version> <march> <src_dir>
#
# Why: conda-forge ships HOOMD with SSE3-only baseline x86_64 codegen so the
# package runs on any CPU. Modern CPUs have AVX2/FMA/AVX-VNNI that go unused.
# Recompiling locally with -march=native (or -march=x86-64-v3) unlocks
# 30-50% more on the pair-force hot path of this project.

set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "usage: $0 <env_prefix> <hoomd_version> <march> <src_dir>" >&2
    exit 2
fi
ENV_PREFIX="$1"
HOOMD_VERSION="$2"
MARCH="$3"
SRC_DIR="$4"

# --- Sanity checks ---------------------------------------------------------
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    cat >&2 <<EOF
[hoomd-fast] error: '$ENV_PREFIX' has no python.
              Run 'make env' first, or pass ENV_NAME=<your env>.
EOF
    exit 1
fi

# Need git, cmake. Both should be available; cmake comes from the conda env.
command -v git >/dev/null || { echo "[hoomd-fast] need 'git' on PATH" >&2; exit 1; }

# --- Clone / checkout ------------------------------------------------------
if [[ ! -d "$SRC_DIR/.git" ]]; then
    mkdir -p "$(dirname "$SRC_DIR")"
    echo "[hoomd-fast] cloning hoomd-blue v$HOOMD_VERSION -> $SRC_DIR"
    git clone --recursive --depth 1 --branch "v$HOOMD_VERSION" \
        https://github.com/glotzerlab/hoomd-blue.git "$SRC_DIR"
else
    echo "[hoomd-fast] reusing existing clone at $SRC_DIR (will switch to v$HOOMD_VERSION)"
    cd "$SRC_DIR"
    git fetch --depth 1 origin "tag" "v$HOOMD_VERSION"
    git checkout "v$HOOMD_VERSION"
    git submodule update --init --recursive --depth 1
fi
cd "$SRC_DIR"

# --- Compile flags ---------------------------------------------------------
# -O3 -DNDEBUG matches the conda Release defaults.
# -march=$MARCH -mtune=$MARCH unlocks AVX2/FMA on the local CPU.
# IMPORTANT: NO -ffast-math. It reorders FP operations and would change
# Hi-C / Rg statistics. The point is "same physics, faster runtime".
export CXXFLAGS="-O3 -DNDEBUG -march=$MARCH -mtune=$MARCH"
export CFLAGS="$CXXFLAGS"

# Prefer the conda env's compiler so the build is self-contained and uses
# the libstdc++ that the conda env links against. Falls back to system gcc
# if cxx-compiler is not installed (e.g. minimal cluster env).
if [[ -x "$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++" ]]; then
    export CXX="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++"
    export CC="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc"
    echo "[hoomd-fast] using conda compilers: $CXX"
fi

CMAKE_BIN="${CMAKE_BIN:-$ENV_PREFIX/bin/cmake}"
[[ -x "$CMAKE_BIN" ]] || CMAKE_BIN="$(command -v cmake)"

# --- Configure -------------------------------------------------------------
rm -rf build
echo "[hoomd-fast] configuring (CXXFLAGS='$CXXFLAGS')"
"$CMAKE_BIN" -B build -S . \
    -DENABLE_GPU=OFF \
    -DENABLE_MPI=OFF \
    -DENABLE_TBB=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$ENV_PREFIX" \
    -DCMAKE_PREFIX_PATH="$ENV_PREFIX" \
    -DPython_EXECUTABLE="$ENV_PREFIX/bin/python"

# Rationale for the cmake flags:
#   ENABLE_GPU=OFF : CPU-only build (this project does not run on GPU; the
#                    bead count is too small to amortise GPU launches).
#   ENABLE_MPI=OFF : HOOMD's internal MPI domain decomposition is not used;
#                    parallelism is at the replicate level via mpi4py, with
#                    each MPI rank running its own independent HOOMD sim.
#                    Keeping HOOMD's MPI off avoids COMM_WORLD conflicts.
#   ENABLE_TBB=OFF : single-threaded per replicate. Combined with one MPI
#                    rank per CPU core, this is already optimal for the
#                    production workflow (200 replicates / 20 cores in 10
#                    batches). Enabling TBB would oversubscribe.

# --- Compile + install -----------------------------------------------------
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
echo "[hoomd-fast] compiling with $NPROC parallel jobs (this is the long bit, ~15-25 min)"
"$CMAKE_BIN" --build build -j"$NPROC"

echo "[hoomd-fast] installing into $ENV_PREFIX"
"$CMAKE_BIN" --install build

# --- Verify ----------------------------------------------------------------
echo "[hoomd-fast] verifying..."
"$ENV_PREFIX/bin/python" - <<'PY'
import hoomd
print("  HOOMD version :", hoomd.version.version)
print("  Compile flags :", hoomd.version.compile_flags)
PY

echo "[hoomd-fast] done. The conda HOOMD has been replaced by the native build."
echo "[hoomd-fast] Next: 'make plugin' to rebuild the C++ plugin against this HOOMD."
