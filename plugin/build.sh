#!/usr/bin/env bash
#
# Compile the hoomd_ellipsoid plugin (CPU) and install it into the active
# conda environment. Run it again whenever the environment is recreated.
#
#   conda activate hoomd-nucleus-env
#   ./plugin/build.sh
#
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=${PYTHON:-$(command -v python || true)}
if [[ -z "${PYTHON}" ]] || ! "${PYTHON}" -c "import hoomd" 2>/dev/null; then
    echo "HOOMD not found. First run:  conda activate hoomd-nucleus-env" >&2
    exit 1
fi

PREFIX=$("${PYTHON}" -c "import sys; print(sys.prefix)")
SITE_PACKAGES=$("${PYTHON}" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")

# Always start clean: a leftover build/ may point to another environment.
rm -rf build

cmake -B build \
    -DCMAKE_PREFIX_PATH="${PREFIX}" \
    -DCMAKE_INSTALL_PREFIX="${SITE_PACKAGES}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="${PYTHON}"
cmake --build build -j
cmake --install build

cd /
"${PYTHON}" -c "from hoomd_ellipsoid import EllipsoidConfinement, SphericalWallLJ"
echo
echo "Plugin OK."
