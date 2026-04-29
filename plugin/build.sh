#!/usr/bin/env bash
#
# Build and install the hoomd_ellipsoid plugin into the active conda env.
#
# Usage (from the plugin/ directory, with the hoomd-nucleus-env activated):
#   ./build.sh           # configure + build + install
#   ./build.sh clean     # wipe build/ first
#
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${1:-}" == "clean" ]]; then
    rm -rf build
fi

# Locate the active python and the conda prefix. We install the plugin into
# the same site-packages as hoomd, so `import hoomd_ellipsoid` just works.
PYTHON=${PYTHON:-$(command -v python)}
if [[ -z "${PYTHON}" ]]; then
    echo "Cannot find python. Activate the hoomd-nucleus-env conda env first." >&2
    exit 1
fi

CONDA_PREFIX_GUESS=$("${PYTHON}" -c "import sys, os; print(os.environ.get('CONDA_PREFIX', sys.prefix))")
SITE_PACKAGES=$("${PYTHON}" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")

echo "python:        ${PYTHON}"
echo "conda prefix:  ${CONDA_PREFIX_GUESS}"
echo "site-packages: ${SITE_PACKAGES}"

cmake -B build \
    -DCMAKE_PREFIX_PATH="${CONDA_PREFIX_GUESS}" \
    -DCMAKE_INSTALL_PREFIX="${SITE_PACKAGES}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="${PYTHON}"

cmake --build build -j"$(nproc)"
cmake --install build

echo
echo "Installed hoomd_ellipsoid into ${SITE_PACKAGES}/hoomd_ellipsoid/"
echo "Try:  ${PYTHON} -c 'from hoomd_ellipsoid import EllipsoidConfinement; print(EllipsoidConfinement)'"
