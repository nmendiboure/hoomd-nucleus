cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(hoomd_ellipsoid LANGUAGES CXX)

# ----------------------------------------------------------------------------
# Locate HOOMD. The HOOMDConfig.cmake shipped with conda-forge hoomd lives at
#   $CONDA_PREFIX/lib/cmake/hoomd/HOOMDConfig.cmake
# Pass -DCMAKE_PREFIX_PATH=$CONDA_PREFIX (or use build.sh).
# ----------------------------------------------------------------------------
find_package(HOOMD 7.0 CONFIG REQUIRED)


# ----------------------------------------------------------------------------
# Sources. The .cu file is only compiled when GPU support is available.
# ----------------------------------------------------------------------------
set(_sources
    module.cc
    EllipsoidConfinementForce.cc
    SphericalWallLJ.cc
)

# ----------------------------------------------------------------------------
# Build the python extension. pybind11_add_module is provided by HOOMD's
# imported config; it links pybind11 and sets the right .so naming.
# ----------------------------------------------------------------------------
pybind11_add_module(_ellipsoid SHARED ${_sources} NO_EXTRAS)
target_link_libraries(_ellipsoid PRIVATE HOOMD::_hoomd)
target_compile_features(_ellipsoid PRIVATE cxx_std_17)

# ----------------------------------------------------------------------------
# Native-CPU code generation. The plugin is always rebuilt for the exact
# machine that runs the simulation (one-shot install into the local conda
# env), so we can safely target every instruction set available locally
# (AVX2 / FMA / AVX-VNNI on modern CPUs). The conda-forge HOOMD itself is
# built for SSE3-only portability; the per-particle hot loops in this
# plugin therefore noticeably outperform their HOOMD counterparts on
# AVX2-capable hardware.
#
# We deliberately do NOT enable -ffast-math: it permits reordering of
# floating-point operations and would break the bit-for-bit force match
# against HOOMD's reference ForceShiftedLJ wall (the project's correctness
# contract is "identical physics, faster runtime").
# ----------------------------------------------------------------------------
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
if(HAS_MARCH_NATIVE)
    target_compile_options(_ellipsoid PRIVATE -march=native -mtune=native)
endif()

# ----------------------------------------------------------------------------
# Install layout: the .so + __init__.py go into a hoomd_ellipsoid/ package
# next to the hoomd package in site-packages, so `import hoomd_ellipsoid`
# resolves it. The default install prefix is set by build.sh.
# ----------------------------------------------------------------------------
set(PLUGIN_INSTALL_DIR "hoomd_ellipsoid"
    CACHE PATH "Directory (relative to CMAKE_INSTALL_PREFIX) for the plugin")

install(TARGETS _ellipsoid LIBRARY DESTINATION ${PLUGIN_INSTALL_DIR})
install(FILES __init__.py DESTINATION ${PLUGIN_INSTALL_DIR})
