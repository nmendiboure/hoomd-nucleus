cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(hoomd_ellipsoid LANGUAGES CXX)

# ----------------------------------------------------------------------------
# Locate HOOMD. The HOOMDConfig.cmake shipped with conda-forge hoomd lives at
#   $CONDA_PREFIX/lib/cmake/hoomd/HOOMDConfig.cmake
# Pass -DCMAKE_PREFIX_PATH=$CONDA_PREFIX (or use build.sh).
# ----------------------------------------------------------------------------
find_package(HOOMD 6.0 CONFIG REQUIRED)

# ----------------------------------------------------------------------------
# Detect whether HOOMD itself was compiled with GPU (HIP) support. The HOOMD
# CMake config exports ENABLE_HIP as an INTERFACE_COMPILE_DEFINITION on its
# imported target whenever GPU is available; we mirror that here.
# ----------------------------------------------------------------------------
get_target_property(_hoomd_defs HOOMD::_hoomd INTERFACE_COMPILE_DEFINITIONS)
set(HOOMD_HAS_GPU OFF)
if(_hoomd_defs MATCHES "ENABLE_HIP")
    set(HOOMD_HAS_GPU ON)
    message(STATUS "HOOMD has GPU support; enabling HIP for the plugin.")
    enable_language(HIP)
else()
    message(STATUS "HOOMD has no GPU support; building CPU-only plugin.")
endif()

# ----------------------------------------------------------------------------
# Sources. The .cu file is only compiled when GPU support is available.
# ----------------------------------------------------------------------------
set(_sources
    module.cc
    EllipsoidConfinementForce.cc
)
if(HOOMD_HAS_GPU)
    list(APPEND _sources EllipsoidConfinementForceGPU.cu)
    set_source_files_properties(EllipsoidConfinementForceGPU.cu PROPERTIES LANGUAGE HIP)
endif()

# ----------------------------------------------------------------------------
# Build the python extension. pybind11_add_module is provided by HOOMD's
# imported config; it links pybind11 and sets the right .so naming.
# ----------------------------------------------------------------------------
pybind11_add_module(_ellipsoid SHARED ${_sources} NO_EXTRAS)
target_link_libraries(_ellipsoid PRIVATE HOOMD::_hoomd)
target_compile_features(_ellipsoid PRIVATE cxx_std_17)

# ----------------------------------------------------------------------------
# Install layout: the .so + __init__.py go into a hoomd_ellipsoid/ package
# next to the hoomd package in site-packages, so `import hoomd_ellipsoid`
# resolves it. The default install prefix is set by build.sh.
# ----------------------------------------------------------------------------
set(PLUGIN_INSTALL_DIR "hoomd_ellipsoid"
    CACHE PATH "Directory (relative to CMAKE_INSTALL_PREFIX) for the plugin")

install(TARGETS _ellipsoid LIBRARY DESTINATION ${PLUGIN_INSTALL_DIR})
install(FILES __init__.py DESTINATION ${PLUGIN_INSTALL_DIR})
