// module.cc -- pybind11 entry point exposing the C++ classes to Python.

#include "EllipsoidConfinementForce.h"
#include "SphericalWallLJ.h"

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_ellipsoid, m)
    {
    hoomd_ellipsoid::detail::export_EllipsoidConfinementForce(m);
    hoomd_ellipsoid::detail::export_SphericalWallLJForce(m);
    }
