// module.cc -- pybind11 entry point exposing the C++ classes to Python.

#include "EllipsoidConfinementForce.h"
#ifdef ENABLE_HIP
#include "EllipsoidConfinementForceGPU.h"
#endif

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_ellipsoid, m)
    {
    hoomd_ellipsoid::detail::export_EllipsoidConfinementForce(m);
#ifdef ENABLE_HIP
    hoomd_ellipsoid::detail::export_EllipsoidConfinementForceGPU(m);
#endif
    }
