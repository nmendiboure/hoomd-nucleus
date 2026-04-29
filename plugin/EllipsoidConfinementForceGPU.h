// EllipsoidConfinementForceGPU.h
//
// GPU subclass: same physics, computed in a CUDA/HIP kernel. Built only
// when HOOMD itself was compiled with GPU support (ENABLE_HIP defined).

#ifndef ELLIPSOID_CONFINEMENT_FORCE_GPU_H_
#define ELLIPSOID_CONFINEMENT_FORCE_GPU_H_

#ifdef ENABLE_HIP

#include "EllipsoidConfinementForce.h"
#include <hoomd/GPUArray.h>

namespace hoomd_ellipsoid
    {

class EllipsoidConfinementForceGPU : public EllipsoidConfinementForce
    {
    public:
    EllipsoidConfinementForceGPU(std::shared_ptr<hoomd::SystemDefinition> sysdef,
                                 std::array<hoomd::Scalar, 3> center,
                                 std::array<hoomd::Scalar, 3> axes,
                                 hoomd::Scalar nucleolar_k,
                                 std::vector<unsigned int> nucleolar_typeids,
                                 hoomd::Scalar exclusion_k,
                                 std::vector<unsigned int> exclusion_typeids);

    protected:
    //!< Compute forces on the device.
    virtual void computeForces(uint64_t timestep);

    //!< Device copies of the type masks (host versions are in the base class).
    hoomd::GPUArray<unsigned int> m_is_nucleolar_gpu;
    hoomd::GPUArray<unsigned int> m_is_exclusion_gpu;
    };

namespace detail
    {
void export_EllipsoidConfinementForceGPU(pybind11::module& m);
    } // namespace detail

    } // namespace hoomd_ellipsoid

#endif // ENABLE_HIP
#endif // ELLIPSOID_CONFINEMENT_FORCE_GPU_H_
