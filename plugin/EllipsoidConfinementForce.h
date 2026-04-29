// EllipsoidConfinementForce.h
//
// Native HOOMD force replacing the Python NuclearFields Custom force.
// Same physics, runs in C++ on CPU; the GPU subclass (in
// EllipsoidConfinementForceGPU.{h,cu}) runs on the device.
//
// Two contributions, both gated by the dimensionless quadric
//
//      q = ((x - cx)/ax)^2 + ((y - cy)/ay)^2 + ((z - cz)/az)^2
//
// 1. Nucleolar anchor (active when q > 1, applied to nucleolar_typeids):
//        U = 0.5 * nucleolar_k * (q - 1)^2     ->  force points inward.
//
// 2. Nucleolus exclusion (active when q < 1, applied to exclusion_typeids):
//        U = 0.5 * exclusion_k * (1 - q)^2     ->  force points outward.

#ifndef ELLIPSOID_CONFINEMENT_FORCE_H_
#define ELLIPSOID_CONFINEMENT_FORCE_H_

#include <hoomd/ForceCompute.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <vector>

namespace hoomd_ellipsoid
    {

class EllipsoidConfinementForce : public hoomd::ForceCompute
    {
    public:
    EllipsoidConfinementForce(std::shared_ptr<hoomd::SystemDefinition> sysdef,
                              std::array<hoomd::Scalar, 3> center,
                              std::array<hoomd::Scalar, 3> axes,
                              hoomd::Scalar nucleolar_k,
                              std::vector<unsigned int> nucleolar_typeids,
                              hoomd::Scalar exclusion_k,
                              std::vector<unsigned int> exclusion_typeids);

    virtual ~EllipsoidConfinementForce() { }

    protected:
    hoomd::Scalar3 m_center;     //!< ellipsoid center
    hoomd::Scalar3 m_inv_axes;   //!< 1 / axes (component-wise)
    hoomd::Scalar m_nucleolar_k; //!< anchor stiffness
    hoomd::Scalar m_exclusion_k; //!< exclusion stiffness

    //!< Per-typeid bool mask: m_is_nucleolar[t] == 1 iff t is anchored.
    std::vector<unsigned int> m_is_nucleolar;
    //!< Per-typeid bool mask: m_is_exclusion[t] == 1 iff t is excluded.
    std::vector<unsigned int> m_is_exclusion;

    //!< Compute forces on the host. The GPU subclass overrides this.
    virtual void computeForces(uint64_t timestep);
    };

namespace detail
    {
void export_EllipsoidConfinementForce(pybind11::module& m);
    } // namespace detail

    } // namespace hoomd_ellipsoid

#endif // ELLIPSOID_CONFINEMENT_FORCE_H_
