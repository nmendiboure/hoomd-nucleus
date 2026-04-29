// EllipsoidConfinementForce.cc -- CPU implementation.

#include "EllipsoidConfinementForce.h"

#include <stdexcept>

namespace hoomd_ellipsoid
    {

using namespace hoomd;

EllipsoidConfinementForce::EllipsoidConfinementForce(
    std::shared_ptr<SystemDefinition> sysdef,
    std::array<Scalar, 3> center,
    std::array<Scalar, 3> axes,
    Scalar nucleolar_k,
    std::vector<unsigned int> nucleolar_typeids,
    Scalar exclusion_k,
    std::vector<unsigned int> exclusion_typeids)
    : ForceCompute(sysdef),
      m_nucleolar_k(nucleolar_k),
      m_exclusion_k(exclusion_k)
    {
    if (axes[0] <= 0 || axes[1] <= 0 || axes[2] <= 0)
        throw std::runtime_error("EllipsoidConfinementForce: axes must be > 0");
    if (m_nucleolar_k < 0)
        throw std::runtime_error("EllipsoidConfinementForce: nucleolar_k must be >= 0");
    if (m_exclusion_k < 0)
        throw std::runtime_error("EllipsoidConfinementForce: exclusion_k must be >= 0");

    m_center = make_scalar3(center[0], center[1], center[2]);
    m_inv_axes = make_scalar3(Scalar(1) / axes[0], Scalar(1) / axes[1], Scalar(1) / axes[2]);

    // Build per-typeid bool masks. Sized to N_types in the system.
    const unsigned int n_types = m_pdata->getNTypes();
    m_is_nucleolar.assign(n_types, 0u);
    m_is_exclusion.assign(n_types, 0u);
    for (unsigned int t : nucleolar_typeids)
        if (t < n_types)
            m_is_nucleolar[t] = 1u;
    for (unsigned int t : exclusion_typeids)
        if (t < n_types)
            m_is_exclusion[t] = 1u;
    }

void EllipsoidConfinementForce::computeForces(uint64_t timestep)
    {
    ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(),
                               access_location::host,
                               access_mode::read);
    ArrayHandle<Scalar4> h_force(m_force,
                                 access_location::host,
                                 access_mode::overwrite);

    const unsigned int N = m_pdata->getN();
    const Scalar k_anc = m_nucleolar_k;
    const Scalar k_exc = m_exclusion_k;
    const Scalar3 c = m_center;
    const Scalar3 inv_a = m_inv_axes;

    for (unsigned int i = 0; i < N; ++i)
        {
        // Default: zero force, zero per-particle PE (stored in .w).
        h_force.data[i] = make_scalar4(0, 0, 0, 0);

        // Particle type id is stored encoded in the .w slot of the position.
        const unsigned int t = __scalar_as_int(h_pos.data[i].w);
        const bool is_anc = (m_is_nucleolar[t] != 0u);
        const bool is_exc = (m_is_exclusion[t] != 0u);
        if (!is_anc && !is_exc)
            continue;

        // d = (p - c) / axes  (component-wise);  q = |d|^2
        const Scalar dx = (h_pos.data[i].x - c.x) * inv_a.x;
        const Scalar dy = (h_pos.data[i].y - c.y) * inv_a.y;
        const Scalar dz = (h_pos.data[i].z - c.z) * inv_a.z;
        const Scalar q = dx * dx + dy * dy + dz * dz;

        // Force = amp * grad q,  with grad q = 2 * d * inv_a (component-wise).
        Scalar amp = 0;
        Scalar U = 0;
        if (is_anc && q > Scalar(1) && k_anc > 0)
            {
            const Scalar excess = q - Scalar(1);
            amp = -k_anc * excess;
            U = Scalar(0.5) * k_anc * excess * excess;
            }
        else if (is_exc && q < Scalar(1) && k_exc > 0)
            {
            const Scalar penetration = Scalar(1) - q;
            amp = k_exc * penetration;
            U = Scalar(0.5) * k_exc * penetration * penetration;
            }
        if (amp == 0)
            continue;

        const Scalar fx = amp * Scalar(2) * dx * inv_a.x;
        const Scalar fy = amp * Scalar(2) * dy * inv_a.y;
        const Scalar fz = amp * Scalar(2) * dz * inv_a.z;
        h_force.data[i] = make_scalar4(fx, fy, fz, U);
        }
    }

namespace detail
    {
void export_EllipsoidConfinementForce(pybind11::module& m)
    {
    pybind11::class_<EllipsoidConfinementForce,
                     ForceCompute,
                     std::shared_ptr<EllipsoidConfinementForce>>(m, "EllipsoidConfinementForce")
        .def(pybind11::init<std::shared_ptr<SystemDefinition>,
                            std::array<Scalar, 3>,
                            std::array<Scalar, 3>,
                            Scalar,
                            std::vector<unsigned int>,
                            Scalar,
                            std::vector<unsigned int>>());
    }
    } // namespace detail

    } // namespace hoomd_ellipsoid
