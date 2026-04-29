// EllipsoidConfinementForceGPU.cu
//
// CUDA/HIP kernel + GPU subclass implementation. Compiled only when
// ENABLE_HIP is defined by HOOMD. The arithmetic is line-for-line the
// same as the CPU version; the only difference is that one thread runs
// per particle.

#ifdef ENABLE_HIP

#include "EllipsoidConfinementForceGPU.h"

#include <hoomd/HOOMDMath.h>

namespace hoomd_ellipsoid
    {

namespace kernel
    {

__global__ void
ellipsoid_confinement_kernel(hoomd::Scalar4* d_force,
                             const hoomd::Scalar4* d_pos,
                             const unsigned int* d_is_nucleolar,
                             const unsigned int* d_is_exclusion,
                             hoomd::Scalar3 center,
                             hoomd::Scalar3 inv_axes,
                             hoomd::Scalar k_anc,
                             hoomd::Scalar k_exc,
                             unsigned int N)
    {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;

    // Default: zero force, zero PE.
    d_force[i] = make_scalar4(0, 0, 0, 0);

    const hoomd::Scalar4 pos_i = d_pos[i];
    const unsigned int t = __scalar_as_int(pos_i.w);
    const bool is_anc = (d_is_nucleolar[t] != 0u);
    const bool is_exc = (d_is_exclusion[t] != 0u);
    if (!is_anc && !is_exc)
        return;

    const hoomd::Scalar dx = (pos_i.x - center.x) * inv_axes.x;
    const hoomd::Scalar dy = (pos_i.y - center.y) * inv_axes.y;
    const hoomd::Scalar dz = (pos_i.z - center.z) * inv_axes.z;
    const hoomd::Scalar q = dx * dx + dy * dy + dz * dz;

    hoomd::Scalar amp = 0;
    hoomd::Scalar U = 0;
    if (is_anc && q > hoomd::Scalar(1) && k_anc > 0)
        {
        const hoomd::Scalar excess = q - hoomd::Scalar(1);
        amp = -k_anc * excess;
        U = hoomd::Scalar(0.5) * k_anc * excess * excess;
        }
    else if (is_exc && q < hoomd::Scalar(1) && k_exc > 0)
        {
        const hoomd::Scalar penetration = hoomd::Scalar(1) - q;
        amp = k_exc * penetration;
        U = hoomd::Scalar(0.5) * k_exc * penetration * penetration;
        }
    if (amp == 0)
        return;

    const hoomd::Scalar fx = amp * hoomd::Scalar(2) * dx * inv_axes.x;
    const hoomd::Scalar fy = amp * hoomd::Scalar(2) * dy * inv_axes.y;
    const hoomd::Scalar fz = amp * hoomd::Scalar(2) * dz * inv_axes.z;
    d_force[i] = make_scalar4(fx, fy, fz, U);
    }

    } // namespace kernel

EllipsoidConfinementForceGPU::EllipsoidConfinementForceGPU(
    std::shared_ptr<hoomd::SystemDefinition> sysdef,
    std::array<hoomd::Scalar, 3> center,
    std::array<hoomd::Scalar, 3> axes,
    hoomd::Scalar nucleolar_k,
    std::vector<unsigned int> nucleolar_typeids,
    hoomd::Scalar exclusion_k,
    std::vector<unsigned int> exclusion_typeids)
    : EllipsoidConfinementForce(sysdef,
                                center,
                                axes,
                                nucleolar_k,
                                nucleolar_typeids,
                                exclusion_k,
                                exclusion_typeids),
      m_is_nucleolar_gpu(m_is_nucleolar.size(), m_exec_conf),
      m_is_exclusion_gpu(m_is_exclusion.size(), m_exec_conf)
    {
    // Copy host-side masks once (they never change after construction).
        {
        hoomd::ArrayHandle<unsigned int> h(m_is_nucleolar_gpu,
                                           hoomd::access_location::host,
                                           hoomd::access_mode::overwrite);
        for (size_t i = 0; i < m_is_nucleolar.size(); ++i)
            h.data[i] = m_is_nucleolar[i];
        }
        {
        hoomd::ArrayHandle<unsigned int> h(m_is_exclusion_gpu,
                                           hoomd::access_location::host,
                                           hoomd::access_mode::overwrite);
        for (size_t i = 0; i < m_is_exclusion.size(); ++i)
            h.data[i] = m_is_exclusion[i];
        }
    }

void EllipsoidConfinementForceGPU::computeForces(uint64_t timestep)
    {
    hoomd::ArrayHandle<hoomd::Scalar4> d_pos(m_pdata->getPositions(),
                                             hoomd::access_location::device,
                                             hoomd::access_mode::read);
    hoomd::ArrayHandle<hoomd::Scalar4> d_force(m_force,
                                               hoomd::access_location::device,
                                               hoomd::access_mode::overwrite);
    hoomd::ArrayHandle<unsigned int> d_is_anc(m_is_nucleolar_gpu,
                                              hoomd::access_location::device,
                                              hoomd::access_mode::read);
    hoomd::ArrayHandle<unsigned int> d_is_exc(m_is_exclusion_gpu,
                                              hoomd::access_location::device,
                                              hoomd::access_mode::read);

    const unsigned int N = m_pdata->getN();
    if (N == 0)
        return;

    constexpr unsigned int block_size = 256;
    const unsigned int grid_size = (N + block_size - 1) / block_size;

    // hipLaunchKernelGGL is the portable launch macro (works for both
    // CUDA and HIP backends through HOOMD's HIP wrapping).
    hipLaunchKernelGGL((kernel::ellipsoid_confinement_kernel),
                       dim3(grid_size),
                       dim3(block_size),
                       0,
                       0,
                       d_force.data,
                       d_pos.data,
                       d_is_anc.data,
                       d_is_exc.data,
                       m_center,
                       m_inv_axes,
                       m_nucleolar_k,
                       m_exclusion_k,
                       N);
    }

namespace detail
    {
void export_EllipsoidConfinementForceGPU(pybind11::module& m)
    {
    pybind11::class_<EllipsoidConfinementForceGPU,
                     EllipsoidConfinementForce,
                     std::shared_ptr<EllipsoidConfinementForceGPU>>(m, "EllipsoidConfinementForceGPU")
        .def(pybind11::init<std::shared_ptr<hoomd::SystemDefinition>,
                            std::array<hoomd::Scalar, 3>,
                            std::array<hoomd::Scalar, 3>,
                            hoomd::Scalar,
                            std::vector<unsigned int>,
                            hoomd::Scalar,
                            std::vector<unsigned int>>());
    }
    } // namespace detail

    } // namespace hoomd_ellipsoid

#endif // ENABLE_HIP
