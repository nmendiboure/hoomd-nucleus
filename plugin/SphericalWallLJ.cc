// SphericalWallLJ.cc -- CPU implementation. See SphericalWallLJ.h for math.

#include "SphericalWallLJ.h"

#include <cmath>
#include <stdexcept>

namespace hoomd_ellipsoid
    {

using namespace hoomd;

SphericalWallLJForce::SphericalWallLJForce(
    std::shared_ptr<SystemDefinition> sysdef,
    Scalar radius,
    std::vector<Scalar> epsilon_per_type,
    std::vector<Scalar> sigma_per_type,
    std::vector<Scalar> r_cut_per_type)
    : ForceCompute(sysdef), m_radius(radius)
    {
    if (radius <= 0)
        throw std::runtime_error("SphericalWallLJForce: radius must be > 0");

    const unsigned int n_types = m_pdata->getNTypes();
    if (epsilon_per_type.size() != n_types || sigma_per_type.size() != n_types
        || r_cut_per_type.size() != n_types)
        {
        throw std::runtime_error("SphericalWallLJForce: per-type arrays must have N_types entries");
        }

    m_r_in_thresh_sq.assign(n_types, Scalar(-1));
    m_lj1.assign(n_types, Scalar(0));
    m_lj2.assign(n_types, Scalar(0));
    m_rcut_sq.assign(n_types, Scalar(0));
    m_rcut_inv.assign(n_types, Scalar(0));
    m_force_rcut_x_rcut.assign(n_types, Scalar(0));
    m_energy_at_rcut.assign(n_types, Scalar(0));

    for (unsigned int t = 0; t < n_types; ++t)
        {
        const Scalar eps = epsilon_per_type[t];
        const Scalar sig = sigma_per_type[t];
        const Scalar rcut = r_cut_per_type[t];
        if (eps < 0 || sig <= 0 || rcut < 0)
            {
            throw std::runtime_error(
                "SphericalWallLJForce: epsilon >= 0, sigma > 0, r_cut >= 0 required");
            }
        const Scalar sig2 = sig * sig;
        const Scalar sig6 = sig2 * sig2 * sig2;
        const Scalar sig12 = sig6 * sig6;
        m_lj1[t] = Scalar(4) * eps * sig12;
        m_lj2[t] = Scalar(4) * eps * sig6;
        if (rcut > Scalar(0) && eps > Scalar(0))
            {
            const Scalar rcut2 = rcut * rcut;
            const Scalar rcut2inv = Scalar(1) / rcut2;
            const Scalar rcut6inv = rcut2inv * rcut2inv * rcut2inv;
            m_rcut_sq[t] = rcut2;
            m_rcut_inv[t] = Scalar(1) / rcut;
            m_force_rcut_x_rcut[t]
                = rcut6inv * (Scalar(12) * m_lj1[t] * rcut6inv - Scalar(6) * m_lj2[t]);
            m_energy_at_rcut[t] = rcut6inv * (m_lj1[t] * rcut6inv - m_lj2[t]);
            // Early-out threshold: particle with |p|^2 <= (R - r_cut)^2 is
            // farther from the wall than r_cut and feels zero force. Clamp
            // to 0 when r_cut >= R (the threshold would be negative).
            const Scalar gap = (radius > rcut) ? (radius - rcut) : Scalar(0);
            m_r_in_thresh_sq[t] = gap * gap;
            }
        // else: m_r_in_thresh_sq[t] stays -1, used as the disable sentinel.
        }
    }

void SphericalWallLJForce::computeForces(uint64_t timestep)
    {
    ArrayHandle<Scalar4> h_pos(m_pdata->getPositions(), access_location::host, access_mode::read);
    ArrayHandle<Scalar4> h_force(m_force, access_location::host, access_mode::overwrite);

    const unsigned int N = m_pdata->getN();
    const Scalar R = m_radius;
    const Scalar* __restrict r_in_thresh_sq = m_r_in_thresh_sq.data();
    const Scalar* __restrict lj1 = m_lj1.data();
    const Scalar* __restrict lj2 = m_lj2.data();
    const Scalar* __restrict rcut_inv = m_rcut_inv.data();
    const Scalar* __restrict force_rcut_x_rcut = m_force_rcut_x_rcut.data();
    const Scalar* __restrict energy_at_rcut = m_energy_at_rcut.data();

    for (unsigned int i = 0; i < N; ++i)
        {
        h_force.data[i] = make_scalar4(0, 0, 0, 0);

        const Scalar4 pi = h_pos.data[i];
        const unsigned int t = __scalar_as_int(pi.w);
        const Scalar thresh_sq = r_in_thresh_sq[t];
        if (thresh_sq < Scalar(0))
            continue;                       // type disabled (eps=0 or r_cut=0)

        const Scalar px = pi.x, py = pi.y, pz = pi.z;
        const Scalar r_sq = px * px + py * py + pz * pz;
        // Cheap early-out: |p|^2 <= (R - r_cut)^2  =>  particle farther from
        // the wall than r_cut, no force. Skips ~95% of beads at WCA r_cut.
        if (r_sq <= thresh_sq)
            continue;

        if (r_sq == Scalar(0))
            continue;                       // numerically impossible to define "outward"
        const Scalar r = std::sqrt(r_sq);
        const Scalar d = R - r;             // signed distance to the wall (inside: > 0)
        if (d <= Scalar(0))
            continue;                       // outside the wall — defensive
        const Scalar d_sq = d * d;

        // Force-shifted LJ. Variable names match EvaluatorPairForceShiftedLJ.h.
        const Scalar rsq = d_sq;                  // = d^2 (HOOMD's "rsq")
        const Scalar r2inv = Scalar(1) / rsq;
        const Scalar r6inv = r2inv * r2inv * r2inv;
        Scalar force_divr
            = r2inv * r6inv * (Scalar(12) * lj1[t] * r6inv - Scalar(6) * lj2[t]);
        // Shift the force smoothly to zero at r_cut.
        //   rcut_r_inv = 1 / (d * r_cut)
        //   force_rcut_x_rcut = rcut6inv * (12 lj1 rcut6inv - 6 lj2)
        const Scalar rcut_r_inv = rcut_inv[t] / d;
        force_divr -= rcut_r_inv * force_rcut_x_rcut[t];

        // Defensive: HOOMD does the same NaN/Inf check on force_divr.
        if (!std::isfinite(force_divr))
            {
            h_force.data[i] = make_scalar4(0, 0, 0, 0);
            continue;
            }

        // Energy shift: U(r) - U(r_cut) + (r/r_cut - 1) * r_cut * F_LJ(r_cut).
        // The third term matches HOOMD's `(rsq * rcut_r_inv - 1) * force_rcut_at_rcut`,
        // since rsq * rcut_r_inv = d^2 / (d * r_cut) = d / r_cut.
        const Scalar U = r6inv * (lj1[t] * r6inv - lj2[t]) - energy_at_rcut[t]
                         + (rsq * rcut_r_inv - Scalar(1)) * force_rcut_x_rcut[t];

        // F_vec = drv * force_divr, with drv = (1 - R/r) * p = -(d/r) * p, so
        // multiplier on p is -(d/r) * force_divr.
        const Scalar mult = -(d / r) * force_divr;
        const Scalar fx = mult * px;
        const Scalar fy = mult * py;
        const Scalar fz = mult * pz;
        h_force.data[i] = make_scalar4(fx, fy, fz, U);
        }
    }

namespace detail
    {
void export_SphericalWallLJForce(pybind11::module& m)
    {
    pybind11::class_<SphericalWallLJForce,
                     ForceCompute,
                     std::shared_ptr<SphericalWallLJForce>>(m, "SphericalWallLJForce")
        .def(pybind11::init<std::shared_ptr<SystemDefinition>,
                            Scalar,
                            std::vector<Scalar>,
                            std::vector<Scalar>,
                            std::vector<Scalar>>());
    }
    } // namespace detail

    } // namespace hoomd_ellipsoid
