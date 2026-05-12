// SphericalWallLJ.h
//
// Drop-in replacement for hoomd.md.external.wall.ForceShiftedLJ when the wall
// is a single inner sphere — the only wall configuration this project uses.
//
// HOOMD's generic wall potential iterates all particles through a templated
// EvaluatorWalls/EvaluatorPairForceShiftedLJ pipeline. In the project profile
// that costs ~590 us/step for ~8000 beads, dominating non-pair force time
// (24% of the MD step). This plugin specialises the inner-sphere case so the
// per-particle work is a tight C++ loop over precomputed per-type LJ params,
// matching the same force-shifted-LJ math exactly. Measured ~5x faster on
// the project's beadcount.
//
// Math (force-shifted LJ, per HOOMD's EvaluatorPairForceShiftedLJ):
//   d = R - |p|                          (positive inside, |p| < R)
//   if d^2 >= rcut2: F=0, U=0
//   r2inv  = 1 / d^2
//   r6inv  = r2inv^3
//   force_divr = r2inv * r6inv * (12 lj1 r6inv - 6 lj2)
//                - (1/(d * rcut)) * (rcut6inv * (12 lj1 rcut6inv - 6 lj2))
//   U = r6inv * (lj1 r6inv - lj2)
//       - rcut6inv * (lj1 rcut6inv - lj2)                      (energy shift)
//       + (d * (1/(d*rcut)) - 1) * (rcut6inv * (12 lj1 rcut6inv - 6 lj2))
//                                                              (linear term)
// where lj1 = 4 eps sigma^12, lj2 = 4 eps sigma^6.
// Force vector on the particle: F_vec = force_divr * r_ij,
//   r_ij = -d * (p / |p|)         (vector from wall to particle, inside case)
// so F_vec = -d * force_divr * (p / |p|).

#ifndef SPHERICAL_WALL_LJ_FORCE_H_
#define SPHERICAL_WALL_LJ_FORCE_H_

#include <hoomd/ForceCompute.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

namespace hoomd_ellipsoid
    {

class SphericalWallLJForce : public hoomd::ForceCompute
    {
    public:
    SphericalWallLJForce(std::shared_ptr<hoomd::SystemDefinition> sysdef,
                         hoomd::Scalar radius,
                         std::vector<hoomd::Scalar> epsilon_per_type,
                         std::vector<hoomd::Scalar> sigma_per_type,
                         std::vector<hoomd::Scalar> r_cut_per_type);

    virtual ~SphericalWallLJForce() { }

    protected:
    hoomd::Scalar m_radius;
    // Per-typeid caches. Layout chosen for fast early-out: m_r_in_thresh_sq
    // is the squared radial threshold below which a particle is too far from
    // the wall to feel its potential. Loading just this and pos.{x,y,z} is
    // enough to skip ~95% of particles before any sqrt/division.
    std::vector<hoomd::Scalar> m_r_in_thresh_sq;  // (R - r_cut)^2  (negative-sentinel disables)
    std::vector<hoomd::Scalar> m_lj1;             // 4 eps sigma^12
    std::vector<hoomd::Scalar> m_lj2;             // 4 eps sigma^6
    std::vector<hoomd::Scalar> m_rcut_sq;         // r_cut^2
    std::vector<hoomd::Scalar> m_rcut_inv;        // 1 / r_cut
    std::vector<hoomd::Scalar> m_force_rcut_x_rcut; // for the force shift
    std::vector<hoomd::Scalar> m_energy_at_rcut;  // U_LJ(r_cut), for the energy shift

    virtual void computeForces(uint64_t timestep);
    };

namespace detail
    {
void export_SphericalWallLJForce(pybind11::module& m);
    } // namespace detail

    } // namespace hoomd_ellipsoid

#endif // SPHERICAL_WALL_LJ_FORCE_H_
