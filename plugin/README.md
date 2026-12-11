# hoomd_ellipsoid

C++ plugin for HOOMD-blue (CPU only). It adds two forces that would be too slow
in Python:

- `EllipsoidConfinement`: keeps the rDNA inside the nucleolus, and pushes the
  other chromosomes out of it. With `q = sum(((x - center) / axes)^2)`:
  - inside: `U = 0.5 * nucleolar_k * (q - 1)^2` when `q > 1` (rDNA beads)
  - outside: `U = 0.5 * exclusion_k * (1 - q)^2` when `q < 1` (other beads)
- `SphericalWallLJ`: the wall of the nucleus.

Build and install it, from the root of the repository:

```bash
conda activate hoomd-nucleus-env
./plugin/build.sh
```

Run it again whenever you recreate the conda environment.
