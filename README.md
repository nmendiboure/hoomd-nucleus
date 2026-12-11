# hoomd-nucleus

Simulates the chromosomes of a budding yeast nucleus in 3D (G2/M), then
computes the Hi-C map you would get from it, ready to compare with a real one.

Each simulated nucleus is called a *replicate*. A Hi-C map is the average of
many replicates.

## 1. Install

You need Linux and [Miniforge](https://conda-forge.org/download/) (conda).
On Windows, work inside [WSL](https://learn.microsoft.com/windows/wsl/install).
It should also work on a Mac, but this has not been tested.

```bash
git clone https://github.com/nmendiboure/hoomd-nucleus.git
cd hoomd-nucleus
conda env create -f environment.yml
conda activate hoomd-nucleus-env
pip install -e .
./plugin/build.sh
```

This takes about 5 minutes. The last line must end with `Plugin OK.`

Each time you open a new terminal, start with:

```bash
conda activate hoomd-nucleus-env
```

## 2. Check that it works

```bash
nucleus run -i configs/config_test.yaml
```

This simulates 4 small nuclei, in about 3 minutes. It must end with a line
`[hic] done`. The results are in `data/<number>/`: the program prints that
number when it starts.

## 3. Run a simulation

The settings files are in `configs/`:

| File               | 1 bead = | Use it for                           |
|--------------------|----------|--------------------------------------|
| `config_test.yaml` | 5 kb     | checking the installation            |
| `config_10kb.yaml` | 10 kb    | fast, coarse map                     |
| `config_5kb.yaml`  | 5 kb     | fast map                             |
| `config_2kb.yaml`  | 2 kb     | **reference map, with cohesin loops** |
| `config_1kb.yaml`, `config_4kb.yaml` | 1 kb, 4 kb | other resolutions  |

To run several nuclei at the same time:

```bash
mpiexec -n 8 nucleus run -i configs/config_2kb.yaml
```

`-n 8` uses 8 cores and simulates 7 nuclei at a time (one core hands out the
work). Do not ask for more than the number of cores of your computer.

With `config_2kb.yaml`, one nucleus takes about 40 minutes, and the file asks
for 55 of them: lower `production_replicates` for a first try.

If you stop a run, launch the same command again: finished nuclei are kept.

## 4. Look at the results

In `data/<number>/`:

| File                      | Content                                     |
|---------------------------|---------------------------------------------|
| `hic/map_*_balanced.*`    | the Hi-C map, at each resolution            |
| `hic/map_*_oe.*`          | observed / expected                         |
| `hic/ps_*.*`              | P(s): contacts against genomic distance     |
| `hic/contacts.mcool`      | the map as data (cooler, HiGlass...)        |
| `trajectory_*.gsd`        | the 3D movies, one per nucleus              |
| `config.yaml`             | a copy of the settings used                 |

Draw an image of a nucleus:

```bash
nucleus render -i data/<number>/trajectory_000.gsd -o nucleus.png
```

To explore it in 3D, open the `.gsd` file in [OVITO](https://www.ovito.org/).

## 5. Compare with an experiment

```bash
nucleus compare \
    -s data/<number>/hic/contacts.mcool \
    -e experiment.mcool \
    -r 10000 \
    -o comparison
```

This writes `comparison.png` and `comparison.pdf`: both maps, their ratio, and
both P(s) curves. It also prints the correlations.

- `-r` is the resolution in bp. Both files must contain it.
- The experimental map must be balanced, and aligned on the S288c genome.

## 6. Change the settings

Copy a config file, edit the copy, and run it:

```bash
cp configs/config_2kb.yaml configs/my_test.yaml
```

Every change to the model gets its own `data/<number>/`, so you never overwrite
an older simulation. The settings you are most likely to change:

| Setting                  | Meaning                                              |
|--------------------------|------------------------------------------------------|
| `production_replicates`  | number of nuclei: more = cleaner map                 |
| `n_run_steps`            | length of each simulation                            |
| `nucleus_radius_um`      | nucleus radius, in µm                                |
| `nucleus_phi`            | chromatin density: higher = more crowded             |
| `k_angle`                | chromatin stiffness: higher = stiffer                |
| `k_cen_spb`, `r0_cen_spb`| how tightly, and how far, centromeres hold to the SPB |
| `telomere_pair_epsilon`  | attraction between telomeres, `0` = none             |
| `loops_enable`           | cohesin loops, only at 4 kb per bead or finer        |
| `loops_mean_spacing_kb`  | distance between loops                               |
| `loops_size_mean_kb`     | loop size                                            |
| `nucleolar_copies_count` | free rDNA beads in the nucleolus: `auto`, or `0` for none |
| `nucleolus_exclusion_k`  | how hard the nucleolus repels the other chromosomes, `0` = not at all |
| `hic_contact_radius`     | distance under which two beads are in contact        |

To keep the nucleolus as a plain repulsive volume, without rDNA beads (faster),
use `nucleolar_copies_count: 0` and `nucleolus_exclusion_k: 150`.

Settings that start with `hic_` only affect the map. After changing them in
`data/<number>/config.yaml`, recompute it without simulating again:

```bash
nucleus hic -i data/<number>
```

All the settings are explained in [docs/model.md](docs/model.md).

## 7. Change the resolution

Lengths in the config files are counted in beads: 1 σ is the diameter of one
bead. When a bead holds more DNA it gets bigger, so the same distance in nm is
worth fewer σ.

**Convert to real units**

| Quantity           | Formula                                    | 2 kb     | 5 kb     |
|--------------------|--------------------------------------------|----------|----------|
| Number of beads N  | about 12 080 / (kb per bead)               | 6 045    | 2 423    |
| **Bead size σ**    | 2 × radius × (`nucleus_phi` / N)^(1/3)     | 38 nm    | 53 nm    |
| Compaction         | bp per bead / σ                            | 52 bp/nm | 95 bp/nm |
| Distance           | value × σ                                  | 1 σ = 38 nm | 1 σ = 53 nm |
| Persistence length | about `k_angle` × σ                        | 71 nm    | 69 nm    |
| Energy             | 1 ε = 1 kT                                 | same     | same     |
| Duration of a step | grows as σ⁴ (estimate)                     | ~0.5 ms  | ~2 ms    |

The program rounds the nucleus radius down to a whole number of σ. It prints
the resulting σ at startup, on the line `[build  ] geometry`.

**What to change**

| Setting              | Formula                      | 2 kb   | 5 kb    |
|----------------------|------------------------------|--------|---------|
| `bin_size`           |                              | 2000   | 5000    |
| `k_angle`            | 69 nm / σ                    | 1.84   | 1.31    |
| `r0_cen_spb`         | 400 nm / σ                   | 10.7   | 7.6     |
| `rabl_cen_shell`     | `r0_cen_spb` + 2             | 12.7   | 9.6     |
| `hic_contact_radius` | 60 nm / σ, never below 1.15  | 1.6    | 1.15    |
| `hic_gaussian_sigma` | 30 nm / σ                    | 0.8    | 0.6     |
| `hic_rebin`          | multiples of `bin_size`      |        |         |
| `loops_enable`       | `true` up to 4 kb            | `true` | `false` |

Leave the rest alone: springs, Lennard-Jones forces and the nucleolus already
scale with the bead, and loops are in kb. Only `telomere_pair_epsilon` has to
be set by hand.

- Two resolutions never give exactly the same result. At equal density, the
  compaction changes: at 5 kb, chromosomes spread an estimated 25 % less than at 2 kb.
- Only `config_2kb.yaml` and `config_5kb.yaml` follow these formulas. The 1, 4
  and 10 kb files use older settings: do not compare them with those two.

## 8. If something goes wrong

| Message                                     | What to do                           |
|---------------------------------------------|--------------------------------------|
| `nucleus: command not found`                | `conda activate hoomd-nucleus-env`   |
| `No module named 'hoomd_ellipsoid'`         | `./plugin/build.sh`                  |
| `Config file not found`                     | run the command from the `hoomd-nucleus` folder |
| `Particle ... no longer in the simulation box` | nothing: this nucleus is restarted automatically |
| `rep ... CRASHED` several times             | read `data/<number>/error_log.txt`   |
