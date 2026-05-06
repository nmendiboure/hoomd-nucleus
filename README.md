# hoomd-nucleus

Coarse-grained molecular dynamics model of the *Saccharomyces cerevisiae*
nucleus during G2/M, run on top of [HOOMD-blue](https://glotzerlab.engin.umich.edu/hoomd-blue/).
The model targets first-order Hi-C structure (Rabl configuration, nucleolar
isolation of chromosome XII, telomere periphery, optional static smc loops)
without overfitting.

## Contents

1. [Scope and modelling philosophy](#1-scope-and-modelling-philosophy)
2. [Coarse-graining and unit system](#2-coarse-graining-and-unit-system)
3. [Geometry](#3-geometry)
4. [Genome representation](#4-genome-representation)
5. [Force field](#5-force-field)
6. [Static smc loops](#6-static-smc-loops)
7. [Pipeline](#7-pipeline)
8. [Reproducibility](#8-reproducibility)
9. [Console output](#9-console-output)
10. [Quick start](#10-quick-start)
11. [Key parameter reference](#11-key-parameter-reference)
12. [References](#12-references)

---

## 1. Scope and modelling philosophy

| What the model captures | What it deliberately omits |
|---|---|
| One effective haploid genome at homogeneous resolution | Sister chromatids (G2/M cohesion is implicit) |
| Rabl configuration: 16 centromeres tethered to a single SPB | Bipolar mitotic spindle pulling forces |
| Nucleolar isolation of chr XII rDNA inside a clipped ellipsoid | Active processes (transcription, replication forks) |
| Telomere peripheral tendency (soft, not pinned) | Nuclear envelope deformation |
| Optional static smc loops with strict topological exclusion | Dynamic loop extrusion, condensin |
| Hi-C as a population average over independent replicates | Single-cell observables beyond coarse statistics |

The system is designed so that every interaction has a clear biophysical
justification and every knob in the YAML config has a documented effect.
"Hidden defaults" that change the physics are avoided.

---

## 2. Coarse-graining and unit system

### 2.1 Resolution

One bead represents `bin_size` base pairs of chromatin. The default of
**5000 bp/bead** matches typical yeast Hi-C resolutions (Lazar-Stefanita 2017,
Schalbetter 2017). For each chromosome, the number of beads is
`⌈chr_length_bp / bin_size⌉`.

### 2.2 Reduced units (Lennard-Jones convention)

All HOOMD calculations are in reduced units with

| Quantity | Reduced value | Symbol |
|---|---|---|
| Length | 1 | $\sigma$ |
| Mass | 1 | $m$ |
| Energy | 1 | $\varepsilon$ |
| Temperature | 1 | $k_B T$ |
| Time | 1 | $\tau = \sigma\sqrt{m/\varepsilon}$ |

These are the `lj_*` entries in the YAML config — **do not change them**
unless you are switching the entire unit convention.

### 2.3 Physical correspondence

The mapping is set by `bead_length` (metres) and `bead_mass` (kg). At
defaults

$$
\sigma = 5\times 10^{-8}~\mathrm{m} = 50~\mathrm{nm},\quad
m = 5\times 10^{-9}~\mathrm{kg}~\text{(arbitrary)}
$$

so a nucleus of `nucleus_radius = 20σ` corresponds to a physical radius of
**1 µm** (consistent with budding-yeast nuclear size).

Time has **no calibrated value by default**. The metadata
`get_tau_inertial(σ, m, T) = σ √(m / k_B T)` is computed only for
reporting. To convert MD ticks to seconds, calibrate against an
experimental locus mean-squared-displacement (MSD) and store the result in
`seconds_per_tau`.

### 2.4 Why these correspondences

- 5 kb of chromatin at typical yeast packing (10-nm fibre) occupies a
  globular blob with apparent diameter close to 50 nm — consistent with
  the bead diameter $\sigma$.
- Confining 12 Mb of yeast chromatin in a $\sigma=50$ nm representation
  yields $\approx 2400$ chromatin beads in a 1 µm sphere, giving a
  volume occupancy $\rho \approx 0.13$, in the well-behaved KG range.

---

## 3. Geometry

### 3.1 Spherical nucleus

Confinement is a hard spherical wall of radius `nucleus_radius` (default
$R = 20\sigma = 1~\mu\mathrm{m}$). The wall force is a force-shifted LJ
acting on every particle except the SPB:

$$
U_\mathrm{wall}(r) = 4\varepsilon \left[ \left(\frac{\sigma}{R-r}\right)^{12} - \left(\frac{\sigma}{R-r}\right)^{6} \right] + U_\text{shift},\quad r \le R
$$

with cut-off at the WCA minimum $r_\mathrm{cut} = 2^{1/6}\sigma$ so the
wall is purely repulsive.

### 3.2 Spindle pole body (SPB)

A single immobile bead, type `spb`, anchored at
$\mathbf{x}_\mathrm{SPB} = (-f_w R, 0, 0)$ where $f_w =
$ `spb_wall_fraction` (default 0.95). Mass $10^{4} m$ to keep it
effectively still under any noise. The SPB is excluded from all
non-bonded forces with chromatin.

### 3.3 Nucleolar compartment

Modelled as a **clipped ellipsoid** anti-SPB (centred at $(+f_c R, 0, 0)$
with $f_c = $ `nucleolus_center_fraction`, default 0.55). Axes
$(a,b,c)$ are auto-calibrated by binary search so the discrete fraction of
lattice sites it contains matches `nucleolus_target_fraction` (default 0.30
of the nucleus). Optional manual axes are accepted via
`nucleolus_auto_axes: false`.

The compartment has two roles:

1. Defines $S_\mathrm{nuc}$ — the lattice region used to pre-place the
   genomic chr XII rDNA chain and the non-genomic scaffold beads.
2. Hosts a soft restoring potential `NucleolarField` (see §5.6) that keeps
   the rDNA + scaffold phase from leaking out of the compartment.

---

## 4. Genome representation

### 4.1 Bead types

Defined in `nucleus/genome.py`:

| Type | Role | In Hi-C? |
|---|---|---|
| `dna` | generic chromatin bead | ✓ |
| `cen` | centromere bead | ✓ |
| `telo` | terminal bead of a chromosome arm | ✓ |
| `rdna` | chr XII bead inside the rDNA window | ✓ |
| `nuc_scaffold` | non-genomic nucleolar filler | ✗ excluded |
| `spb` | spindle pole body | ✗ excluded |

### 4.2 Reference genome (R64-4-1)

Chromosome lengths (bp) and centromere midpoints are hard-coded from SGD.
The rDNA locus on chr XII spans `RDNA_START_BP = 450_000` to the right
telomere; all chr XII beads in that interval are typed `rdna`.

### 4.3 Bead typing rules (priority order)

For each chromosome bead at local index $i$ on chromosome of $n$ beads:

1. If $i = 0$ or $i = n-1$ → `telo`
2. Else if chromosome is XII and the bead spans any rDNA bp → `rdna`
3. Else if the bead spans the centromere midpoint → `cen`
4. Otherwise → `dna`

Telomere wins over rDNA at chromosome ends to avoid the right telomere of
chr XII being typed `rdna`.

---

## 5. Force field

The total potential energy is

$$
U = U_\mathrm{WCA} + U_\mathrm{FENE} + U_\mathrm{harmonic} + U_\mathrm{angle}
  + U_\mathrm{nuc{-}attr} + U_\mathrm{nuc{-}field} + U_\mathrm{telo{-}field}
  + U_\mathrm{wall}
$$

### 5.1 Steric repulsion (WCA, excluded volume)

Default pairwise interaction for every pair of types is the
**Weeks-Chandler-Andersen** potential — a Lennard-Jones cut at its minimum:

$$
U_\mathrm{WCA}(r) = \begin{cases}
4\varepsilon\left[\left(\dfrac{\sigma}{r}\right)^{12} - \left(\dfrac{\sigma}{r}\right)^{6}\right] + \varepsilon, & r \le r_\mathrm{cut}\\
0, & r > r_\mathrm{cut}
\end{cases},\quad r_\mathrm{cut} = 2^{1/6}\sigma \approx 1.1225\sigma
$$

This is the canonical Kremer-Grest excluded-volume term. With WCA + FENE
backbone (§5.2), polymer chains cannot pass through each other.

### 5.2 Backbone bonds (FENE + WCA, Kremer-Grest)

Adjacent chromatin beads on the same chromosome are joined by a
**finite-extensible non-linear elastic** bond combined with the WCA
repulsion above. The bond force is

$$
U_\mathrm{FENE}(r) = -\tfrac{1}{2} k\, r_0^{2} \ln\!\left[1 - (r/r_0)^{2}\right]
$$

with `k_fene = 30.0` $\varepsilon/\sigma^{2}$ and `r0_fene = 1.5` $\sigma$
— the Kremer-Grest reference values. The FENE term diverges at $r=r_0$,
guaranteeing that two backbone bonds cannot cross each other (essential
for entanglement physics).

The mean equilibrium bond length is $\langle r \rangle \approx \sigma$
(WCA pushes outward, FENE pulls inward; they balance at $\sim\sigma$).

### 5.3 Centromere–SPB tether (harmonic)

Each centromere bead is held at distance `r0_cen_spb` from the SPB by a
harmonic spring:

$$
U_\mathrm{cen{-}SPB}(r) = \tfrac{1}{2} k_\mathrm{cen{-}SPB}\,(r - r_0)^{2}
$$

with $k = 40$ and $r_0 = 1.0$ default. **Geometric note**: 16 centromeres
on a sphere of radius $1\sigma$ are at the jamming limit. A more realistic
value is $r_0 \approx 3$–$5\sigma$ to match the in-vivo cluster radius
(Bystricky 2005, Schalbetter 2017, Albert 2013).

### 5.4 Backbone angular stiffness

A harmonic angle potential along consecutive backbone triplets:

$$
U_\mathrm{angle}(\theta) = \tfrac{1}{2} k_\mathrm{angle}\,(\theta - \theta_0)^{2}
$$

with $\theta_0 = 180°$ and $k_\mathrm{angle} = 2.0$ $\varepsilon$/rad².
This sets a finite Kuhn length / persistence length consistent with yeast
chromatin (effective $L_p \sim 1$–$2\,\sigma \approx 50$–$100$ nm).

### 5.5 Nucleolar phase attraction

Inside the nucleolar compartment, soft attractive LJ tails replace the
purely repulsive WCA between selected type pairs:

| Pair | $\varepsilon$ | $r_\mathrm{cut}$ |
|---|---|---|
| `rdna`–`rdna`, `rdna`–`nuc_scaffold`, `nuc_scaffold`–`nuc_scaffold` | $1.0$ | $2.5\sigma$ |
| `dna`–`rdna`, `dna`–`nuc_scaffold`, `cen`–…, `telo`–… | $0.35$ | $1.6\sigma$ |

Strong self-affinity inside the nucleolar phase, weak affinity with bulk
chromatin. This sustains a phase-separated rDNA droplet without
introducing an explicit interface.

### 5.6 Custom external fields

Two soft restoring fields, both with zero force inside their target zone:

**`NucleolarField`** — keeps `rdna` and `nuc_scaffold` particles inside
the clipped ellipsoid:

$$
U(\mathbf{r}) = \tfrac{1}{2} k\,\bigl[\max\bigl(0, q(\mathbf{r}) - 1\bigr)\bigr]^{2},\quad
q(\mathbf{r}) = \sum_{i}\!\left(\frac{r_i - c_i}{a_i}\right)^{2}
$$

`nucleolar_field_k = 20.0` default. Zero inside the ellipsoid
($q < 1$), grows quadratically outside.

**`TelomerePeripheralField`** — soft outward radial pull on telomeres
that drift inward of `telomere_target_radius_fraction · R`:

$$
U(r) = \tfrac{1}{2}\, k\,(r - r_\mathrm{target})^{2}\quad \text{when } r < r_\mathrm{target}
$$

`telomere_peripheral_k = 0.25`, `target_radius_fraction = 0.88`. This
encodes the empirical enrichment of telomeres at the nuclear periphery
without pinning them to fixed sites.

### 5.7 Spherical confinement

Already described in §3.1. A force-shifted LJ wall on the sphere of
radius `nucleus_radius`, repulsive only.

### 5.8 Force coupling table

| Term | Implementation | Activated for |
|---|---|---|
| WCA | `hoomd.md.pair.ForceShiftedLJ` | every pair (default) |
| FENE backbone | `hoomd.md.bond.FENEWCA` | bond type `backbone` |
| CEN–SPB | `hoomd.md.bond.Harmonic` | bond type `cen_spb` |
| Loops | `hoomd.md.bond.Harmonic` | bond type `smc` (production only) |
| Angle | `hoomd.md.angle.Harmonic` | angle type `backbone` |
| Nucleolar attractive LJ | overrides on `ForceShiftedLJ` | nucleolar pairs |
| Nucleolar field | `nucleus.custom.NucleolarField` | `rdna`, `nuc_scaffold` |
| Telomere field | `nucleus.custom.TelomerePeripheralField` | `telo` |
| Wall | `hoomd.md.external.wall.ForceShiftedLJ` | every type except `spb` |

---

## 6. Static smc loops

A static, equilibrium loop ensemble (Naumova 2013, Schalbetter 2017,
Bonev 2017). smc residence times in yeast G2/M (~10–30 min) exceed
the Hi-C observation window, so an averaged ensemble of long-lived
loops captures the dominant signal without modelling extrusion dynamics.

### 6.1 Implementation

One `smc` harmonic bond per loop, anchors on the same chromosome:

$$
U_\mathrm{loop}(r) = \tfrac{1}{2}\, k_\mathrm{loop}\,(r - r_0)^{2}
$$

with `loops_bond_k = 30.0` ($\approx k_\mathrm{FENE}$, near-rigid
topological constraint) and $r_0 = 1.0\,\sigma$ (contact distance).
Effective anchor separation at equilibrium is
$\sim 1.05$–$1.10\,\sigma$ due to WCA competition with $r_0$.

### 6.2 Sampling algorithm

**Per chromosome**, a Poisson target

$$
n_\mathrm{target}^{(c)} \sim \mathrm{Poisson}\!\left(\frac{L^{(c)}_\mathrm{kb}}{\Delta_\mathrm{kb}}\right),\qquad
\Delta_\mathrm{kb} = \texttt{loops\_mean\_spacing\_kb}
$$

For each slot, up to 200 placement attempts:

1. Draw a loop size from a truncated exponential

   $$
   s \sim s_\mathrm{min} + \mathrm{Exp}\!\left(\mu = s_\mathrm{mean} - s_\mathrm{min}\right),\quad
   s \le s_\mathrm{max}
   $$

   and convert to bead length $n_s = \lfloor s\cdot 10^3 / \texttt{bin\_size}\rceil$.

2. Sample anchor $a$ uniformly in $[0, n - n_s)$, set $b = a + n_s$.

3. **Reject** if any of:
   - $a$ or $b$ in an exclusion window (CEN ± `loops_exclude_cen_kb`,
     telo ± `loops_exclude_telo_kb`, any rDNA bead);
   - the loop spans the centromere ($a \le i_\mathrm{CEN} \le b$);
   - $[a-g,\, b+g]$ overlaps an already-placed loop on the same
     chromosome, with $g$ = `loops_min_gap_kb` in beads.

4. If accepted: store. After 200 failed attempts: skip — the slot
   contributes to the **deficit**.

### 6.3 Why a deficit can occur

The Poisson target ignores geometric saturation. With mean loop size
$\bar s$ and gap $g$, the maximum number of disjoint loops on a
chromosome of length $L$ is approximately

$$
n_\mathrm{max}^{(c)} \approx \frac{L^{(c)} - \text{exclusions}}{\bar s + g}
$$

Small chromosomes (chr I, III, VI) saturate at $\sim 80\%$, so any
positive Poisson fluctuation produces unplaceable slots. Global deficit
is typically 5–15% under default settings; > 20% triggers an explicit
warning.

### 6.4 Variability decomposition

| `loops_resample_per_replicate` | Effect |
|---|---|
| `true` (default) | Fresh ensemble per replicate → variance = thermal + inter-cellular |
| `false` | Shared ensemble → variance = thermal only |

Running both regimes lets you decompose
$\sigma^{2}(\text{Hi-C}) = \sigma^{2}_\text{thermal} + \sigma^{2}_\text{loops}$.

### 6.5 Topological exclusion

Two smc rings cannot interpenetrate in vivo. The non-overlap +
gap rule enforces this in one shot: it forbids both nesting (loop
inside loop) and interlocking (anchors interleaved). Verified
empirically: 0 nested pairs and 0 interlocked pairs across 10
replicates with default parameters.

### 6.6 k-ramping

Loops are added to the live state only after FIRE relaxation, when
the polymer is already at equilibrium. Anchors may then be tens of
$\sigma$ apart; setting $k = 30$ instantaneously would explode the
forces. Instead `loops_bond_k` is ramped from 0 to its target value
in 20 chunks over `loops_ramp_steps` steps. Numerical stability
verified; cost ≈ 5 s per replicate.

---

## 7. Pipeline

The driver is `nucleus.run.run(config_path)`. Five sequential stages:

### 7.1 `[setup]` — environment

- Load YAML and validate
- Compute the `barcode` (10-digit hash of all model-affecting
  parameters; see §8)
- Check / create the per-barcode output directory
- Initialise the HOOMD device (GPU if available, else CPU)

### 7.2 `[build]` — initial configuration

In `build.set_chromosomes`:

1. Auto-calibrate the nucleolar ellipsoid axes (binary search to match
   `nucleolus_target_fraction`).
2. Pre-place the chr XII rDNA chain inside the nucleolus via a
   deterministic backtracking snake-SAW, biased toward $+X$ to avoid
   knot formation at the entry point.
3. Reserve one bridge endpoint on the SPB-side of the rDNA start.
4. Place each non-XII chromosome via a biased self-avoiding walk:
   centromere sampled in a shell of radius `rabl_cen_shell` around the
   SPB, two arms grown anti-SPB with lateral bias.
5. Special handling for chr XII: cen → bridge endpoint → rDNA chain
   already placed → tail anti-SPB.
6. Fill remaining nucleolar lattice sites with `nuc_scaffold` beads
   (uniform sampling, occupancy `nucleolar_scaffold_occupancy`).
7. Add Gaussian jitter (`init_jitter`) and clamp to inside the wall.
8. Build the bond/angle topology and write the lattice frame to
   `lattice_init.gsd`.

### 7.3 `[fire]` — relaxation

A two-stage capped FIRE minimization with the SPB pinned:

- **Core stage**: WCA only on the chromatin/scaffold/wall + bonds + angles.
  No nucleolar attraction yet. Resolves overlaps from SAW jitter without
  pulling the nucleolar phase.
- **Full stage**: adds the nucleolar attractive LJ overrides. Settles the
  rDNA droplet.

Each stage runs up to `n_fire_*_blocks` × `n_fire_steps` iterations or
until `fire_tol` is met (whichever comes first). Per-particle
displacement is capped via `DisplacementCapped`.

The relaxed state is dumped to `calibration.gsd`. This file is **cached
by barcode** — re-running with identical model parameters reuses it.

### 7.4 `[run]` — Langevin production

For each replicate:

1. Reload `calibration.gsd` into a fresh `Simulation`.
2. Build the full force field (everything except FIRE-only minimizer
   bits).
3. Sample the smc loop ensemble for this replicate (if enabled),
   inject bonds via a snapshot, ramp $k$.
4. Thermalise momenta at $k_B T = 1$.
5. Run `n_run_steps` of NVT Langevin dynamics with timestep
   `dt_langevin` and friction `langevin_gamma`.
6. Dump positions every `run_dump_period` steps to
   `trajectory_NNN.gsd` (topology in frame 0, positions thereafter).
7. Write the loop ensemble metadata to `trajectory_NNN_loops.json`
   (seed + parameters + ancres) for downstream analysis.

### 7.5 `[hic]` — synthetic Hi-C (optional)

In `nucleus.hic.make_hic_from_directory`. For every dumped frame and
every pair $(i, j)$ of genomic chromatin beads at distance $d_{ij}$,
contribute

$$
K(d_{ij}) = \mathbf{1}\!\left[d_{ij} \le r_\mathrm{contact}\right]
\quad\text{(default)}
$$

or, when `hic_gaussian_sigma` is set to a positive value $\sigma_g$,

$$
K(d_{ij}) = \exp\!\left(-\frac{d_{ij}^2}{2\sigma_g^2}\right)\,
\mathbf{1}\!\left[d_{ij} \le r_\mathrm{contact}\right]
$$

where $r_\mathrm{contact}=$ `hic_contact_radius`. With the binary kernel
each frame contributes exactly 0 or 1 per pair; with the truncated
Gaussian kernel each pair contributes a continuous weight in $(0, 1]$,
which densifies single-replicate maps (recommended when the number of
saved frames per replicate is small). Truncation at
$r_\mathrm{cut} \sim 2.5$–$3.0\,\sigma$ matches sparse yeast Hi-C
statistics.

Contributions are accumulated across all frames and all replicates
into a single matrix, optionally normalised to a probability and
plotted (PNG and PDF). Non-genomic beads (`nuc_scaffold`, `spb`) are
excluded by construction.

---

## 8. Reproducibility

### 8.1 Seed hierarchy

A single user seed (`seed` in YAML) deterministically derives every
RNG used downstream:

| RNG | Derivation |
|---|---|
| Initial SAW placement | `seed` directly via `numpy.random.default_rng(seed)` |
| Per-replicate Langevin | `seed + production_seed_offset + i × production_seed_stride` |
| Per-replicate loop sampling | `SHA-256(seed‖i‖"smc-loops-v1")[:16]` |

Loop seeds are namespaced to prevent correlations between thermal noise
patterns and loop ensembles.

### 8.2 Barcode

A SHA-256 hash of all model-affecting protocol fields is computed and
truncated to a 10-digit decimal `uid`. Output is stored in
`data/<uid>/`. **Excluded** from the hash:

- `production_replicates`, `production_seed_*` (sampling, not the model)
- All `hic_*` (post-processing)
- Computed-only fields (`spb_position`, `nucleolus_center`)

Result: changing the number of replicates or Hi-C kernel does **not**
invalidate the FIRE cache, while changing physics (any `loops_*`,
`k_fene`, `bin_size`, …) creates a new directory.

### 8.3 What is stored

Per barcode directory:

- `config.yaml` — verbatim copy of the input
- `lattice_init.gsd` — output of `[build]`
- `calibration.gsd` — output of `[fire]`
- `configuration.npz` — bead types, bond topology, nucleolus geometry
- `trajectory_NNN.gsd` — Langevin trajectory of replicate $N$
- `trajectory_NNN_loops.json` — loop seed + parameters + anchor list
- `hic.npz`, `hic.png`, `hic.pdf` — synthetic Hi-C outputs

---

## 9. Console output

One line per stage event; no per-iteration noise.

```
[setup  ] device GPU (Tesla T4)
[setup  ] barcode 271656177 new (FIRE will run)
[build  ] 3589 particles (2423 chromatin + 1165 scaffold + 1 spb) | bin 5000 bp | R 20.0 sigma
[build  ] nucleolus 30.0% (axes 15.8/13.8/12.4) | occupancy 0.15 | rDNA Rg 6.3
[build  ] 2423 bonds | 2391 angles | lattice fill 0.13
[fire   ] core converged in 8/20 blocks  E/N -0.421 -> -0.512
[fire   ] full converged in 6/15 blocks  E/N -0.512 -> -0.583
[run    ] reduced t = 500 tau  (no MSD calibration)
[run    ] 25 replicate(s) x 100000 steps  dt=0.005
[loops  ] rep   1/25   268 placed (target 297, 10% deficit)  k 0→30 over 4000 steps  seed=7d7ba1012402a84b
[run    ] rep   1/25  seed=44   12.4s  (268 loops)
...
[run    ] all 25 replicate(s) done in 312.5s -> data/271656177
```

`[loops]` lines are emitted only when `loops_enable: true`. A `!`
prefix on any line marks a warning (e.g. deficit > 20%).

---

## 10. Quick start

```bash
# Environment (GPU build of HOOMD requires conda)
conda env create -f environment.yml
conda activate hoomd-nucleus-env

# Run the pipeline
nucleus run -i config.yaml

# Re-run Hi-C postprocessing on an existing barcode directory
nucleus hic -i data/271656177
```

Outputs land in `data/<barcode>/`. The `barcode` is printed at startup
and is also the folder name.

---

## 11. Key parameter reference

Only the parameters that meaningfully shape the model are listed.
WCA reduced units, FIRE internals, and YAML syntax knobs are omitted
— see `config.yaml` for the full set.

### Geometry

| Parameter | Default | Effect |
|---|---|---|
| `bin_size` | 5000 | bp per bead; sets resolution |
| `nucleus_radius` | 20.0 | Confining sphere radius (σ) |
| `spb_wall_fraction` | 0.95 | SPB position along $-X$ axis |
| `rabl_cen_shell` | 5.0 | Initial CEN sampling shell radius (σ) |

### Nucleolus

| Parameter | Default | Effect |
|---|---|---|
| `nucleolus_target_fraction` | 0.30 | Discrete volume fraction of $S_\mathrm{nuc}$ |
| `nucleolus_center_fraction` | 0.55 | Centre offset along $+X$ |
| `nucleolus_axis_ratio` | [1.15, 1.0, 0.9] | Ellipsoid anisotropy |
| `nucleolar_scaffold_occupancy` | 0.15 | Scaffold packing inside $S_\mathrm{nuc}$ |
| `epsilon_nucleolus` | 1.0 | Self-attraction strength inside the phase |
| `epsilon_chromatin_nucleolus` | 0.35 | Chromatin–nucleolar interface |
| `nucleolar_field_k` | 20.0 | Soft restoring field strength |

### Polymer mechanics

| Parameter | Default | Effect |
|---|---|---|
| `k_fene`, `r0_fene` | 30.0, 1.5 | Backbone Kremer-Grest |
| `k_cen_spb`, `r0_cen_spb` | 40.0, 1.0 | CEN–SPB tether (see §5.3) |
| `k_angle`, `r0_angle` | 2.0, 180° | Backbone persistence |
| `telomere_peripheral_k` | 0.25 | Telomere outward pull |
| `telomere_target_radius_fraction` | 0.88 | Target peripheral radius |

### Static smc loops

| Parameter | Default | Effect |
|---|---|---|
| `loops_enable` | `false` | Master switch |
| `loops_mean_spacing_kb` | 40.0 | Density (Poisson mean spacing) |
| `loops_size_min_kb`, `loops_size_max_kb` | 10, 100 | Truncation bounds |
| `loops_size_mean_kb` | 25.0 | Mean of truncated exponential |
| `loops_exclude_cen_kb` | 10.0 | Half-width forbidden around CEN |
| `loops_exclude_telo_kb` | 5.0 | Forbidden window at chromosome ends |
| `loops_min_gap_kb` | 5.0 | Min DNA gap between loops |
| `loops_resample_per_replicate` | `true` | Inter-cellular variability |
| `loops_bond_k` | 30.0 | Anchor stiffness ($\approx k_\mathrm{FENE}$) |
| `loops_ramp_steps` | 4000 | k-ramp duration |

### Production

| Parameter | Default | Effect |
|---|---|---|
| `dt_langevin` | 0.005 | Timestep (τ) |
| `n_run_steps` | 100000 | Steps per replicate |
| `production_replicates` | 25 | Number of independent runs |
| `langevin_gamma` | 1.0 | Friction coefficient |

### Hi-C

| Parameter | Default | Effect |
|---|---|---|
| `hic_contact_radius` | 2.5 | Hard cutoff radius (σ); upper bound on K(d) |
| `hic_gaussian_sigma` | `null` | `null` = binary K(d)=1 inside r_cut; positive = truncated Gaussian exp(-d²/(2σ²)) |
| `hic_ignore_neighbors` | 1 | Exclude diagonal+1 |
| `hic_normalize` | `probability` | Or `counts` |

---

## 12. References

The physical and biological choices follow these sources (non-exhaustive):

- **Kremer & Grest, J. Chem. Phys. 92, 5057 (1990)** — FENE+WCA polymer.
- **Weeks, Chandler & Andersen, J. Chem. Phys. 54, 5237 (1971)** — WCA.
- **Bystricky et al., J. Cell Biol. 168, 375 (2005)** — yeast nuclear
  organisation, centromere clustering near SPB.
- **Albert et al., J. Cell Biol. 202, 201 (2013)** — quantitative
  yeast 3D genome organisation.
- **Schalbetter et al., Nat. Cell Biol. 19, 1071 (2017)** — yeast
  G2/M Hi-C, smc loop signature.
- **Lazar-Stefanita et al., EMBO J. 36, 2684 (2017)** — yeast Hi-C
  across the cell cycle.
- **Naumova et al., Science 342, 948 (2013)** — static loop ensemble
  modelling of mitotic chromosomes.
- **Goloborodko et al., Biophys. J. 110, 2162 (2016)** — dynamic loop
  extrusion model (used here only as theoretical background; the
  implementation is static).
- **Bonev et al., Cell 171, 557 (2017)** — polymer-modelling
  framework for compartments and loops.