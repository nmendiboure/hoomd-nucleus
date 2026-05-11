# hoomd-nucleus

A coarse-grained molecular-dynamics model of the *Saccharomyces cerevisiae*
nucleus in G2/M, built on top of [HOOMD-blue](https://glotzerlab.engin.umich.edu/hoomd-blue/).
The pipeline produces independent equilibrium configurations, runs Langevin
dynamics, and post-processes the resulting trajectories into synthetic Hi-C
maps that can be directly compared with experimental cooler files
(Lazar-Stefanita 2017, Schalbetter 2017, Costantino 2020).

The goal is **first-order Hi-C structure** — Rabl configuration, nucleolar
isolation of chromosome XII, telomere periphery, optional static cohesin
loops — with every interaction biophysically justified and every YAML knob
documented.

---

## Table of contents

1. [Reading guide for non-physicists](#1-reading-guide-for-non-physicists)
2. [Biological hypotheses (Rabl configuration)](#2-biological-hypotheses-rabl-configuration)
3. [Coarse-graining and reduced units](#3-coarse-graining-and-reduced-units)
4. [The φ ↔ σ ↔ nm correspondence](#4-the-φ--σ--nm-correspondence)
5. [Geometry: nucleus, SPB, nucleolus](#5-geometry-nucleus-spb-nucleolus)
6. [Bead types and chromatin layout](#6-bead-types-and-chromatin-layout)
7. [Force field](#7-force-field)
8. [The C++ nucleolar plugin](#8-the-c-nucleolar-plugin)
9. [Static cohesin (SMC) loops](#9-static-cohesin-smc-loops)
10. [Pipeline and reproducibility](#10-pipeline-and-reproducibility)
11. [Synthetic Hi-C: kernel, units, formaldehyde mapping](#11-synthetic-hi-c-kernel-units-formaldehyde-mapping)
12. [Hi-C balancing, P(s), observed/expected, bad bins](#12-hi-c-balancing-ps-observedexpected-bad-bins)
13. [Quick start](#13-quick-start)
14. [Parameter reference](#14-parameter-reference)
15. [References](#15-references)

---

## 1. Reading guide for non-physicists

A few terms appear everywhere — defined once, used throughout.

- **σ (sigma)** is the diameter of one bead in the simulation. It is the
  natural length unit. Distances, radii, bond rest lengths are all stated
  in "σ units". The number of nanometres per σ is *not* fixed — it is
  derived from biological inputs (§4).
- **ε (epsilon)** is the natural energy unit. The simulation runs at
  $k_B T = 1\,\varepsilon$.
- **Lennard-Jones (LJ) potential**: a model interaction between two
  particles. Strong short-range repulsion (the $r^{-12}$ branch) prevents
  beads from overlapping. A longer-range attraction (the $r^{-6}$ branch)
  is what makes two beads stick when you want them to.
$$
U_\mathrm{LJ}(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]
$$
- **WCA (Weeks-Chandler-Andersen) potential**: the LJ truncated at its
  minimum $r_\mathrm{cut} = 2^{1/6}\sigma \approx 1.1225\,\sigma$ and
  shifted to zero. Same repulsive wall, **no attraction**. It is the
  generic "two things cannot overlap" interaction. Whenever the README
  says "WCA", picture purely-excluded-volume hard-sphere-like behaviour
  with a tiny softness.
- **ForceShiftedLJ**: HOOMD's implementation of the LJ where the force is
  shifted to zero at $r_\mathrm{cut}$ (avoids a force discontinuity that
  would otherwise heat the system). Setting $r_\mathrm{cut}=2^{1/6}\sigma$
  gives WCA; setting $r_\mathrm{cut}=2.5\sigma$ exposes the attractive
  well.
- **Harmonic bond / angle**: a simple spring,
  $U = \tfrac{1}{2} k\,(x - x_0)^2$. Used for chromatin backbone, for
  centromere–SPB tethers, for cohesin loops, and for the chain stiffness
  (angle between three consecutive beads).
- **FIRE**: an energy-minimisation algorithm. We use it to relax the
  initial configuration (clean up overlaps from the geometric builder)
  before starting Langevin dynamics.
- **Langevin dynamics**: stochastic Newtonian dynamics with friction and
  a random thermal kick. This is the production integrator — it produces
  the trajectories the Hi-C is computed from.
- **τ (tau)**: the reduced time unit, $\tau = \sigma\sqrt{m/\varepsilon}$.
  Without an experimental MSD calibration, τ has no calibrated value in
  seconds.

If you want a one-paragraph mental picture: chromatin is a chain of beads
that cannot overlap (WCA), connected by springs (harmonic backbone), with
a mild bending stiffness (harmonic angle), confined inside a sphere (the
nucleus). Some beads are special — centromeres are tied to the SPB, the
rDNA is locked inside an ellipsoid (the nucleolus), telomeres are gently
pulled to the periphery and cluster mildly. We run this at thermal
equilibrium and read out which bead pairs are in contact often. That
contact frequency *is* the synthetic Hi-C map.

---

## 2. Biological hypotheses (Rabl configuration)

The model captures four well-documented properties of the budding-yeast
G2/M nucleus, leaving everything else implicit.

### 2.1 Rabl configuration — centromeres clustered at the SPB

The 16 centromeres are tethered near the spindle pole body (SPB), with
the chromosome arms emanating into the bulk of the nucleus and the
telomeres pointing toward the opposite hemisphere. This is the
hallmark "Rabl" geometry inherited from anaphase.

> Jin et al., *J. Cell Biol.* 141, 21 (1998) — yeast nuclei display
> prominent centromere clustering throughout the cell cycle.
> Bystricky et al., *J. Cell Biol.* 168, 375 (2005)
> — chromosome looping and territorial organisation in yeast.
> Duan et al., *Nature* 465, 363 (2010) — Hi-C confirmation of Rabl.

**Implementation.** Each centromere bead is connected to the (immobile)
SPB bead by a harmonic spring. The SPB sits near the inner nuclear wall
at $(-f_w R, 0, 0)$, with $f_w \approx 0.95$.

### 2.2 Nucleolar isolation of chromosome XII rDNA

The ~150 tandem repeats of the rDNA array on chromosome XII fold into a
dense, phase-separated nucleolus, anti-clustered relative to the
centromeres. Hi-C reads the nucleolus as a quasi-isolated compartment.

> Albert et al., *J. Cell Biol.* 202, 201 (2013)
> — systematic characterisation of chr XII conformation and dynamics.
> Lazar-Stefanita et al., *EMBO J.* 36, 2684 (2017)
> — yeast 4D Hi-C across the cell cycle; nucleolus as a Hi-C block.
> Costantino et al., *eLife* 9, e59889 (2020) — cohesin residency
> determines chromatin loop patterns at the rDNA.

**Implementation.** A clipped ellipsoid anti-SPB defines the nucleolar
compartment. The genomic chr XII rDNA bins are tagged `rdna`. A
population of **off-chain rDNA copies** (also typed `rdna`, not bonded to
the chain) fills the ellipsoid to represent the tandem-array
multiplicity. A C++ plugin enforces two things: it *anchors* rDNA-typed
beads inside the ellipsoid, and it *excludes* all other chromatin from it
(§8).

### 2.3 Telomere peripheral tendency and clustering

Telomeres are enriched at the inner nuclear envelope and form 6–8 foci of
~4 telomeres each (mediated by the Sir3 silencing complex), rather than
spreading uniformly.

> Gotta et al., *J. Cell Biol.* 134, 1349 (1996)
> — telomere clustering and colocalisation with Rap1/Sir3/Sir4.
> Hediger et al., *Curr. Biol.* 12, 2076 (2002)
> — live imaging; yKu and Sir define redundant tethering pathways.
> Bupp et al., *J. Cell Biol.* 179, 845 (2007)
> — Mps3-dependent telomere anchoring at the nuclear periphery.
> Hozé et al., *Mol. Biol. Cell* 24, 1791 (2013)
> — physical aggregation–dissociation model of telomere clustering.
> Guidi et al., *Genome Biol.* 16, 206 (2015)
> — telomere hyperclusters in long-lived quiescent cells.

**Implementation.** Telomeres feel the spherical wall *with the
attractive branch of LJ exposed*: the wall has a shallow well centred at
a chosen radial fraction (default 0.88 R). On top of that, the (telo,
telo) pair gets its own attractive LJ override that drives mild
clustering. Telomeres are not pinned to fixed positions.

### 2.4 Static cohesin/SMC loops (optional)

In G2/M, cohesin residence times (~10–30 min) exceed the Hi-C
observation window. The dominant Hi-C signature can be captured by a
**static, equilibrium ensemble** of long-lived loops without modelling
extrusion dynamics.

> Naumova et al., *Science* 342, 948 (2013) — organisation of the
> mitotic chromosome; consecutive-loop array model.
> Schalbetter et al., *Nat. Cell Biol.* 19, 1071 (2017)
> — yeast G2/M Hi-C; cohesin compacts arms via cis-loops.
> Goloborodko et al., *Biophys. J.* 110, 2162 (2016)
> — chromosome compaction by active loop extrusion
> (background; we use a static representation).

**Implementation.** One harmonic bond per loop, drawn per replicate from
a truncated-exponential size distribution (§9). Anchors exclude
centromeres, telomere windows, and rDNA bins.

### 2.5 What the model deliberately omits

- Sister chromatids (cohesion is implicit, absorbed by polymer stiffness
  and the cohesin loop ensemble).
- The mitotic spindle pulling forces.
- Active processes: transcription, replication forks.
- Nuclear envelope deformation.
- Single-cell observables beyond coarse statistics.

---

## 3. Coarse-graining and reduced units

### 3.1 One bead = `bin_size` base pairs of chromatin

The chromatin is discretised at a uniform resolution. The default
`bin_size = 2000 bp` gives ~6000 beads spanning the 12 Mb yeast genome.
For each chromosome $c$, the number of beads is
$\lceil L_c / \mathrm{bin\_size} \rceil$.

Smaller `bin_size` → more beads → finer Hi-C resolution and finer
resolution for cohesin loops, at the cost of CPU time. The validator
disables cohesin loops automatically when `bin_size > 4000 bp` because
cohesin loops have a median size of ~10 kb and need to be at least a few
beads wide to be meaningful (Schalbetter 2017).

### 3.2 Reduced units

HOOMD computes everything in dimensionless ("LJ" or "reduced") units:

| Quantity        | Symbol           | Reduced value |
|-----------------|------------------|---------------|
| Length          | σ                | 1             |
| Mass            | m                | 1             |
| Energy          | ε                | 1             |
| Temperature     | $k_B T$          | 1             |
| Time            | $\tau$           | $\sigma\sqrt{m/\varepsilon}$ |

These are the `lj_*` entries in `config.yaml`. **Do not change them.**
They are not knobs — they declare the unit convention.

### 3.3 Time has no calibrated value by default

Without an experimental locus-MSD calibration, one MD step has no
physical duration. `dt_langevin` is in units of τ. If you calibrate
against an experimental MSD curve and want to report time in seconds,
set `seconds_per_tau` in the config. The runtime will then echo the
production length in both τ and seconds, but nothing in the simulation
itself depends on this number.

---

## 4. The φ ↔ σ ↔ nm correspondence

This is one of the most important conceptual points. **σ is not 50 nm by
fiat.** It is *derived* from two biological inputs: the physical nuclear
radius and the chromatin volume fraction.

### 4.1 The two inputs

- `nucleus_radius_um` (default **1.0 µm**): the physical radius of the
  yeast nucleus. ~1 µm is the consensus value for G2/M
  (Albert 2013, Wang 2016).
- `nucleus_phi` (default **0.10**): the chromatin volume fraction inside
  the nucleus, i.e. the total volume of all chromatin beads divided by
  the volume of the nucleus,
  $\varphi = N (\pi/6) \sigma^{3} / [(4/3)\pi R^{3}]$.
  Yeast estimates from chromatin-conformation modelling place this in
  the **0.08–0.15** range (Tjong 2012, Wong 2012, Arbona 2017).

### 4.2 What gets derived

Given $N$ chromatin beads (a function of `bin_size`), $R_\mathrm{µm}$,
and $\varphi$, the protocol solves
$$
\sigma_\mathrm{nm} = \left(\frac{8\,\varphi}{N}\right)^{1/3} \cdot R_\mathrm{µm}\cdot 10^{3}
$$
for the bead diameter, and
$$
R_\mathrm{\sigma} = \left\lfloor \frac{R_\mathrm{nm}}{\sigma_\mathrm{nm}} \right\rfloor
$$
for the nuclear radius in σ units. The floor is intentional — it makes
the value stable across YAML edits so the FIRE cache key is reproducible.

After this resolution, the build logs (and `configuration.npz` metadata)
report all three numbers: `R = 20 sigma = 1.0 µm (sigma = 50 nm,
phi = 0.10)`. They are mutually consistent.

### 4.3 Worked example with defaults

At `bin_size = 2000 bp` the genome contains $N \approx 6010$ beads.
Then for $R_\mathrm{µm}=1.0$, $\varphi = 0.10$:
$$
\sigma_\mathrm{nm} = \left(\frac{8 \cdot 0.10}{6010}\right)^{1/3} \cdot 1000 \approx 53\,\text{nm}
$$
$$
R_\sigma = \lfloor 1000 / 53 \rfloor = 18\,\sigma
$$

So **one bead is ~53 nm wide and represents 2 kb of yeast chromatin**.
The interpretation is geometric: 2 kb of nucleosome-level fibre coils
into a globular blob of roughly that size at $\varphi = 0.10$.

### 4.4 Sanity ranges (warnings in the logs)

- $\varphi > 0.30$: chromatin is densely packed. The build may stall and
  FIRE may eject particles. Raise `nucleus_radius_um` or lower
  `nucleus_phi`.
- $\varphi < 0.02$: unrealistically dilute for yeast.
- $R_\sigma < 8$: the coarse resolution barely fits in the nucleus.

### 4.5 Inter-replicate φ jitter (cell-to-cell variability)

Real yeast cells have variable nuclear sizes and chromatin compaction.
Setting `phi_jitter_enable: true` makes each replicate sample its own
$\varphi$ from a uniform or truncated-Gaussian distribution (bounds
`phi_jitter_min`/`phi_jitter_max`, optional `phi_jitter_std`). σ_nm and
$R_\sigma$ are re-derived per replicate, deterministically from the
replicate seed.

When jitter is on, the number of off-chain rDNA copies is **locked** to
the value computed at the central φ, so every replicate produces a
particle frame of the same shape. This is required for Hi-C aggregation
(the same row/column mapping must work for every replicate).

---

## 5. Geometry: nucleus, SPB, nucleolus

### 5.1 The spherical nucleus

The nucleus is a hard sphere of radius `nucleus_radius`. Confinement is
enforced by an inward-facing spherical wall force
(`hoomd.md.external.wall.ForceShiftedLJ`).

The wall is per-particle-type, which lets the same construct enforce two
different physics simultaneously:

- **For chromatin (`dna`, `cen`, `rdna`)**: WCA. $r_\mathrm{cut}$ at the
  LJ minimum. The wall is purely repulsive — beads cannot leave the
  envelope, but they feel no force as long as they are more than ~1 σ
  away from the wall.
- **For telomeres**: the *attractive* branch is exposed. The minimum of
  the LJ potential is positioned at radial distance
  $r_\mathrm{target} = $ `telomere_target_radius_fraction · R`. This
  pulls telomeres toward the periphery without pinning them; the
  $r^{-12}$ branch keeps them from crashing into the membrane regardless
  of the well depth.
- **For the SPB**: $\varepsilon = 0$, $r_\mathrm{cut}=0$. The SPB feels
  no wall force at all (it is held in place by its $10^4 m$ mass).

### 5.2 The spindle pole body (SPB)

A single bead, type `spb`, at $\mathbf{x}_\mathrm{SPB} = (-f_w R, 0, 0)$
with `spb_wall_fraction = 0.95`. Mass $10^{4}\, m$ keeps it effectively
immobile against any thermal kick from Langevin. The SPB has no
non-bonded interaction with anything — it is excluded from the pair
force, the wall force, and the nucleolar plugin. Its only mechanical
role is to anchor the 16 cen–SPB harmonic springs.

### 5.3 The nucleolus

The nucleolus is modelled as a **clipped ellipsoid** anti-SPB. Centre at
$(+f_c R, 0, 0)$ with `nucleolus_center_fraction = 0.55`. The three
semi-axes $(a, b, c)$ default to ratio $(1.15, 1.0, 0.9)$ (slight
flattening along the $z$ axis).

If `nucleolus_auto_axes: true`, a binary search determines the overall
scaling so the *discrete* volume fraction of the ellipsoid∩sphere
intersection matches `nucleolus_target_fraction = 0.30` (about 30 % of
the nucleus is nucleolar, consistent with Albert 2013). The calibrated
axes are written back into the protocol and stored in `configuration.npz`
for later post-processing.

The ellipsoid has three mechanical roles, each handled by the C++
plugin (§8): anchoring rDNA beads inside, excluding non-rDNA chromatin
from inside, and acting as a hard volume that the SAW builder respects
during initial placement.

---

## 6. Bead types and chromatin layout

### 6.1 The five bead types

| Type   | Role                                       | In Hi-C? |
|--------|--------------------------------------------|---------|
| `dna`  | generic chromatin bead                     | ✓ |
| `cen`  | centromere bead, tethered to SPB           | ✓ |
| `telo` | terminal bead of each chromosome arm       | ✓ |
| `rdna` | chr XII rDNA bins **and** off-chain copies | ✓ (folded onto chr XII rDNA bins) |
| `spb`  | spindle pole body                          | ✗ excluded |

### 6.2 Reference genome (R64-4-1)

Chromosome lengths in base pairs and centromere midpoints are
hard-coded from SGD (`src/nucleus/genome.py`). For each chromosome
bead at local index $i$, the type is assigned by priority:

1. If $i = 0$ or $i = n-1$ → `telo`.
2. Else if chromosome is XII and the bead spans
   `[RDNA_START_BP, RDNA_END_BP)` → `rdna`.
3. Else if the bead spans the centromere midpoint → `cen`.
4. Otherwise → `dna`.

Telomere wins over rDNA so the chr XII right telomere stays a regular
peripheral telomere, even though it lies on the rDNA-bearing arm.

### 6.3 Off-chain rDNA copies (volumetric tandem-array model)

The genomic rDNA on chr XII spans a short window in the model
(`RDNA_START_BP = 450 000`, `RDNA_END_BP = 470 000`). The biological
rDNA array has ~150 tandem copies of the rDNA unit. We represent the
volumetric multiplicity by adding **off-chain `rdna` beads** that fill
the nucleolar ellipsoid:

- They are typed `rdna`, so they feel the C++ anchor force and the
  rDNA–rDNA pair attraction.
- They have **no backbone bonds** — they are not connected to chr XII.
- For Hi-C, each off-chain copy is folded onto one of the genomic chr
  XII rDNA bins via a round-robin map (`bead_to_matrix` in
  `configuration.npz`). This means contacts involving copies show up in
  the chr XII rDNA rows/columns of the Hi-C matrix, mimicking the
  experimental signal where every PCR-equivalent of the array
  contributes to the same mapped position.

Count is set by `nucleolar_copies_count` (`auto` or an explicit integer).
`auto` targets `nucleolar_copies_occupancy` (default 0.20) times the
ellipsoid volume in unit-σ "sites".

### 6.4 Topology

- **Backbone bonds**: one per pair of adjacent beads on the same
  chromosome, type `backbone`.
- **CEN–SPB tethers**: one per chromosome, type `cen_spb`.
- **Angle bonds**: one per triplet of consecutive backbone beads, type
  `backbone`.
- **SMC bonds**: one per static cohesin loop (when enabled), type
  `smc`. Injected per replicate.

---

## 7. Force field

The total potential energy is
$$
\begin{aligned}
U = &\;U_\mathrm{WCA} + U_\mathrm{backbone} + U_\mathrm{cen{-}SPB} + U_\mathrm{angle}\\
    &+ U_\mathrm{nuc{-}attr} + U_\mathrm{telo{-}telo} + U_\mathrm{ellipsoid} + U_\mathrm{wall} + U_\mathrm{smc}
\end{aligned}
$$

Each term has a clear role. Let's take them one by one.

### 7.1 Excluded volume (WCA, every pair by default)

Every pair of types defaults to the **Weeks-Chandler-Andersen**
potential, i.e. an LJ truncated at its minimum:
$$
U_\mathrm{WCA}(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right] + \varepsilon
\quad \text{for } r \le 2^{1/6}\sigma, \text{ else } 0
$$
This is the canonical "two things cannot overlap" interaction. The
$+\varepsilon$ shift ensures $U_\mathrm{WCA}(r_\mathrm{cut}) = 0$, so
there is no jump at the cut-off. HOOMD's implementation is
`md.pair.ForceShiftedLJ` with $r_\mathrm{cut} = 2^{1/6}\sigma$.

Some pairs override this default to expose the LJ attractive well (next
two sections).

### 7.2 Backbone (harmonic)

Adjacent chromatin beads are connected by a harmonic spring:
$$
U_\mathrm{backbone}(r) = \tfrac{1}{2} k_\mathrm{bb}\,(r - r_{0,\mathrm{bb}})^{2}
$$
with `k_backbone = 100`, `r0_backbone = 1.0`. The combination with WCA
gives a rest length close to $1\,\sigma$ and a stiff backbone — stiff
enough that chains do not stretch through each other under thermal
kicks. (Chain uncrossability is enforced by the WCA pair force, *not* by
the bond well; that is the standard Kremer-Grest argument adapted to
harmonic bonds.)

### 7.3 Centromere–SPB tether (harmonic)

Each centromere is tied to the SPB:
$$
U_\mathrm{cen{-}SPB}(r) = \tfrac{1}{2} k_\mathrm{cs}\,(r - r_{0,\mathrm{cs}})^{2}
$$
with `k_cen_spb = 15`, `r0_cen_spb = 3.0`. With 16 centromeres on a shell
of radius $3\,\sigma$, the geometry leaves enough room without jamming.

The build clamps the placement shell so the initial cen-SPB distance is
no more than `r0_cen_spb + 2 σ`, otherwise FIRE has to relax 16
simultaneously stretched springs and the chains attached to the
centromeres can punch through the wall.

### 7.4 Backbone angular stiffness

A harmonic angle potential along consecutive backbone triplets:
$$
U_\mathrm{angle}(\theta) = \tfrac{1}{2} k_\mathrm{a}\,(\theta - \theta_0)^{2}
$$
with `k_angle = 3.0`, `r0_angle = 180°` (i.e. straight). This sets a
finite persistence length consistent with coarse-grained yeast
chromatin.

### 7.5 Nucleolar attractive overrides

Inside the nucleolar phase, certain pair interactions switch from WCA
(purely repulsive) to LJ with the attractive well exposed
(`ForceShiftedLJ` with a longer $r_\mathrm{cut}$):

| Pair                 | $\varepsilon$ | $r_\mathrm{cut}$ |
|----------------------|---------------|------------------|
| `rdna`–`rdna`        | `epsilon_nucleolus` = 0.5 | `r_cut_nucleolus` = 2.5 σ |
| `dna`–`rdna`, `cen`–`rdna`, `telo`–`rdna` | `epsilon_chromatin_nucleolus` = 1.0 | `r_cut_chromatin_nucleolus` = $2^{1/6}$ σ (WCA-like) |

The `rdna`–`rdna` attractive well is the engine of the phase-separated
droplet: rDNA beads attract each other strongly inside the cut-off, so
they coalesce into a dense nucleolar phase. The interface against bulk
chromatin is enforced by the C++ exclusion field (§8) rather than by
attractive cross-terms, so `chromatin_nucleolus` is kept essentially
repulsive at WCA range.

### 7.6 Telomere–telomere clustering

A `ForceShiftedLJ` override on the `(telo, telo)` pair:
$$
U_\mathrm{telo{-}telo}(r) = 4\,\varepsilon_\mathrm{tt}\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right] - U_\mathrm{shift}
\quad \text{for } r \le r_\mathrm{cut}^\mathrm{tt}
$$
with `telomere_pair_epsilon = 0.5`, `telomere_pair_r_cut = 2.5 σ`. This
models Sir3-mediated clustering. Empirical guidance:
- $\varepsilon_\mathrm{tt} \approx 0.5$ reproduces the ~6–8 foci of ~4
  telomeres each observed in wild-type G2/M (Gotta 1996, Hozé 2013).
- $\varepsilon_\mathrm{tt} \approx 1.0$ approaches the
  quiescence-hypercluster regime (Guidi 2015).
- $\varepsilon_\mathrm{tt} > 2$ collapses all 32 telomeres into one
  mega-cluster (non-physiological).
- $\varepsilon_\mathrm{tt} = 0$ disables the override (telomeres remain
  WCA-only).

### 7.7 Wall

Already described in §5.1. A `hoomd.md.external.wall.ForceShiftedLJ` on
the sphere of radius `nucleus_radius`, with per-type parameters:

- Default (`dna`, `cen`, `rdna`): WCA, repulsive.
- `telo`: attractive well centred at `telomere_target_radius_fraction · R`,
  depth `telomere_tether_epsilon`. The σ of this special LJ is computed
  so the minimum of the potential sits exactly at the target radius
  ($\sigma_\mathrm{telo} = (1 - f) R / 2^{1/6}$).
  Useful guidance for the well depth:
  - $\approx 0.05\,k_B T$: loose, frequent inward excursions.
  - $\approx 0.1\,k_B T$ (**default**): G2/M-like, ~70–90 % zone-I
    residence (consistent with Hediger 2002, Bupp 2007).
  - $\approx 1.0\,k_B T$: near-permanent peripheral attachment.
- `spb`: $\varepsilon = 0$ (the SPB doesn't see the wall).

### 7.8 Nucleolar ellipsoid plugin

A custom HOOMD plugin in C++ (CPU) and CUDA/HIP (GPU). Anchors rDNA
beads inside the ellipsoid and excludes non-rDNA chromatin from inside.
Full details in §8.

### 7.9 SMC loop bonds

When cohesin loops are enabled, one harmonic bond of type `smc` per
loop, with stiffness ramped on during FIRE. See §9.

### 7.10 Force coupling summary

| Term                      | HOOMD class                          | Applied to                  |
|---------------------------|--------------------------------------|-----------------------------|
| WCA (default)             | `md.pair.ForceShiftedLJ`             | every pair, default $r_\mathrm{cut}=2^{1/6}\sigma$ |
| rDNA–rDNA attraction      | `md.pair.ForceShiftedLJ` override    | `(rdna, rdna)`, $r_\mathrm{cut}=2.5\,\sigma$ |
| Telomere–telomere attract.| `md.pair.ForceShiftedLJ` override    | `(telo, telo)`, $r_\mathrm{cut}=2.5\,\sigma$ |
| Backbone bond             | `md.bond.Harmonic`                   | bond type `backbone` |
| CEN–SPB tether            | `md.bond.Harmonic`                   | bond type `cen_spb` |
| SMC loop bond             | `md.bond.Harmonic`                   | bond type `smc` |
| Backbone angle            | `md.angle.Harmonic`                  | every backbone triplet |
| Wall (per-type LJ)        | `md.external.wall.ForceShiftedLJ`    | every type except `spb` |
| Nucleolar field (plugin)  | `hoomd_ellipsoid.EllipsoidConfinement` | `rdna` (anchor), `dna`/`cen`/`telo` (exclusion) |

---

## 8. The C++ nucleolar plugin

`hoomd_ellipsoid` is a small native HOOMD plugin (CPU C++ + optional
CUDA/HIP) that replaces what would otherwise be a Python `force.Custom`
field. It evaluates a single dimensionless quadric for each particle:
$$
q(\mathbf{r}) = \left(\frac{x - c_x}{a_x}\right)^2 + \left(\frac{y - c_y}{a_y}\right)^2 + \left(\frac{z - c_z}{a_z}\right)^2
$$
where $(\mathbf{c}, \mathbf{a})$ are the ellipsoid centre and semi-axes.
$q < 1$ means inside the ellipsoid, $q > 1$ outside.

### 8.1 Two contributions, gated by particle type

For each particle, the plugin chooses one of two paths depending on
which type-mask the particle falls into:

- **Anchor** (active when $q > 1$, applied to `nucleolar_typeids` — the
  `rdna` type):
$$
U_\mathrm{anchor}(\mathbf{r}) = \tfrac{1}{2}\, k_\mathrm{anc}\,(q - 1)^2
$$
A soft restoring potential. Force vanishes when the particle is inside
($q < 1$), grows quadratically with how far outside it strays. This
keeps the genomic rDNA chain and the off-chain rDNA copies confined to
the nucleolar volume.

- **Exclusion** (active when $q < 1$, applied to `exclusion_typeids` —
  `dna`, `cen`, `telo`):
$$
U_\mathrm{exclusion}(\mathbf{r}) = \tfrac{1}{2}\, k_\mathrm{exc}\,(1 - q)^2
$$
The mirror image. Force vanishes outside the ellipsoid, grows
quadratically inside. This is the **primary boundary enforcement** that
keeps bulk chromatin out of the nucleolus — WCA against the off-chain
rDNA copies provides additional bead-by-bead exclusion, but the
analytical field is what makes the interface clean.

The stiffness defaults are `nucleolar_field_k = 5.0` and
`nucleolus_exclusion_k = 5.0`. Both are in reduced units of
$\varepsilon$.

### 8.2 Why C++ instead of `force.Custom`

A Python `force.Custom` would do exactly the same physics but with two
overheads per step: a GIL acquisition (~20 µs) and an
host↔device synchronisation if running on GPU (positions must be copied
to the host, force computed, copied back). At ~10⁵ steps × ~6000
particles × hundreds of replicates, that adds up.

The C++ plugin runs as a first-class HOOMD `ForceCompute`: zero Python
overhead per step, and one CUDA/HIP kernel call (one thread per
particle) on GPU. The plugin is loaded with `from hoomd_ellipsoid import
EllipsoidConfinement` and instantiated with `center`, `axes`, both
stiffnesses, and the two typeid masks. The Python wrapper transparently
picks the CPU or GPU implementation based on the simulation device.

Build instructions are in `plugin/README.md`. The default conda
environment ships an HOOMD CPU build; rebuilding with HIP/CUDA support
requires switching the conda HOOMD package.

---

## 9. Static cohesin (SMC) loops

### 9.1 The model

One `smc` harmonic bond per loop:
$$
U_\mathrm{loop}(r) = \tfrac{1}{2}\, k_\mathrm{loop}\, (r - r_0)^2
$$
with `loops_bond_k = 5.0` (default — mild restraint) and $r_0 = 1.0\,\sigma$
(contact distance). Increasing $k_\mathrm{loop}$ sharpens the loop
signature in the Hi-C off-diagonal; values near $k_\mathrm{backbone}$
make loops near-rigid topological constraints.

### 9.2 Sampling algorithm (per chromosome, per replicate)

The loop ensemble is **resampled per replicate** from a deterministic
seed (`SHA-256(base_seed ‖ rep_idx ‖ "smc-loops-v1")`). For each
chromosome $c$:

1. Draw a Poisson target $n^{(c)} \sim \mathrm{Poisson}(L^{(c)}_\mathrm{kb} / \Delta_\mathrm{kb})$
   with $\Delta = $ `loops_mean_spacing_kb`.

2. For each slot, up to 200 placement attempts:
   - Sample loop size from a truncated exponential:
   $$
   s \sim s_\mathrm{min} + \mathrm{Exp}(\mu = s_\mathrm{mean} - s_\mathrm{min}),
   \quad s \le s_\mathrm{max}
   $$
   - Sample anchor $a$ uniformly in $[0, n - n_s)$, set $b = a + n_s$
     where $n_s$ is $s$ converted to beads.
   - **Reject** if $a$ or $b$ is in a forbidden window (CEN ±
     `loops_exclude_cen_kb`, telomere ± `loops_exclude_telo_kb`, any
     rDNA bead), if the loop spans the centromere, or if $[a-g, b+g]$
     overlaps an already-placed loop with $g$ = `loops_min_gap_kb`
     in beads.

3. If accepted, store; after 200 failed attempts, skip (contributes to
   the deficit count).

### 9.3 The placement deficit

The Poisson target ignores geometric saturation. Small chromosomes can
saturate before all sampled slots are placed. The runtime logs
"placed/target (X % deficit)"; a deficit > 20 % triggers a warning.
Increase `loops_mean_spacing_kb` to lower the target if you see this
consistently.

### 9.4 Topological exclusion

Two cohesin rings cannot interpenetrate in vivo. The non-overlap + gap
rule enforces this combinatorially: it forbids both nesting (loop inside
loop) and interlocking (anchors interleaved).

### 9.5 k-ramping

Loops are added to the live state *after* the initial off-lattice build,
when anchors may be tens of σ apart. Setting $k = k_\mathrm{loop}$
instantaneously would explode the forces. Instead the loop stiffness is
held at 0 during the **core FIRE phase** and switched to its target
value during the **full FIRE phase**, so loops contract gradually as
FIRE relaxes the configuration.

---

## 10. Pipeline and reproducibility

The driver is `nucleus.run.run(config_path)`. Each replicate is
**independent**: its own build, its own FIRE, its own production run.
The seeds for everything are deterministically derived from the
user-level `seed`.

### 10.1 Stages, per replicate

1. **[build]** — initial off-lattice configuration.
   - Calibrate nucleolar ellipsoid axes (binary search).
   - Place the SPB.
   - Place the rDNA chain endpoints (just inside the ellipsoid, on the
     SPB axis).
   - Distribute telomeres on a Fibonacci sphere of radius
     `telomere_target_radius_fraction · R`.
   - Place centromeres in a shell around the SPB.
   - Grow each chromosome arm as a **Brownian bridge** between the
     centromere and the telomere (Gaussian step + drift toward target),
     respecting the nucleolar exclusion.
   - For chr XII: cen → bridge anchor (just outside ellipsoid) →
     genomic rDNA chain inside ellipsoid → tail walks back out to the
     right telomere.
   - Fill remaining nucleolar volume with off-chain rDNA copies.
   - Pre-FIRE overlap relaxation (cheap O(N log N) sweeps with
     cKDTree).
   - Write the lattice frame and the shared `configuration.npz`
     metadata.

2. **[loops]** — sample the cohesin ensemble (if enabled) and inject
   the bonds into the frame with $k = 0$.

3. **[fire]** — two-stage capped FIRE energy minimisation, SPB pinned.
   - **Core phase**: softened WCA (`fire_core_epsilon_scale = 0.05`),
     no nucleolar attraction, loops inert ($k=0$). This resolves
     build-time overlaps without driving the system into the
     attractive wells (which would freeze overlaps inside them).
   - **Full phase**: full $\varepsilon$, full attractive overrides,
     loops at target stiffness. Settles the rDNA droplet and the
     looped state.
   - Each stage runs up to `n_fire_*_blocks` × `n_fire_steps`
     iterations or until `fire_tol` is met. Per-particle motion is
     capped by `fire_max_displacement` so initial high-force overlaps
     don't kick particles through the wall.

4. **[run]** — Langevin production.
   - Reload the FIRE-relaxed state.
   - Build the full force field.
   - Thermalise momenta at $k_B T = 1$.
   - Run `n_run_steps` of NVT Langevin at `dt_langevin` with friction
     `langevin_gamma`.
   - Dump positions every `run_dump_period` steps to
     `trajectory_NNN.gsd`.

5. **[hic]** — synthetic Hi-C aggregation across replicates (§11).

### 10.2 MPI parallelism

Replicates run in parallel via MPI: rank 0 is a dynamic master, ranks
1..N-1 are workers. Each rank runs one HOOMD simulation on its own
process; no shared state. With `mpiexec -n N nucleus run -i config.yaml`,
N-1 replicates are in flight at any time.

A retry mechanism captures transient FIRE blow-ups (a particle escaping
the box on a stiff initial geometry): up to `max_retries` re-runs with
freshly perturbed seeds, all deterministic from `(base_seed, rep_idx,
attempt)`. Failures are logged with full traceback and seeds in
`error_log.txt`; a debug mode (`debug_rep_idx`) reproduces any
crashing replicate sequentially with no retry for inspection in a
debugger.

### 10.3 The barcode

A SHA-256 hash of all *model-affecting* protocol fields is computed and
truncated to a 10-digit decimal `uid`. Output lives in `data/<uid>/`.
Excluded from the hash:
- `production_replicates`, `production_overwrite`, debug flags.
- All `hic_*` (post-processing, not physics).
- Derived/computed fields.

Result: changing the number of replicates or any Hi-C parameter does
**not** invalidate the existing data directory, while changing any
physics parameter creates a new one. Reproducible re-runs.

### 10.4 What is stored per barcode

```
data/<uid>/
  config.yaml                         verbatim input
  configuration.npz                   shared topology / nucleolus geometry / bead_to_matrix
  lattice_init_NNN.gsd                build output for replicate N
  calibration_NNN.gsd                 FIRE output for replicate N
  trajectory_NNN.gsd                  Langevin trajectory for replicate N
  trajectory_NNN_loops.json           loop seed + parameters + anchors (when loops on)
  replicate_seeds.json                manifest of all replicates with seeds + timings
  error_log.txt                       crash + retry log (when applicable)
  hic/
    contacts.mcool                    canonical contact store
    metadata.json                     full Hi-C configuration + provenance
    README.txt                        auto-generated layout description
    map_<res>_raw.{pdf,png}           raw heatmap at resolution <res>
    map_<res>_balanced.{pdf,png}      ICE-balanced heatmap (if hic_balance_enable)
    map_<res>_oe.{pdf,png}            log2(observed/expected) heatmap
    map_<res>_bins.tsv                bin → (chrom, start, end, type) lookup
    ps_<res>.{pdf,png}                P(s) curve at <res>
```

---

## 11. Synthetic Hi-C: kernel, units, formaldehyde mapping

A Hi-C experiment counts cross-linked pairs of genomic loci. In silico,
we look at pairs of beads close in 3D space across many frames and many
replicates and count them.

### 11.1 The contact kernel

For each saved frame and each pair $(i, j)$ of genomic chromatin beads
at distance $d_{ij}$, the simulation contributes

- **Binary kernel** (default — `hic_gaussian_sigma: null`):
$$
K(d_{ij}) = \mathbf{1}\,[\,d_{ij} \le r_\mathrm{contact}\,]
$$
Each frame contributes exactly 0 or 1 per pair. The accumulated matrix is
the integer count of frames in which the two beads were "in contact".

- **Truncated Gaussian kernel** (when `hic_gaussian_sigma` is a positive
  value $\sigma_g$):
$$
K(d_{ij}) = \exp\!\left(-\frac{d_{ij}^2}{2\sigma_g^2}\right)\, \mathbf{1}\,[\,d_{ij} \le r_\mathrm{contact}\,]
$$
Each frame contributes a continuous weight in $(0, 1]$ per pair.
Densifies single-replicate maps; useful when the number of saved frames
per replicate is small.

Off-chain rDNA copies are folded onto the genomic chr XII rDNA bins via
`bead_to_matrix` before accumulation, so the matrix shape is always
$(N_\mathrm{chrom}, N_\mathrm{chrom})$ regardless of how many copies
were added.

### 11.2 What `hic_contact_radius` physically means

`hic_contact_radius` is the maximum distance at which two beads are
counted as "in contact". In the default config it is `1.5 σ`. Converting
to nanometres uses the same σ ↔ nm map as everywhere else (§4):
$$
r_\mathrm{contact}^\mathrm{nm} = 1.5 \cdot \sigma_\mathrm{nm}
$$
With the default `nucleus_radius_um = 1.0`, `nucleus_phi = 0.10`,
`bin_size = 2000` → σ_nm ≈ 53 nm, so $r_\mathrm{contact} \approx 80\,\mathrm{nm}$.

**Mapping to formaldehyde cross-linking.** Hi-C cross-links are formed
when two chromatin loci are within molecular-contact range of each
other during the fixation window. The original 3C protocol (Dekker
2002) uses 1 % formaldehyde for ~10 min at room temperature. Two
length scales matter:

- The formaldehyde cross-linker itself spans only ~2 Å, so the strict
  chemical reach is sub-nanometre and requires direct
  protein-mediated contact.
- The *effective* Hi-C capture distance is wider, because two loci
  that come close for any part of the fixation window have a non-zero
  cross-linking probability through the proteins decorating them. In
  practice this effective distance is **not directly measured**; it is
  inferred from polymer-model fits of Hi-C decay curves and is
  generally taken to be on the order of one bead diameter in the
  coarse-grained model.

We do not try to anchor `hic_contact_radius` to a single experimental
number. Treat it as a model knob: smaller values make the synthetic
signal closer to a strict "in-contact-now" definition; larger values
densify the map by counting near-contacts. Sensible defaults are
around one σ (the bead diameter). The Gaussian kernel is a soft
alternative that encodes a *probabilistic* contact: the probability
of being counted decays with distance rather than being a step
function, with $\sigma_g$ playing the role of an effective reach.

### 11.3 Excluded interactions on the diagonal

By construction, the diagonal of the contact matrix is dominated by
trivial polymer contacts (a bead with itself, or with its closest
backbone neighbours). The pipeline zeros:

- The strict diagonal when `hic_ignore_diagonal: true`.
- The first `hic_ignore_neighbors` off-diagonals on each side.

This is applied **per-resolution** (re-applied after each rebinning),
since at coarser resolutions a 1-bin separation no longer corresponds
to the same polymer distance.

### 11.4 Normalisation

- `hic_normalize: counts` → values are integer (binary kernel) or
  continuous (Gaussian) sums over frames.
- `hic_normalize: probability` → values are divided by the total number
  of frames, giving a per-frame contact probability in $[0, 1]$.

Both are derived from the same `contacts.mcool`. The mcool stores the
raw counts; normalisation happens only at plot time.

### 11.5 Multi-resolution rebinning + cooler export

`hic_rebin` lists target bin sizes in base pairs. Each must be a
multiple of `bin_size`. The native resolution is always included.

Each resolution is written under `resolutions/<res>` inside a single
`contacts.mcool` file (the standard format used by `cooler`, `cooltools`,
HiGlass, juicer-style toolchains). Heatmaps, P(s) curves, and O/E plots
are **read back from the mcool** rather than from in-memory arrays:
the on-disk archive is the canonical numerical source.

---

## 12. Hi-C balancing, P(s), observed/expected, bad bins

### 12.1 What "balancing" is and why we need it

Raw Hi-C counts are biased. Even in a simulation, two effects produce
spurious row-to-row variation:

- **Bin coverage**: some bins simply collect more contacts than others
  by virtue of where they sit (e.g. the rDNA bins on chr XII collect
  contributions from many off-chain rDNA copies and dominate their
  rows).
- **Boundary effects**: the last bead of each chromosome has fewer
  neighbours within `hic_contact_radius` than a bead in the middle.

In experimental Hi-C the analogous biases come from restriction site
density, mappability, GC content, and so on. The standard fix is
**iterative correction** (ICE — Imakaev 2012): rescale every row/column
by a per-bin weight so all marginals (row sums) become equal.

### 12.2 The ICE algorithm in one paragraph

Given a raw count matrix $M_{ij}$, find per-bin weights $w_i$ such that
the *balanced* matrix
$$
\tilde M_{ij} = w_i \cdot w_j \cdot M_{ij}
$$
has uniform marginals $\sum_j \tilde M_{ij} = $ const for every "good"
bin $i$. The fixed-point iteration is: compute marginals, divide each
row/column by the marginal, repeat until convergence (typically
20–100 iterations). Convergence is monitored via the variance of the
marginals; the threshold is `hic_balance_tol`. Maximum iterations
is `hic_balance_max_iters`.

We delegate this to `cooler.balance_cooler`, the reference
implementation used by experimental Hi-C pipelines, applied directly to
the per-resolution coolers in `contacts.mcool`. The weights are stored
as a per-bin `weight` column inside the cooler, so downstream tools that
read the file can ask for the balanced matrix natively
(`cooler.matrix(balance=True)`).

### 12.3 Bad bins (and why the rDNA stripe is white)

Not every bin can be balanced. ICE flags two categories as **bad** and
assigns them `weight = NaN`:

- **Low coverage**: bins with fewer than `hic_balance_min_nnz` non-zero
  pixels in their row/column are excluded — there is too little signal
  to estimate a reliable weight.
- **MAD outliers**: bins whose marginal lies more than
  `hic_balance_mad_max` median-absolute-deviations below the median
  marginal are excluded. These are pathologically under-covered rows.

In `map_<res>_balanced.{png,pdf}` bad bins render as **white stripes**
(NaN passes through to the colormap's `set_bad` colour). This matches
the experimental convention where the rDNA repeats on chr XII (which
are unmappable due to multi-mapping reads) appear as a white stripe in
cool files. In the simulation the same stripe arises from the rDNA bins
being hot (high marginal) — they fail MAD-max for the *opposite*
reason: the simulation lacks the "unmappable" mechanism so we get a
hot row instead of a missing one, but ICE prunes it either way.

`hic_balance_ignore_diags` controls how many diagonals (the trivially-
saturating short-range contacts) are masked from the balancing fit — by
default the first two. They are not removed from the matrix, just from
the *fit* that determines the weights.

When `hic_balance_cis_only: true` only intra-chromosomal blocks are
used for the fit. Use this if inter-chromosomal contacts are
artefactually depressed (e.g. very few frames per replicate).

The balancing diagnostic is printed at run time:
```
[hic] balance @    2000 bp -> converged=True iters=42 bad_bins=11/6010
```

### 12.4 Why the balanced map and the raw map both matter

- **Raw map** (`map_<res>_raw`): preserves absolute counts. Useful for
  P(s), for comparing two simulations with different total frame
  budgets, and for cross-checks against the unbalanced experimental map.
- **Balanced map** (`map_<res>_balanced`): the "clean" map you'd use for
  visual comparison with the published cooler files. Pathological rows
  drop out, the dynamic range is comparable across rows/columns.

Both are computed and saved when `hic_balance_enable: true`. The O/E
plot (next section) is built from the *balanced* matrix when available,
because the per-diagonal expectation would otherwise be dominated by
the hot rDNA rows.

### 12.5 P(s) — contact probability vs. genomic separation

A summary statistic that compresses the intra-chromosomal block down to
a 1D curve:
$$
P(s) = \frac{1}{N(s)} \sum_{(i, j),\; j - i = s,\; \text{same chr}} M_{ij}
$$
where $s$ is the genomic separation in base pairs (a multiple of the
bin size at the chosen resolution) and $N(s)$ is the number of bin pairs
contributing at that separation.

In log-log, $P(s)$ typically has a characteristic shape:
- Near $s \sim 0$: dominated by polymer Rouse-like behaviour, $P(s)
  \propto s^{-1}$ in the unconfined limit.
- Mid-range (~ tens of kb in yeast G2/M): a shoulder corresponding to
  the cohesin loop size (Schalbetter 2017).
- Beyond ~$L^{2/3}$ (where $L$ is the chromosome length): the confined
  globule regime, $P(s)$ flattens.

Comparing the synthetic $P(s)$ against an experimental one is one of
the most stringent tests of the model.

The plot is enabled by `hic_compute_ps: true`, written per resolution
as `ps_<res>.{png,pdf}` on a log-log axis.

### 12.6 Observed / expected (O/E)

A 2D normalisation that highlights *deviations* from the average:
$$
\mathrm{O/E}_{ij} = \frac{M_{ij}}{\mathbb{E}[M_{ij}]}
$$

Two regimes:
- **Intra-chromosomal blocks**: each diagonal $s$ is divided by its
  own mean. This removes the dominant $P(s)$ decay and exposes
  off-diagonal structure (loops, compartments).
- **Inter-chromosomal blocks**: each $(a, b)$ block is divided by its
  block mean. This makes centromere clusters, telomere clusters, and
  rDNA-mediated structure visible against the inter-chromosomal
  background.

The plot is the **log2** of the ratio, with a divergent (red/blue)
colormap symmetric around 0: red for "more than expected", blue for
"less". Enabled by `hic_plot_oe: true`, file
`map_<res>_oe.{png,pdf}`.

### 12.7 Why we read back from the mcool

A subtle but important point: heatmaps, P(s), O/E are all generated by
**loading the matrix back from `contacts.mcool`**, not from the
in-memory aggregation that produced it. This guarantees the on-disk
mcool is the single source of truth: if a downstream tool reads the
same file, it sees the same numbers as our plots.

---

## 13. Quick start

### 13.1 Install

```bash
conda env create -f environment.yml
conda activate hoomd-nucleus-env

# Build the C++ nucleolar plugin (CPU; HIP/CUDA if the conda HOOMD has GPU)
cd plugin && ./build.sh
cd ..

# Install the Python package
pip install -e .
```

### 13.2 Run

```bash
# Sequential
nucleus run -i config.yaml

# Parallel (one rank = one replicate, 1 master + N-1 workers)
mpiexec -n 8 nucleus run -i config.yaml
```

Output lands in `data/<barcode>/`. The barcode is printed at startup
and is the directory name.

### 13.3 Hi-C post-processing only

Re-run the Hi-C stage on an existing barcode directory (e.g. after
changing `hic_*` parameters — these do not affect the barcode):

```bash
nucleus hic -i data/<barcode>
```

---

## 14. Parameter reference

Only model-shaping parameters are listed. WCA reduced units, FIRE
internals, and YAML cosmetics are omitted — see `config.yaml` for the
full set.

### Geometry

| Parameter            | Default | Effect |
|----------------------|---------|--------|
| `bin_size`           | 2000    | bp per bead; sets resolution and σ |
| `nucleus_radius_um`  | 1.0     | physical nuclear radius (µm); anchors σ_nm |
| `nucleus_phi`        | 0.10    | chromatin volume fraction; with R_µm fixes σ |
| `nucleus_radius`     | null    | sigma units; if set, overrides mode A above |
| `spb_wall_fraction`  | 0.95    | SPB position along $-X$ axis (as fraction of R) |
| `rabl_cen_shell`     | 5.0     | initial CEN sampling shell radius (σ) |

### φ jitter (cell-to-cell variability)

| Parameter                  | Default  | Effect |
|----------------------------|----------|--------|
| `phi_jitter_enable`        | true     | sample φ per replicate |
| `phi_jitter_distribution`  | gaussian | `uniform` or `gaussian` (truncated) |
| `phi_jitter_min` / `_max`  | 0.07/0.13| support of the distribution |
| `phi_jitter_std`           | 0.007    | gaussian std (when `gaussian`) |

### Nucleolus and rDNA copies

| Parameter                       | Default | Effect |
|---------------------------------|---------|--------|
| `nucleolus_auto_axes`           | true    | binary-search axes to match target fraction |
| `nucleolus_target_fraction`     | 0.30    | nucleolus / nucleus volume fraction |
| `nucleolus_center_fraction`     | 0.55    | nucleolus centre offset along $+X$ |
| `nucleolus_axis_ratio`          | [1.15, 1.0, 0.9] | axis anisotropy |
| `nucleolus_a/b/c`               | 14.0    | manual axes (only if `nucleolus_auto_axes: false`) |
| `nucleolar_copies_count`        | auto    | off-chain rDNA copy count (`auto` or int) |
| `nucleolar_copies_occupancy`    | 0.20    | target $|\mathrm{rdna}| / |S_\mathrm{nuc}|$ (when `auto`) |
| `epsilon_nucleolus`             | 0.5     | rDNA–rDNA attractive well depth ($k_B T$) |
| `r_cut_nucleolus`               | 2.5     | rDNA–rDNA LJ cut-off (σ) |
| `epsilon_chromatin_nucleolus`   | 1.0     | dna/cen/telo–rdna $\varepsilon$ (kept WCA-like) |
| `r_cut_chromatin_nucleolus`     | 1.122   | dna/cen/telo–rdna cut-off (WCA range) |
| `nucleolar_field_k`             | 20      | anchor stiffness (C++ plugin) |
| `nucleolus_exclusion_k`         | 20      | exclusion stiffness (C++ plugin) |

### Polymer mechanics

| Parameter      | Default | Effect |
|----------------|---------|--------|
| `k_backbone`   | 100.0   | backbone bond stiffness |
| `r0_backbone`  | 1.0     | backbone bond rest length (σ) |
| `k_cen_spb`    | 15.0    | CEN–SPB harmonic spring |
| `r0_cen_spb`   | 3.0     | CEN–SPB rest length (σ) |
| `k_angle`      | 3.0     | backbone angular stiffness |
| `r0_angle`     | 180°    | rest angle (straight) |

### Telomere wall and clustering

| Parameter                          | Default | Effect |
|------------------------------------|---------|--------|
| `telomere_target_radius_fraction`  | 0.82    | well minimum at fraction × R |
| `telomere_tether_epsilon`          | 0.1     | wall well depth ($k_B T$) |
| `telomere_pair_epsilon`            | 0.5     | telo–telo attractive well depth ($k_B T$) |
| `telomere_pair_r_cut`              | 2.5     | telo–telo LJ cut-off (σ) |

### Static SMC loops

| Parameter                  | Default | Effect |
|----------------------------|---------|--------|
| `loops_enable`             | true    | master switch (auto-off when `bin_size > 4000`) |
| `loops_mean_spacing_kb`    | 14.0    | Poisson mean spacing between loops |
| `loops_size_min_kb`        | 6.0     | min loop size |
| `loops_size_max_kb`        | 40.0    | max loop size |
| `loops_size_mean_kb`       | 10.0    | truncated-exponential mean |
| `loops_exclude_cen_kb`     | 0.0     | half-width forbidden around CEN |
| `loops_exclude_telo_kb`    | 15.0    | forbidden window at chromosome ends |
| `loops_min_gap_kb`         | 10.0    | min DNA gap between loops |
| `loops_bond_k`             | 5.0     | loop harmonic stiffness |

### FIRE

| Parameter                 | Default | Effect |
|---------------------------|---------|--------|
| `fire_core_epsilon_scale` | 0.05    | softens WCA during core phase |
| `dt_fire`                 | 0.0005  | FIRE timestep |
| `fire_tol`                | 1.0e-2  | convergence threshold |
| `fire_max_displacement`   | 0.05    | per-step max move (σ) |
| `n_fire_core_blocks`      | 30      | max blocks of `n_fire_steps` (core) |
| `n_fire_full_blocks`      | 30      | max blocks of `n_fire_steps` (full) |
| `n_fire_steps`            | 1000    | steps per FIRE block |

### Production (Langevin)

| Parameter               | Default | Effect |
|-------------------------|---------|--------|
| `dt_langevin`           | 0.01    | timestep (τ) |
| `n_run_steps`           | 200000  | steps per replicate |
| `run_dump_period`       | 2000    | save positions every N steps |
| `langevin_gamma`        | 1.0     | friction coefficient |
| `production_replicates` | 80      | number of independent cells |
| `max_retries`           | 2       | crash retries per replicate |

### Hi-C — kernel and accumulation

| Parameter                | Default      | Effect |
|--------------------------|--------------|--------|
| `hic_enable`             | true         | run the Hi-C stage |
| `hic_contact_radius`     | 1.5          | contact cut-off (σ); cross-link reach analogue |
| `hic_gaussian_sigma`     | null         | `null` → binary kernel; positive → Gaussian |
| `hic_frame_start/stop/stride` | 0/null/1 | frame selection |
| `hic_ignore_diagonal`    | true         | zero the main diagonal |
| `hic_ignore_neighbors`   | 1            | zero this many off-diagonals on each side |
| `hic_normalize`          | probability  | `counts` or `probability` |
| `hic_block_size`         | 512          | inner blocking for dense kernel |

### Hi-C — multi-resolution + cooler export

| Parameter                | Default | Effect |
|--------------------------|---------|--------|
| `hic_rebin`              | [5000, 10000, 20000] | extra resolutions (bp) |
| `hic_export_cooler`      | true    | write `contacts.mcool` |
| `hic_compute_ps`         | true    | compute P(s) per resolution |
| `hic_plot_oe`            | true    | log2(O/E) heatmap per resolution |

### Hi-C — ICE balancing

| Parameter                   | Default | Effect |
|-----------------------------|---------|--------|
| `hic_balance_enable`        | true    | ICE-balance every resolution in the mcool |
| `hic_balance_mad_max`       | 3       | drop bins > N MADs below median marginal |
| `hic_balance_min_nnz`       | 10      | drop bins with too few non-zero pixels |
| `hic_balance_ignore_diags`  | 2       | diagonals masked from the fit |
| `hic_balance_tol`           | 1.0e-5  | convergence tolerance |
| `hic_balance_max_iters`     | 200     | iteration cap |
| `hic_balance_cis_only`      | false   | restrict fit to intra-chromosomal blocks |

---

## 15. References

The biological and biophysical choices follow these sources
(non-exhaustive — see also the in-source comments for specific
calibrations).

All citations below have been individually checked against PubMed /
the publisher record. Volume and page numbers are the canonical
journal record.

**Coarse-grained polymer physics**
- Weeks, Chandler & Andersen, *J. Chem. Phys.* 54, 5237 (1971) — WCA.
- Kremer & Grest, *J. Chem. Phys.* 92, 5057 (1990) — bead-spring polymer.
- Bitzek et al., *Phys. Rev. Lett.* 97, 170201 (2006) — the FIRE algorithm.

**Yeast nuclear organisation**
- Jin et al., *J. Cell Biol.* 141, 21 (1998)
  — centromere clustering throughout the cell cycle.
- Bystricky et al., *J. Cell Biol.* 168, 375 (2005)
  — chromosome looping and territorial organisation.
- Duan et al., *Nature* 465, 363 (2010) — first yeast Hi-C; Rabl confirmed.
- Albert et al., *J. Cell Biol.* 202, 201 (2013)
  — conformation and dynamics of budding-yeast chromosome XII.

**Telomere positioning and clustering**
- Gotta et al., *J. Cell Biol.* 134, 1349 (1996)
  — telomere clustering and colocalisation with Rap1/Sir3/Sir4.
- Hediger et al., *Curr. Biol.* 12, 2076 (2002)
  — live imaging of telomeres; redundant yKu / Sir tethering pathways.
- Bupp et al., *J. Cell Biol.* 179, 845 (2007)
  — Mps3-dependent telomere anchoring at the nuclear periphery.
- Hozé et al., *Mol. Biol. Cell* 24, 1791 (2013)
  — aggregation–dissociation model of telomere clustering.
- Guidi et al., *Genome Biol.* 16, 206 (2015)
  — spatial reorganisation of telomeres in quiescence.

**Cohesin loops and Hi-C in yeast G2/M**
- Naumova et al., *Science* 342, 948 (2013)
  — organisation of the mitotic chromosome; loop-array model.
- Goloborodko et al., *Biophys. J.* 110, 2162 (2016)
  — chromosome compaction by active loop extrusion.
- Lazar-Stefanita et al., *EMBO J.* 36, 2684 (2017)
  — 4D Hi-C dynamics of yeast chromosomes through the cell cycle.
- Schalbetter et al., *Nat. Cell Biol.* 19, 1071 (2017)
  — SMC complexes compact mitotic chromosomes; cohesin loops on arms.
- Costantino et al., *eLife* 9, e59889 (2020)
  — cohesin residency determines chromatin loop patterns in yeast.

**Hi-C method and analysis**
- Dekker et al., *Science* 295, 1306 (2002) — the original 3C assay.
- Imakaev et al., *Nat. Methods* 9, 999 (2012) — iterative correction (ICE).
- Sanborn et al., *PNAS* 112, E6456 (2015) — loop extrusion explains
  TAD/loop structure (background for cohesin loop modelling).
- Cattoni et al., *Nat. Commun.* 8, 1753 (2017)
  — single-cell absolute contact-probability measurements.
- Abdennur & Mirny, *Bioinformatics* 36, 311 (2020)
  — the cooler / mcool format and toolchain.

**Yeast polymer-model parameters (packing, geometry)**
- Tjong et al., *Genome Res.* 22, 1295 (2012)
  — tethering and volume exclusion determine yeast genome organisation.
- Wong et al., *Curr. Biol.* 22, 1881 (2012)
  — predictive computational model of the 3D interphase yeast nucleus.
- Wang et al., *J. Cell Sci.* 129, 4480 (2016)
  — high-resolution measurement of budding-yeast nuclear shape.
- Arbona et al., *Genome Biol.* 18, 81 (2017)
  — Bayesian inference of yeast chromatin physical properties.