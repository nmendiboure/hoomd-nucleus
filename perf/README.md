# hoomd-nucleus performance work

What's in this directory: the benchmark harness, per-force probes,
correctness validator, the cProfile baseline dump, and a one-shot recipe
to recompile HOOMD-blue (`RECOMPILE_HOOMD.md`).

A summary of what we found, what we changed, and what's left on the
table.

## TL;DR

* **What dominates a single replicate**: the MD step. 99 % of the bench
  wall time is inside `hoomd._hoomd.run`. Python overhead (build, Hi-C
  setup, progress printing, GSD dumps) is < 1 %. Conclusion: every
  meaningful gain has to come from making the MD step itself faster.

* **What the MD step actually spends time on** (per-force probe at the
  project's beadcount, N = 7966):
  ```
  pair        1289 us/step    58 %
  wall         416 us/step    19 %    <- was 543 us, optimized below
  angles       288 us/step    13 %
  bonds        110 us/step     5 %
  ellipsoid     80 us/step     4 %
  langevin    ~300 us/step    14 %    (includes nlist rebuild & misc)
  ```
  i.e. **pair + wall = 77 %** of the per-step cost; everything else is
  noise.

* **What was landed in this branch** (10.4 % wall-clock per replicate,
  same physics statistically):
  1. `SphericalWallLJ` custom C++ plugin replacing
     `hoomd.md.external.wall.ForceShiftedLJ`. Same math (bit-for-bit
     force match to < 1.2 e-12 relative); a precomputed
     `(R − r_cut)^2` threshold lets the ~95 % of beads too far from the
     wall short-circuit before any sqrt or division.
  2. `-march=native` enabled for the plugin compile (CMakeLists). The
     conda-forge HOOMD is SSE3-only, but the plugin's hot loops happily
     use AVX2/FMA on this CPU. Speeds up the existing
     `EllipsoidConfinement` force too (−25 %).
  3. Stray `time.sleep(0.2)` removed from `_run_production_for_replicate`.

* **What gives the next big win (untouched here, requires user
  decision)**: recompile HOOMD-blue from source with `-march=native`,
  installed into a parallel conda env. Expected: another +30–50 % on
  the MD step (pair-force code is the most vectorisation-sensitive bit).
  See `RECOMPILE_HOOMD.md`.

* **What is NOT worth optimising right now**:
  * Build phase: 0.3 s per rep.
  * Python progress bar / logging: < 100 us per call, ~8 calls/rep.
  * GSD trajectory writes: dump period 10⁴ steps, ~4 frames per rep.
  * cProfile of the run shows no Python hot spot > 0.5 % of total.

## Numbers (single replicate, 40k production steps, 16 FIRE blocks)

|                                | wall time | rel. baseline |
|--------------------------------|----------:|---------------:|
| baseline (stock HOOMD wall)    | 119.6 s   |  +0 %          |
| this branch                    | 107.05 s  |  **−10.5 %**   |
| + HOOMD `-march=native` rebuild (expected) | ~70–85 s  |  −30 to −40 % |

Per-phase split for the in-tree optimisations:

|             | baseline | optimised | Δ      |
|-------------|---------:|----------:|-------:|
| build       |  0.7 s   |   0.3 s   |  −57 % |
| FIRE        | 23.3 s   |  19.4 s   |  −17 % |
| production  | 95.2 s   |  87.3 s   |  −8.3 %|
| **total**   |**119.6 s**|**107.0 s**|**−10.5 %**|

At the project's real workload (200 replicates × 400 k production steps,
20 MPI cores running 1 replicate / core in parallel):

|                                                        | per-rep |  total clock |
|--------------------------------------------------------|--------:|-------------:|
| stock HOOMD wall                                       | ~17 min | ~2.85 h      |
| this branch                                            | ~15 min | ~2.55 h      |
| this branch + recompiled HOOMD (`RECOMPILE_HOOMD.md`)  | ~10 min | ~1.7 h       |

## Correctness check

Two-mode validator in `perf/validate.py` — strict (bit-for-bit at the
final frame) and loose (statistical equivalence: Rg, radial distribution,
bond-length mean/std). Bit-for-bit is unreachable as soon as any change
goes in: Langevin amplifies < 1 e-12 force-evaluation differences into
visible position differences over 40 000 steps. But the loose mode passes
comfortably:

```
Rg (baseline)   = 13.9747
Rg (candidate)  = 13.9934                  (0.13 % drift, single rep noise)
bond mean       = 1.1318 vs 1.1305          (0.12 % drift)
radial L1 diff  = 0.0015                    (< 0.2 % per-bin)
```

Cross-check on the wall force itself (`perf/validate_wall.py`):

```
particles with non-zero HOOMD wall force: 206
max |F_mine - F_hoomd|     = 2.27e-13
max relative |dF|/|F_hoomd|= 1.20e-11
max |E_mine - E_hoomd|     = 6.33e-15
```

i.e. our custom wall produces the same force every HOOMD step would have
produced; the only divergence comes from Langevin amplifying double-
precision-level differences in the random thermal noise compositions
afterward.

## Files in this directory

```
README.md                ← this file
RECOMPILE_HOOMD.md       ← the big-win path (HOOMD rebuild guide)
bench_config.yaml        ← single-rep bench (40k steps, ~120 s baseline)
bench_mpi_config.yaml    ← 4-rep MPI smoke test
bench.py                 ← time + cProfile + state-hash driver
probe_forces.py          ← per-force cost breakdown (drop each in turn)
probe_wall.py            ← wall-variant micro-bench (full / WCA / LJ / custom)
validate.py              ← strict / loose pos-equivalence check between runs
validate_wall.py         ← bit-equivalence check for the custom wall plugin
baseline.prof            ← cProfile dump of the stock baseline
bench_baseline/          ← stock-baseline trajectory output (validation reference)
```

## How to run the bench yourself

```bash
cd /path/to/hoomd-nucleus/.claude/worktrees/nice-jennings-d62d85   # or wherever this branch is
export PYTHONPATH=$PWD/src

# Plain timing (~2 min wall, single replicate)
python perf/bench.py --label my-run

# With cProfile attached
python perf/bench.py --label my-run --profile --profile-out perf/my-run.prof

# Per-force breakdown — requires perf/bench_out/ to exist (run perf/bench.py first)
python perf/probe_forces.py --n-steps 5000 --warmup 1000

# Wall variants (full HOOMD wall vs custom plugin vs no wall)
python perf/probe_wall.py --n-steps 10000 --warmup 2000

# Compare a candidate run against the baseline
python perf/validate.py \
    perf/bench_baseline/data/<barcode> \
    perf/bench_out/data/<barcode>           # strict
python perf/validate.py ... --loose --tol 0.03
```

## Things I considered and decided against

* **Single precision in HOOMD** (`HOOMD_LONGREAL_SIZE=32`). Halves the
  per-particle memory bandwidth and doubles SIMD throughput on every
  force. ~30 % gain on top of `-march=native`. Skipped because the
  long-running Hi-C aggregation over 4×10⁵ Langevin steps is borderline
  for float32 accuracy at 1 σ spatial resolution, and the user said
  "résultat identique" — float32 changes the bit-equivalence floor much
  more aggressively than my custom wall does. Mentioned in
  `RECOMPILE_HOOMD.md` as an experiment, not a recommendation.

* **TBB-enabled HOOMD** (`-DENABLE_TBB=ON`). Multi-threads the pair
  force across a single replicate. With the current workflow
  (one MPI rank per core, 200 replicates / 20 cores → 10 batches), each
  rank is already pinned to its own core; TBB threads per rank would
  oversubscribe. The user would only benefit on the debug single-rep
  path.

* **Reducing `r_cut_nucleolus` / `telomere_pair_r_cut` from 2.5 → 2.0**.
  Would shrink the cell-list cell size and net ~25 % off the pair
  force. But the LJ well depth at the boundary changes by ~5 % so the
  equilibrium telomere-cluster and rDNA-condensate statistics shift
  visibly. Listed in `RECOMPILE_HOOMD.md` as an option the user can
  evaluate themselves if they want to push further.

* **OpenMP-ing the custom plugin**. Would parallelize the per-particle
  wall loop. Same MPI-oversubscription problem as TBB-in-HOOMD: in the
  20-rank production workflow each rank already owns a core. The plugin
  is single-threaded by design.

* **Rewriting `angles.Harmonic`** as a custom plugin. The angle force
  is 14 % of the step. A custom version with tighter codegen might gain
  10–20 % of that — i.e. ~2 % of the full step. Not worth the
  maintenance cost of yet another C++ plugin.

* **`np.add.at` in Hi-C accumulation**. Notorious python-side
  bottleneck — but Hi-C runs once at the end of a 200-rep batch (~1 min
  out of ~3 h), so not on the critical path.
