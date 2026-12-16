# Study plan: consistency order and cost at free-slip walls

Use [PR #1420](https://github.com/trixi-framework/TrixiParticles.jl/pull/1420)
at `43419def5` (solver base `drafty_draft` at `c891aabea`). The decision is which
solver, density formulation and gradient choice gives the required wall accuracy
at the lowest cost. Measure three things: what the spatial operators reproduce on
a fixed cloud, how the moving vortex converges, and what it costs to reach `t=0.1`.

The [implementation and run instructions](README.md#run-the-order-and-cost-study)
include the extended accuracy, timing and control protocols and offline analysis.

The [24 reference runs](validation_reference.csv) give a reason to do all three.
From `32²` to `64²`, WCSPH summation with gradient correction has an observed
initial force order of **−0.10 at the wall** (32.1% → 34.3% error) and **1.87
in the interior** (22.0% → 6.03%). For EDAC summation with the same gradient
choice, the wall-force order is **1.64**, but the peak wall-normal velocity order
is only **0.50**. These are single refinement intervals; the CSV contains no timings.

## 1. Reproduce the baseline and extend it by one doubling

Run all eight methods at **`N = 16, 32, 64, 128`** particles per axis, `Δx=1/N`:
32 distinct wall cases. Each case includes one frozen RHS evaluation and one moving
solve. Pair gradient off/on within each row; the wall inherits the fluid gradient.

| Solver | Density | Pressure and density treatment in the PR |
| --- | --- | --- |
| WCSPH | Summation | Initialize `ρ=1+p/c²` and `m=ρΔx²` from the linear Cole EOS; sum density, apply Shepard, then evaluate the EOS. |
| WCSPH | Continuity | Same EOS initialization; evolve density with Molteni–Colagrossi diffusion (`δ=0.1`). |
| EDAC | Summation | Initialize analytical pressure and unit density; Shepard-correct the summed density. |
| EDAC | Continuity | Initialize analytical pressure and unit density; evolve both. |

“Off” means `gradient_correction=nothing`, “on” means `GradientCorrection()`.
Summation with the gradient off still uses Shepard. Use identical cell-centered
coordinates at each `N` and retain each method's prescribed masses. Keep the
[PR setup](slip_wall_vortex.jl): unit square periodic in `x`, five dummy layers per
wall, Adami pressure extrapolation, zero wall viscosity, Wendland C6 at `h=2.5Δx`,
inter-particle averaged pressure, `U=ρ₀=1`, `ν=0.01` (`Re=100`), `c=10`. Both EDAC
rows use `α=0.5` and average pressure reduction. The moving runs use Adami fluid
viscosity and standard integrated Sun shifting. Keep the 11 common sample times
`0, 0.01, …, 0.1`.

**Runnable now.** Start a one-thread Julia session with this checkout developed,
`CSV` and `OrdinaryDiffEqLowStorageRK` in the active environment. Match Julia
1.11.9 and PointNeighbors 0.6.9 for reference reproduction. Use fresh output paths:

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "slip_wall_2d")
runner = joinpath(dir, "validation_slip_wall_2d.jl")
root = joinpath("out", "slip_wall_study", "43419def5")
trixi_include(@__MODULE__, runner; resolutions=(16, 32, 64),
              output_directory=joinpath(root, "reproduce"))
# After checking the reference rows:
trixi_include(@__MODULE__, runner; resolutions=(128,), error_bounds=nothing,
              output_directory=joinpath(root, "refine128"))
```

Join `summary.csv` to the reference by `(n, solver, density_mode, gradient)`.
Require all 24 keys and compare all eight reference metrics at their printed
precision (record any discrepancy and environment difference). Check that every
history reaches the final time, both regions are populated and their counts sum to
`N²`. The fine-grid call skips only the coarse numerical ceilings; keep the solve,
finiteness and sampled wall-clearance checks. Treat the ceilings as regression
checks, not convergence criteria.

## 2. Measure consistency before interpreting the moving solution

The [study measurements](study_measurements.jl) extend the PR norms with the
following operator probes and spatial masks. The [campaign driver](study.jl)
controls setup, integration, timing and recording of outcomes.

1. **Local spatial operators.** On each frozen lattice use the production neighbor
   lists, particle volumes `V_b=m_b/ρ_b`, and both fluid and dummy samples. Measure
   the partition error `ΣV_b W_ab − 1`, the gradient of a constant `ΣV_b ∇W_ab`, and
   the first-moment defect `ΣV_b (x_b−x_a) ⊗ ∇W_ab − I` with the configured gradient.
   Use minimum-image offsets in `x` for local affine tests. Differentiate the smooth
   vortex pressure with `ΣV_b(p_b−p_a)∇W_ab` and exact, evenly reflected dummy values.
   Report regional RMS and maximum defects, neighbor counts and matrix fallbacks.
   Test whether gradient correction reproduces affine fields to roundoff on accepted
   full-rank stencils, and whether smooth-field errors decay as `h²` on symmetric
   stencils or `h` on asymmetric ones. Test the pair pressure force independently.
2. **Assembled pressure force at `t=0`.** Use the PR's separate zero-velocity,
   zero-viscosity, no-shift problem and production `kick!`, including density
   updates and wall extrapolation. Compare with `−∇p/ρ₀ = π(sin(4πx), sin(4πy))`.
   Record wall, interior and whole-fluid relative L2 errors. For WCSPH also compare
   against `−∇p/ρ(x)` using the *prescribed* EOS density to quantify the reference
   difference. Apply a nonzero constant pressure as a second test (EOS-consistent
   initialization for WCSPH); report absolute RMS acceleration because the exact
   force is zero. EDAC's pressure reduction can remove a constant before differentiation.
3. **Moving vortex.** Compare physical velocity and pressure with the
   [analytical solution](README.md#reference-and-setup) at the **current** fluid
   particle positions. Use the PR's mass-weighted relative L2 norms. Normalize both
   wall velocity components by the regional **vector** velocity norm; remove one
   mass-weighted pressure offset over the **whole fluid** before evaluating regional
   errors. Record normal and tangential wall velocity, interior vector velocity,
   wall and interior pressure, and whole-fluid errors. Report values at `t=0.05, 0.1`,
   time-RMS (square root of the trapezoidal time average of squared error), and
   maxima over the 11 samples. Retain `min_clearance_dx` and the time of each peak.

Keep the PR wall mask `d=min(y,1−y) < 2h` and its complement at each sample.
Also report a **fixed physical strip** `d < 1/8` and fixed core `d ≥ 3/8`, with
counts and masses. The PR band follows the kernel support and shrinks on refinement;
the fixed masks compare the same part of the channel. Report the first five fluid
rows separately at `t=0` to see whether one row dominates the wall norm.

**Diagnose the WCSPH summation result first.** At `N=32,64,128`, save the prescribed,
raw-summed and Shepard-corrected fluid densities, the resulting EOS pressure and the
extrapolated dummy pressure by wall distance. For this EOS, `Δp=c²Δρ`, so a small
density bias can produce a large force error. On the same frozen state replay the
production pressure-pair calculation with (a) exact fluid pressure, (b) exact
reflected dummy pressure, then (c) both; hold volumes and gradients fixed. Check that
replay with the original inputs recovers `measure_force` first. Compare with WCSPH
continuity and EDAC summation on the same grids. Recovery in (a) implicates the
density/EOS input; recovery in (b) implicates the dummy pressure input, which can
itself inherit fluid pressure error. A residual in (c) directs attention to volumes,
gradients and the boundary pair force. If density dominates, repeat the frozen
summation test with Shepard off at the same gradient setting. Keep these diagnostic
variants out of the eight-method comparison.

## 3. Estimate orders and check what limits them

For each fixed method, region, observable and time statistic, tabulate the error
`E_N` and **every** adjacent order `p = log(E_N/E_M) / log(M/N)` for `M>N`. Plot
error against `Δx` on log–log axes with first- and second-order guides. Fit
`log E = a + p log Δx` on `32,64,128` and show those two pairwise slopes alongside
the fit. Use a single rate to summarize decay only when both slopes are positive,
agree within 0.3, and the time check below passes for a moving metric. Otherwise
report the interval rates and the observed plateau, growth or unresolved trend.
Mark exact/roundoff-sized errors and failed or missing runs explicitly; do not fit
them. If a rate remains ambiguous, prioritize `256²` frozen probes for all eight
methods, then a `256²` moving run of the affected method and its matched comparator.

- **Time discretization:** repeat all eight moving cases at `64²,128²` with
  `RDPK3SpFSAL49`, halving the PR cap `dtmax=min(h/(4(c+1)), h²/(8ν))` and
  tightening `abstol=1e-8, reltol=1e-4` tenfold. Verify actual steps shrink;
  compare at the same times. To report a coupled spatial rate, require the temporal
  change in each error to be below both 5% of that error and 10% of `|E₆₄−E₁₂₈|`.
  Otherwise refine time again or mark the rate unresolved. If a peak drives the
  ranking, repeat with twice the sampling frequency and report its sensitivity.
- **Particle quadrature:** fixed `h/Δx` keeps roughly the same neighbor count; it
  measures production refinement. Run a second **frozen** sequence at
  `N=32,64,128,256` with `h/Δx=2.5(N/32)^(1/4)`, so both `h` and `Δx/h` decrease.
  Set wall layers to `ceil(2h/Δx)` and extend the padded search box accordingly.
  Record actual neighbors and slopes against both `Δx` and `h`. A plateau that
  disappears here points to sampling at fixed neighbor count.
- **Finite sound speed:** the vortex reference is incompressible. If coupled errors
  level off after the time check, repeat the affected pair at `N=32,64,128` with
  `c=20` versus `10`, recomputing EOS densities/masses and the step cap. Record
  `αhc/8` (EDAC) and `δhc` (WCSPH continuity); repeat with `αc` or `δc` held fixed
  at each `N` to distinguish a Mach effect from changed diffusion. Keep these
  curves separate from the primary fit.
- **Layout sensitivity:** before generalizing a lattice rate, repeat frozen probes
  on the three finest core grids with bounded jitter (each coordinate within
  `±0.1Δx`, wrap `x`, leave dummies fixed). Use seeds `1234, 5678, 9012` and
  identical coordinates across methods per grid/seed. Report per-seed slopes and
  their range. Repeat moving cases for a method pair if disorder changes its ranking.

## 4. Use additional cases to test the explanation

1. **Matched fully periodic vortex (first control):** run all eight methods at
   `32²,64²,128²` (24 cases). Use the wall driver's analytical orientation, masses,
   shifting, corrections and time controls; remove the dummies and wrap `y` on the
   unit square. Keep virtual wall bands at the same `y` locations. This isolates
   replacing a periodic continuation with a wall closure. The existing
   [periodic TGV driver](../taylor_green_vortex_2d/validation_taylor_green_vortex_2d.jl)
   is a template; its default kernel, layout and L1 diagnostics differ. The periodic
   manufactured probes in [#1286](https://github.com/trixi-framework/TrixiParticles.jl/pull/1286)
   are also reusable after matching `h/Δx` and the operators.
2. **No-slip Stokes decay (independent viscous check):** if a method's frozen force
   improves but moving wall velocity does not, use the sibling
   [#1421 case](https://github.com/trixi-framework/TrixiParticles.jl/tree/e8329175547ed560eadbdbd5985ae388cf9bfd47/validation/no_slip_2d).
   Here `uₓ=exp(−νπ²t) sin(πy)` and `p=0`. With its `ν=0.1`, compare velocity
   decay and initial total tangential drag against `−2νπ` per unit periodic length;
   turning off wall viscosity is a zero-drag control. Use its eight methods and
   extend `16²,32²,64²` to `128²`. This tests wall shear without a varying pressure.
3. If the intended application has an open surface or a moving solid, follow with
   [#1422](https://github.com/trixi-framework/TrixiParticles.jl/pull/1422) (hydrostatic
   surface pressure and wave crest) or [#1423](https://github.com/trixi-framework/TrixiParticles.jl/pull/1423)
   (plate load balance and deflection). These and #1421 are sibling validations on
   the same solver base; record their runner revisions and use their own reference
   quantities. The first two controls above answer the wall question more directly.

## 5. Benchmark cost and make the comparison

- Time all 32 primary moving configurations on the same idle CPU, `SerialBackend()`,
  one Julia/BLAS thread, Float64, identical Julia flags, step controller, `tstops`,
  saving policy and `UpdateCallback()`. Record CPU, OS, Julia/package manifest,
  solver and driver SHAs. Warm each specialization, then run **five timed repetitions**
  per cell (160 samples), rebuilding identical initial state and caches for each.
  Interleave methods in randomized blocks at each `N`; publish raw times, medians
  and interquartile ranges. Use the `32²,64²` pilot timings and step counts to
  budget the fine-grid runs.
- Time `problem` setup and the moving `solve` separately. The solve includes real
  neighbor updates, correction assembly and callbacks; keep compilation, the frozen
  probe, `measure_flow`, CSV/VTK I/O and plotting outside that timer. Record accepted
  and rejected steps, RHS evaluations, allocated bytes, peak memory and GC time. In
  a separate profiling pass at `64²,128²`, measure warmed `kick!`/`drift!` on a
  moving state with the production search; break down neighbor update, density/wall
  reconstruction, gradient assembly and interaction time. Report solve seconds per
  simulated time unit and RHS time per fluid particle with fluid/dummy counts.
- Plot **error vs median solve seconds** as well as error vs `Δx`. At each `N`
  report paired gradient-on/off time and error ratios. For a concrete joint target,
  find the cheapest *measured* grid of each method with **initial wall-force error
  ≤5% and peak wall-normal velocity error ≤2%**, successful integration and
  nonnegative sampled clearance. Show pressure error at that grid. Label unmet
  targets explicitly; retain the full error–cost curves for other tolerances.

**Deliverable:** use a fresh output directory per protocol and seed; the PR history
filenames alone do not distinguish these. Archive one configuration/outcome row per
planned case (including failures, retcode and last time), histories, raw timing
repetitions, environment and analysis script. Produce a wall/interior order table,
a wall-distance plot for the pressure replay, and the cost-at-target table. Keep
the large sweeps offline; use the [reduced regression](../../test/validation/validation.jl)
and the 24-row reference comparison as reproducibility checks.
