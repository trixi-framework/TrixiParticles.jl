# Vortex between two free-slip walls

This is the slip-wall case in the [correction study roadmap](https://github.com/trixi-framework/TrixiParticles.jl/blob/9f76c3367e0dfb37a1090e4791f0b4472787d3e5/validation/corrections/README.md#L3-L5): periodic conditions → slip walls → no-slip walls → fluid–structure interaction.

## Case index and automated subset

The run scripts and their analysis live in this checkout. Archived CSVs give
the measured reference results; plotting scripts regenerate the reports. Run
the extended matrices on demand using the commands in each case's README.

| Case family | Runners and reproduction commands |
| --- | --- |
| Planar vortex, periodic control, independent wall corrections | [Run and plot](#run-and-plot), [refinement and cost study](#run-the-order-and-cost-study) |
| Manufactured operators, particle disorder, support and transport controls | [Operator study](investigation/README.md#reproduction), [planar development study](development_results/README.md#reproduce) |
| Reflected density and EDAC pressure rates | [Planar compression](phase2/README.md#reproduce) |
| Dynamic masses, direct reflected summation, affine and Marrone pressure, hydrostatic and accelerating columns | [Reconstruction](phase3/README.md#reproduce), [pressure extrapolation](phase3/extrapolation_study.md#reproduce) |
| Matched Mach, spatial and timestep refinement | [Mach campaign](phase4/README.md#reproduce) |
| Aligned and oblique 2D/3D channels, standing and translating acoustic cavities, disk and annular flow | [Geometry campaign](phase5/README.md#reproduce) |
| Sampled ellipse, mesh curvature and radial pressure | [Sampled normals](phase5/sampled_wall_study.md#reproduce), [curvature](phase5/mesh_curvature_study.md#reproduce), [curved operators](phase5/curved_discretization_study.md#reproduce) |
| Planar Stokes decay, Couette torque, moving-wall work and rigid-body loads | [Wall loads](phase6/README.md#reproduce), [original Stokes matrix](../no_slip_2d/README.md) |
| Hydrostatic free surface, gravity-wave crest, elastic plate | [Free surface and wave](../free_surface_2d/README.md#reproduce), [elastic plate](../hydrostatic_water_column_2d/README.md#reproduce) |
| Profiling, work–accuracy and the snapshot atlas | [Work–accuracy](phase7/README.md#reproduce-the-sweep), [accuracy report](accuracy_report/README.md#data-sources-and-reproduction) |

The [automated subset](../../test/validation/wall_validation_subset.jl) runs eight
coarse continuity-density configurations: reflected planar vortices with EDAC
and WCSPH, and one EDAC case each for acoustic reflection, planar no slip,
curved pressure with viscous images, the sampled ellipse, a free-surface wave,
and rigid-body force balance. It checks quantitative force, velocity, pressure,
drag or interface metrics appropriate to each case. The remaining solvers,
summation controls, refinement ladders, reporting and timing are in the manual
runners. To run just the subset from a validation environment at the repo root:

```bash
OPENBLAS_NUM_THREADS=1 julia --startup-file=no -t2 --check-bounds=yes \
  -e 'include("test/test_util.jl"); include("test/validation/wall_validation_subset.jl")'
```

The test environment also needs the dependencies in `test/Project.toml`. The
standalone case runners use `CSV` and `OrdinaryDiffEqLowStorageRK`; the plate
runners also need `JSON`. Plotting requirements are listed with each runner.

See the [measured study results](study_results/README.md), [protocol](study_plan.md)
and [runner](#run-the-order-and-cost-study) for the four-grid comparison,
pressure replay and cost at matched accuracy.

The [follow-up experiments](investigation/README.md) investigate the role of
gradient correction, boundary support, density reconstruction and transport
errors, and revisit the cost comparison with intermediate grids.

The [Phase 2 results](phase2/README.md) compare independent reflections of the
continuity and EDAC pressure rates, scalar diffusion and Sun shift limiting.
The [Phase 3 results](phase3/README.md) compare fixed and dynamic dummy masses,
affine pressure extrapolation, and direct reflected density summation.
The [Phase 4 study](phase4/README.md) compares Mach-number and spatial refinement
with matched diffusion and particle shifting.
The [Phase 5 tests](phase5/README.md) extend the planar reference to rotated and
translating walls, standing acoustic modes, curved boundaries and 3D.
The [Phase 6 study](phase6/README.md) adds prescribed no-slip images and checks
traction, moving-wall work, and fluid–structure loads.
The [Phase 7 CPU pilot](phase7/README.md) measures serial and threaded RHS costs
on the matched vortex snapshots.

The [accuracy report](accuracy_report/README.md) collects particle flow-field
images and resolution plots with measured slopes and first-order reference lines.
To run the paired EDAC compression configuration from the ordinary driver:

```julia
using TrixiParticles
trixi_include(@__MODULE__, joinpath(validation_dir(), "slip_wall_2d", "validation_slip_wall_2d.jl");
              solvers=(:edac,), density_modes=(:continuity,), resolutions=(32, 64),
              gradients=(:gradient,), wall_gradients=(:none,), reflect_viscosity=true,
              reflect_continuity=true, reflect_edac=true, output_directory="out/edac_images")
```

For WCSPH continuity, use `solvers=(:wcsph,)` and omit `reflect_edac=true`.
Use a different output directory for each combination of switches.

For the new [`PlanarFreeSlip` experiments](development_results/README.md), see
[independent corrections](#independent-fluid-and-wall-corrections). The larger
`run_study.jl` runner accepts `wall_gradient` (one setting per batch),
`wall_depth`, `support_ratio`, `reflect_viscosity` and `dynamic_mass`; select
wall protocols only for the planar controls. Keep the original settings for
the archived reference comparison.

## Reference and setup

The unit square is periodic in `x`, with stationary dummy-particle walls at `y=0,1`.
With `k=2π`, unit reference density and velocity, and `A=exp(-2νk²t)`, the
incompressible Taylor–Green solution in this orientation is

```math
v_x=A\sin(kx)\cos(ky),\qquad v_y=-A\cos(kx)\sin(ky),\qquad
p=\tfrac14 A^2\,[\cos(2kx)+\cos(2ky)].
```

The walls lie on symmetry planes: `v_y=0` and `∂v_x/∂y=0`, but `v_x` and `p` vary
along each wall. The test uses `AdamiPressureExtrapolation()` with `viscosity=nothing`
on the wall (free slip), and Adami viscosity **in the fluid**. Five layers of fixed
dummy particles cover the C6 support `2h=5Δx`. The periodic search box is extended
in `y` so its images do not connect the two walls.

At each resolution all configurations start on the same cell-centered lattice.
The default runner crosses WCSPH/EDAC with continuity/summation density and compares
gradient correction off/on for both fluid and wall. Summation always uses Shepard
density correction; WCSPH continuity uses Molteni–Colagrossi density diffusion.
EDAC starts with the analytical pressure; WCSPH initializes density (and particle
mass) using the inverse linear Cole equation of state. WCSPH summation recomputes
that density before evaluating pressure. All moving cases use integrated Sun shifting,
`ν=0.01`, `c=10`, and `Re=100` by default.

## Measurements

1. **Initial pressure force.** On a separate copy of the initial setup, set the
   velocity, shifting and viscosity to zero. Evaluate the production momentum RHS
   against `−∇p/ρ₀ = π(sin(4πx), sin(4πy))`. This includes the actual wall pressure
   extrapolation and, for WCSPH, the equation of state.
2. **Moving vortex.** Compare physical velocity and pressure with the analytical
   values at the current fluid particle positions. The wall band contains fluid
   particles less than one kernel radius from either wall; all others form the
   interior. Both near-wall velocity components use the analytical **vector** velocity
   norm of that band as denominator, not the small normal velocity alone. Subtract
   one mass-weighted pressure offset for the whole fluid before either regional
   pressure comparison. Errors are mass-weighted relative L2 norms. `min_clearance_dx`
   is the smallest signed fluid-to-wall distance over the saved times in units of `Δx`.

The reference is incompressible: coupled errors include finite-sound-speed and pressure
evolution effects, not just wall or gradient truncation. Wall and interior regions are
recomputed at each time and the wall band's physical width shrinks with refinement.

## Run and plot

From a Julia environment containing the checkout, `OrdinaryDiffEqLowStorageRK`, `CSV`,
and `Plots` (only needed for plotting):

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "slip_wall_2d")
trixi_include(@__MODULE__, joinpath(dir, "validation_slip_wall_2d.jl");
              resolutions=(16, 32, 64), output_directory="out/slip_wall_2d")
trixi_include(@__MODULE__, joinpath(dir, "plot_slip_wall_2d.jl"); save_figures=true)
```

The default run uses `(16, 32)` and saves 11 samples through `t=0.1`. `summary.csv`
records the two initial force errors, peak sampled flow errors, minimum clearance,
and one history filename per case. The plot reads the summary; `save_figures=true`
writes `slip_wall_errors.png`. To plot the [24 reference runs](validation_reference.csv)
without a solve, pass `summary_file=joinpath(dir, "validation_reference.csv")` to the
plot script. Use a fresh `output_directory` for different parameters.

The runner requires successful solves, finite metrics, and no wall crossing at the
sampled times. Across the default configurations the regression ceilings for peak
velocity errors are 0.05 for each near-wall component and 0.06 for the interior.
Peak pressure error ceilings are 1.0 at the wall and 0.95 in the interior; these
are coarse-run regression bounds, not design accuracy targets. Set `error_bounds=nothing`
to omit these numerical ceilings when exploring other parameters.

### Independent fluid and wall corrections

`gradients` selects the fluid correction. The default `wall_gradients=(:inherit,)`
matches it on the wall. Pass explicit choices to cross the two independently.
Each endpoint accepts `:none`, `:gradient`, `:mixed`, `:kernel` or `:blended`
(weight 0.5). The summary and the plot distinguish these pairs.

```julia
trixi_include(@__MODULE__, joinpath(dir, "validation_slip_wall_2d.jl");
              resolutions=(32, 64), density_modes=(:continuity,),
              gradients=(:none, :gradient), wall_gradients=(:none, :gradient),
              wall_depth=:auto, h_over_dx=2.5, reflect_viscosity=true,
              output_directory="out/slip_wall_endpoints")
```

`wall_depth=1` covers one kernel radius on either side. Use `2` to give the
dummy particles that contribute to fluid forces a full correction stencil.
`:auto` selects two radii for corrected dummies and one otherwise. Hold depth
fixed when isolating the effect of a gradient change. `reflect_viscosity=true`
enables the [planar viscous images](../../docs/src/systems/boundary.md#stationary-planar-free-slip)
while retaining Adami pressure extrapolation. For a separate WCSPH summation run
use `solvers=(:wcsph,)`, `density_modes=(:summation,)` and `dynamic_mass=true`
to test the experimental dummy mass predictor. Both planar options default to
`false` for the reference comparison.

## Measured refinement

Near-wall errors with gradient correction on, seed-free lattice, 11 samples through
`t=0.1`. Force is the initial pressure acceleration error; normal velocity is the
maximum sampled component error defined above. Entries give `16² → 32² → 64²` (%).

| Solver / density | Initial wall force | Peak normal velocity near wall |
| --- | ---: | ---: |
| WCSPH / summation | 68.2 → 32.1 → 34.3 | 4.06 → 4.32 → 4.31 |
| WCSPH / continuity | 29.3 → 8.67 → 3.04 | 2.67 → 2.24 → 1.77 |
| EDAC / summation | 29.3 → 8.57 → 2.75 | 2.65 → 2.01 → 1.42 |
| EDAC / continuity | 29.2 → 8.57 → 2.75 | 2.65 → 2.01 → 1.44 |

At `64²`, enabling gradient correction reduced the peak near-wall normal velocity
error from 2.15% to 1.42% for EDAC summation and from 2.27% to 1.77% for WCSPH
continuity. For WCSPH summation it instead rose slightly (4.09% to 4.31%).
WCSPH summation did not improve its wall force between the finest two grids, even
though its interior force error fell from 22.0% to 6.03%. None of the 24 runs
crossed a wall at a sampled time. Measured on the #1293 solver (`c891aabea`),
Julia 1.11.9, PointNeighbors 0.6.9, serial CPU.

## Run the order and cost study

Use a Julia environment with this checkout developed, `OrdinaryDiffEqLowStorageRK`
and `CSV` (reference: Julia 1.11.9, PointNeighbors 0.6.9). Start Julia with
`--startup-file=no --threads=1`. For timings, pin the process to one otherwise idle
CPU core and run just one worker. Start with a short end-to-end check:

```julia
using LinearAlgebra, TrixiParticles
BLAS.set_num_threads(1)
driver = joinpath(validation_dir(), "slip_wall_2d", "run_study.jl")
trixi_include(@__MODULE__, driver; protocols=(:core, :periodic, :benchmark),
              resolutions=(16,), solvers=(:edac,), density_modes=(:summation,),
              gradients=(:gradient,), t_end=0.01, n_intervals=2, repetitions=2,
              output_directory="out/slip_smoke")
```

For the full study, use fresh directories, the full horizon and all eight methods.
Accuracy batches may run independently; finish them before timing. These two calls
include the additional fixed-support `256²` probe, raw summation, and no-slip controls:

```julia
trixi_include(@__MODULE__, driver;
              protocols=(:core, :tight, :periodic, :quadrature, :jitter,
                         :frozen, :no_shepard, :stokes, :profile),
              output_directory="out/slip_accuracy")
trixi_include(@__MODULE__, driver; protocols=(:benchmark,),
              output_directory="out/slip_timings")
```

| Protocol | Default measurement |
| --- | --- |
| `:core` | `16²,32²,64²,128²`, frozen and moving. Wall, interior, fixed strip/core and whole-fluid measures. |
| `:tight`, `:dense` | At `64²,128²`: half step cap and 10× tighter tolerances, or twice the output frequency. |
| `:periodic` | `32²,64²,128²`, same vortex and virtual wall bands, fully periodic continuation instead of dummy walls. |
| `:quadrature`, `:frozen` | Growing neighbor count at `32²,…,256²`, or the standard `h/Δx=2.5` frozen probe at `256²`. |
| `:jitter`, `:jitter_flow` | Matched bounded perturbations at `32²,64²,128²`, three seeds. Frozen probes only, or probes plus moving solves. |
| `:no_shepard` | Summation-only frozen wall test with raw density at `32²,64²,128²`. |
| `:mach`, `:mach_fixed_diffusion` | `c=20` on `32²,64²,128²`, retaining the standard diffusion settings or matching `αc` and `δc` to `c=10`. |
| `:stokes` | Pressure-free, no-slip Stokes decay through `t=0.25` on all four core grids, with a zero-drag control. |
| `:benchmark`, `:profile` | Five warmed solves per core grid/method in randomized blocks; separate warmed mid-trajectory RHS profiles at `64²,128²`. |

Select a subset using `solvers`, `density_modes`, `gradients`, `resolutions` and
`seeds`. For example, `protocols=(:core,), resolutions=(256,)` runs the moving
fine-grid follow-up. Unset `resolutions` uses each protocol's own ladder. Each
batch saves its plan before starting, records failures without dropping the other
cases, and archives the exact driver sources, package environment and solver source
hash. An occupied output directory is rejected.

**Analyze without Julia** (Python 3.11+, `matplotlib` only for `--plots`):

```sh
python3 validation/slip_wall_2d/analyze_study.py out/slip_accuracy out/slip_timings \
  --output out/slip_report --require-reference --plots
```

Pass the disjoint batch directories for one execution environment. Omit
`--require-reference` for a reduced run. `REPORT.md` summarizes coverage and
cost at target; `reference_check.csv` checks each of the 192 published fields
against its printed precision. `orders.csv` retains negative interval orders;
`fits.csv` distinguishes resolved decay, a missing time check, disagreement
between slopes, and roundoff (absolute error floor `1e-12`). `core_frozen` extends
only the frozen series with the fixed-support fine-grid probe. Compare virtual
and real walls in `control_comparisons.csv`, jitter seeds in `seed_spread.csv`,
and viscous wall drag in `stokes_drag.csv`.

`timings.csv` contains the timed repetitions; `performance.csv`, `gradient_ratios.csv`
and `cost_at_target.csv` use warmed moving solves only. The timers exclude setup,
frozen diagnostics, history evaluation and disk output. On Linux, `solve_peak_rss_bytes`
is peak resident memory during the solve when the process can reset its RSS high-water
mark; otherwise the field is empty. `process_peak_rss_bytes` is a process-wide
statistic. `rhs_profiles.csv` links to the production kernel time breakdowns. Raw
regional `history.csv`, `metrics.csv` and wall-distance `layers.csv` remain in the
case directories (Stokes pressure is absolute RMS since its exact pressure is zero).

The focused checks can also be run directly in the validation environment:

```sh
julia --threads=1 --check-bounds=yes --project=/path/to/env test/validation/slip_wall_study.jl
python3 test/validation/test_slip_wall_analysis.py
```
