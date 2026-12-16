# Phase 3 — Boundary pressure and density reconstruction

**Keep Phase 2 continuity density as the reference for moving free-slip flows.**
Dynamic dummy masses and direct reflected summation remove most of the initial
WCSPH summation-density bias. Neither matches the moving accuracy or pressure
drift of continuity density. Both remain experimental.

[Frozen force and replays](force.csv) · [Force balance](balance.csv) · [Reconstruction stages](layers.csv) ·
[Moving flows](moving.csv) · [Refinement orders](orders.csv) ·
[Wall-load controls](columns.csv) · [Performance](performance.csv)

The [Marrone follow-up](extrapolation_study.md) compares Adami, the direct affine
fit and mirrored-point pressure interpolation on shared pressure samples and
in the moving vortex.

## Compared methods

All six WCSPH vortex cases use Wendland C6 with `h/Δx=2.5`, fluid-only gradient
correction, reflected viscosity, Sun shifting, `c=10`, `ν=0.01`, and five dummy
layers. The summation variants use Shepard normalization. The continuity case
uses reflected compression and standard Molteni–Colagrossi density diffusion.

| Variant | Density stencil | Pressure extrapolation |
| --- | --- | --- |
| `fixed` | Original fluid and fixed dummy masses | Adami weighted average |
| `dynamic` | Stage-local dynamic dummy masses | Adami weighted average |
| `affine` | Original fluid and fixed dummy masses | Affine fit with Adami fallback |
| `mirrored` | Real plus reflected fluid masses and raw fluid volumes | Adami weighted average |
| `mirrored_affine` | Real plus reflected fluid stencil | Affine fit with Adami fallback |
| `continuity` | Phase 2 reflected density rate | Adami weighted average |

`AdamiPressureExtrapolation(reconstruction_order=1)` fits the pressure samples
after adding `ρ_b (g − a_wall) ⋅ (x_wall − x_b)`. The fit uses centered,
dimensionless offsets and is evaluated at the dummy. It falls back to the
Adami average if the weighted covariance is singular or ill-conditioned, the
squared RMS weight amplification exceeds 64, or the fitted pressure has no
positive inverse density for a built-in EOS. If the average also fails the
EOS check, the dummy uses its initial density and EOS pressure. This applies
in both the provisional and final wall-density passes where present.

`PlanarFreeSlip(...; reflect_summation=true)` uses the same real-plus-image
stencil in the density numerator and Shepard denominator. Each image inherits
its real particle's mass and raw density; it does not read a provisional dummy
density. The test with and without Shepard matches the fully periodic density
on the regular symmetric lattice. Pressure reconstruction, momentum and
gradient moments for momentum still use the fixed dummies. See the
[boundary API](../../../docs/src/systems/boundary.md#experimental-density-and-pressure-reconstruction).

## Initial force and its inputs

Relative L2 error in the pressure acceleration (normalization uses the
incompressible reference `−∇p/ρ₀`):

| Method | Wall, 32² | Wall, 64² | Wall, 128² | Wall, 256² | Fixed strip, 256² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 32.09% | 34.33% | 71.33% | 148.78% | 42.43% |
| Dynamic | 23.39% | 7.05% | 2.45% | 1.89% | 0.74% |
| Affine | 34.26% | 49.79% | 115.11% | 245.23% | 69.92% |
| Mirrored | 22.32% | 6.54% | 2.86% | 4.17% | 1.30% |
| Mirrored + affine | 22.08% | 7.10% | 2.95% | 3.69% | 1.17% |
| Continuity | 8.67% | 3.04% | 2.36% | 4.12% | 1.21% |

At 128², the first-fluid-row raw density RMS fell from `9.36e-4` with fixed
masses to `3.23e-5` with dynamic masses and `2.36e-5` with reflected summation.
First-order pressure extrapolation alone leaves the raw sum unchanged and
increases the first dummy row's pressure RMS from `0.0606` to `0.126`. It
extrapolates the pressure bias already in the fluid and also alters provisional
volumes in the Shepard pass. The [stage data](layers.csv) include separate
records for the first five fluid rows and all dummy layers. An empty provisional
or Shepard field means that pass is unused.

The 256² **exact-both-pressure** replay, at unchanged reconstructed volumes
and gradient matrices, gives 3.64% (fixed), **0.40% (dynamic)**, 4.04% (mirrored)
and 4.04% (continuity) in the wall band. This residual explains why the mirrored
and continuity native errors rise on the last refinement even with accurate
pressure inputs. The individual pressure substitutions can also remove error
cancellation: supplying only exact fluid pressure to the dynamic case increases
its error from 1.89% to 7.01%. The two exact-pressure substitutions together
do not remove all discretization errors. With the production pressures, net
internal force and net tangential wall force were below `3.4e-16` and `2.6e-18`
of the summed magnitude of the reference force across the 24 frozen cases.

## Moving vortex

Errors use the analytical fields at current positions, a single pressure-gauge
offset over all fluid, and mass-weighted norms. The pressure drift is the change
of that offset between `t=0` and `t=0.1`, before subtraction. Normal error uses
the wall-region vector velocity norm, and velocity RMS is the trapezoidal
time-RMS of the whole-fluid relative L2 error.

| 128² case | Velocity RMS | Peak normal error | Peak wall pressure error | Pressure drift |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0.434% | 2.846% | 37.74% | +0.0460 |
| Dynamic | 0.370% | 2.625% | 27.00% | +0.0436 |
| Affine | 0.462% | 2.808% | 32.49% | +0.0469 |
| Mirrored | 0.424% | 2.837% | 15.28% | +0.0346 |
| Mirrored + affine | 0.428% | 2.855% | 13.42% | +0.0346 |
| Continuity | **0.103%** | **0.072%** | **2.79%** | **+0.00005** |

The lower pressure errors of the mirrored candidates persist in the fixed wall
strip, but both peak pressure and peak normal error increase from 64² to 128².
The affine fit on the original density sum also gives a nonmonotone moving
pressure error. Timestep checks passed for all 42 method/metric pairs on 64²
and 128²; the changes with timestep are too small to explain those trends.
The perturbed 48²
stress run (`±0.1Δx`, seed 1234) through `t=0.3` is more discriminating: the two
mirrored variants reached about **275%** relative peak wall-pressure error,
compared with **9.89%** for continuity. The large relative numbers use the
decaying pressure norm; the offset drift is reported separately. Check the
[moving table](moving.csv) for sampled volume bounds, clearance and drift.
All 36 vortex trajectories reached their end times. The smallest sampled
density was `0.9722`, and the minimum clearance was `0.226Δx` rounded to
three decimal places. The 24 moving column runs also kept positive clearance.

## Hydrostatic and accelerating walls

The column controls use stationary walls under gravity or both walls translating
with constant normal acceleration. The exact pressure satisfies
`dp/dy = ρ(g − a_wall)` in the translated column: linear for EDAC with constant
density, exponential for the WCSPH linear Cole EOS. The columns use continuity
density, no shifting, and no numerical diffusion. Reflected summation is not
used for these non-even density extensions. An extra static affine-pressure
probe excludes periodic seams and tests the fit independently of hydrostatics.

At 64² the accepted affine fits reproduce the manufactured pressure to within
`1.5e-14` RMS. Only one of the four supported layers per face passes the
extrapolation safeguard in this setup. Both Adami and the affine version
reproduce the initial EDAC hydrostatic and accelerating pressure to roundoff on
supported particles. In the moving WCSPH accelerating column the peak fluid
pressure RMS falls from `3.60e-3` to `2.23e-3` with the affine option. The
column RMS is absolute and uses one whole-fluid gauge offset. That benefit is
specific to this smooth pressure and cannot be inferred for biased summation
density or arbitrary wall motion.

## Runtime and decision

| Variant | Median at 32² | Median at 64² |
| --- | ---: | ---: |
| Fixed | 3.25 s | 25.12 s |
| Dynamic | 3.47 s | 26.94 s |
| Affine | 3.37 s | 26.68 s |
| Mirrored | 3.11 s | 25.63 s |
| Mirrored + affine | 3.12 s | 24.98 s |
| Continuity | **2.46 s** | **17.98 s** |

Only continuity at 64² met both original targets (≤5% frozen wall-force error
and ≤2% peak wall-normal error) among the timed cases. Its errors were 3.04%
and 0.178%, with 6.16% peak wall-pressure error. All 60 timing repetitions
reproduced their paired accuracy and clearance. Timings are same-grid,
serial measurements, not an extrapolation to untested grids.

Retain dynamic mass for the frozen summation study and the two new controls
for attribution and further validation. The moving vortex evidence does not
justify changing the reference configuration. The gap between good frozen
forces and moving pressure drift is now a useful error-budget case for Phase 4.

Verification: 28 focused reconstruction assertions, 140 manufactured operator
assertions, 63 boundary-density prediction assertions, and 333 existing dummy
particle assertions passed. All 192 original reference fields reproduced at
their archived precision.

## Reproduce

Use the [study environment](../README.md#run-the-order-and-cost-study) with this
checkout developed (Julia 1.11.9, PointNeighbors 0.6.9). Measure timings after
the parallel accuracy runs end. Only integration is timed, from fresh initial
states after compilation, with five shuffled blocks at 32² and 64² on one CPU
core. Use a fresh output directory:

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase3
root=out/phase3_reproduce
mkdir -p "$root"
julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_stages.csv" frozen all 32 64 128 256
julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_column.csv" column all 32 64 128
for mode in fixed dynamic affine mirrored mirrored_affine continuity; do
    julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_moving_$mode.csv" moving "$mode" 32 64 128
    julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_tight_$mode.csv" tight "$mode" 64 128
    julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_stress_$mode.csv" stress "$mode" 48
done
flock -n "$root/timing.lock" taskset -c 1 julia --startup-file=no -t1 "$d/run.jl" "$root/phase3_serial.csv" timing all 32 64
python3 "$d/analyze.py" --source "$root" --output "$root/report" --plots
julia --startup-file=no -t1 --check-bounds=yes test/validation/slip_wall_phase3.jl
```

`analyze.py --plots` regenerates the figures from the saved tables. See
`orders.csv` for each signed adjacent-grid order and the timestep checks:
half cap and 10× tighter tolerances, a greater accepted step count, and
change less than both 5% of the error and 10% of the last refinement difference.
