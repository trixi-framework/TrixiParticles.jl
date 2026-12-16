# Planar free-slip development study

[Measured cases](measurements.csv) ·
[Performance](performance.csv) · [Targets](targets.csv) · [Driver](../development.jl)

The new [wall treatment](../../../src/schemes/boundary/wall_boundary/planar_free_slip.jl)
is opt-in. The [example](../README.md) shows how to select it in the validation
runner. This study uses the unit channel and analytical solution from the original
PR. All moving cases retain Adami pressure extrapolation, Sun shifting, `ν=0.01`
and `c=10`. Wall errors use fluid particles within `2h` of either wall. Strip
errors use a fixed physical distance of `1/8` for comparing different supports.
CSV errors are fractions. Peaks use output every `0.01` through `t=0.1` unless
noted. Velocity RMS is the trapezoidal time RMS of the whole-fluid relative L2
error. Pressure uses one global mass-weighted gauge correction per snapshot.

## 1. Viscous images

For a stationary plane, the image of a fluid particle has the same tangential
velocity and opposite normal velocity. The image is at least as far from the
target as the real neighbor, so the existing fluid search finds every required
image, including the target's own. Each real and reflected acceleration is
evaluated with Adami viscosity. The [operator measurements](operators.csv) use
uniform density, zero pressure and no shift. The analytical accelerations are
`−8π²νv` for the vortex and `−4π²νv` for `v=(cos(2πy),0)`.

| Grid | Baseline vortex error | Reflected vortex error | Reflected shear error |
| --- | ---: | ---: | ---: |
| 32² | 84.64% | 2.039% | 1.026% |
| 64² | 170.13% | 0.515% | 0.258% |
| 128² | 340.91% | 0.129% | 0.065% |
| 256² | 682.18% | 0.032% | 0.016% |

With continuity density, `h/Δx=2.5`, fluid gradient correction on and dummy
correction off, the **moving** `128²` results were:

| Method | Velocity RMS, before → after | Peak wall-normal error | Peak wall pressure error |
| --- | ---: | ---: | ---: |
| EDAC | 0.579 → 0.153% | 1.084 → 0.218% | 17.91 → 4.38% |
| WCSPH | 0.664 → 0.162% | 1.305 → 0.243% | 18.91 → 4.25% |

Observed velocity orders on `32² → 64² → 128²` changed from `0.56, 0.59`
to `1.18, 0.95` (EDAC) and `0.51, 0.56` to `1.17, 0.99` (WCSPH). The
isolated second-order stencil thus gives roughly first-order moving errors
on these grids. Halving the time cap and tightening tolerances tenfold changed
velocity RMS, normal and pressure peak errors by less than `8e-7` relative over
12 repeated cases (`64²,128²`, both solvers, standard/half/scaled diffusion).

## 2. Dynamic dummy masses

The predictor estimates near-wall fluid density from real and mirrored **fluid**
masses at current positions. It extrapolates that density with normalized kernel
weights and multiplies by each dummy's initial hydrodynamic volume. It uses no
analytical vortex data. Normal raw summation, Shepard normalization and Adami
pressure extrapolation then use the updated masses. The initial conditions are
not mutated, and a rejected integration step does not feed the next prediction.

For corrected WCSPH summation the initial wall-force errors changed from
`32.09, 34.33, 71.33, 148.78%` to `23.39, 7.05, 2.45, 1.89%` on `32²` through
`256²`. The last interval is slower than the previous one. In the moving `128²`
case, using both the predictor and viscous images reduced peak pressure error
from 43.67% to 27.00%, and wall-normal error from 3.45% to 2.63%. The predictor
addresses a large initial bias but this moving case still misses the 2% velocity
target. Treat it as experimental.

## 3–4. Wall support and independent corrections

The benchmark crosses fluid and wall corrections independently and includes a
double-depth run. With reflected viscosity the `128²` EDAC wall-force errors were
1.39% (both corrected, five layers), 1.13% (both corrected, ten layers) and
1.13% (fluid only, five layers). Peak normal errors were 0.209%, 0.209% and
0.218%, respectively. WCSPH uses its existing fluid-sided pressure gradient for
Adami walls, so the wall gradient has no effect on these WCSPH results. The
support sweep uses uncorrected dummy gradients, a single radius of layers, and
reflected viscosity. This avoids assembling a second set of correction matrices.

## 5. Joint cost and accuracy comparison

We varied `h/Δx = 1.3, 1.6, 2.0, 2.5`, fluid correction (none, gradient, mixed),
and `N = 32,40,44,48,64,96` in both continuity solvers. Each of the 144 settings
has five warmed moving solves in randomized blocks. The timings are from a single
Julia and BLAS thread on logical CPU 1 of an Intel Core Ultra 9 285 under Linux
(Julia 1.11.9, PointNeighbors 0.6.9, OrdinaryDiffEqLowStorageRK 3.4.0). Setup and
diagnostics are outside the solve timer. All 720 repetitions matched the accuracy
run's velocity and pressure peaks and minimum clearance.

The fastest measured settings for **≤5% initial wall-force error and ≤2% peak
normal-velocity error**, with optional additional peak wall-pressure limits, were:

| Pressure limit | WCSPH continuity, fluid correction | N | h/Δx | Median [Q1, Q3] s | Force | Normal | Pressure |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | Gradient | 40 | 2.0 | 3.47 [3.46, 3.48] | 4.13% | 1.50% | 23.84% |
| 20% | None | 48 | 2.5 | 4.97 [4.93, 4.99] | 4.57% | 1.25% | 19.16% |
| 10% | Gradient | 64 | 2.5 | 16.68 [16.64, 16.71] | 3.04% | 0.53% | 8.48% |

Repeating the two-target selection with the fixed physical strip gives the
same fastest choice. Pressure accuracy is important: for example, at 96²,
uncorrected EDAC with `h/Δx=1.6` reached 1.21% peak wall-normal error but had
101.79% pressure error. These are discrete optima on this machine and benchmark.

## 6. Diffusion and pressure stability

The driver compares standard EDAC pressure (`α=0.5`) or Molteni–Colagrossi
density (`δ=0.1`) diffusion against half, quarter, zero and resolution-scaled
strengths. The scaled option multiplies `α` or `δ` by `min(1,h/(2.5/32))` so
the physical diffusion coefficient decreases quadratically with `h`. At 64²
and 128² it coincides with half and quarter strength respectively. WCSPH also
tests Antuono density diffusion (`δ=0.1`). Only the relevant coefficient is
active for each solver. `transfer` repeats the 64² sweep without viscous images.

The pressure-noise diagnostic subtracts a fluid-only, volume-weighted kernel
average from the local **pressure error**, divides the mass-weighted RMS of the
residual by the analytical pressure RMS, and takes the maximum over samples.
Compare it at matched support. `stress` uses a 48² lattice perturbed by up to
`0.1Δx` per coordinate (seed 1234) and extends the run to `t=0.3`.

| Stress case | EDAC peak wall pressure error | EDAC noise | WCSPH peak wall pressure error | WCSPH noise |
| --- | ---: | ---: | ---: | ---: |
| Standard | 14.92% | 3.83% | 12.66% | 3.25% |
| Half | 18.17% | 4.82% | 16.02% | 4.39% |
| Scaled | 16.80% | 4.45% | 14.63% | 3.95% |
| Off | 47.06% | 23.07% | 48.58% | 23.84% |
| Antuono | — | — | 18.83% | 3.65% |

Keep standard damping for this configuration. Without reflection, reducing
diffusion improved velocity; with reflection, disabling diffusion instead raised
`128²` velocity RMS from 0.153% to 0.177% (EDAC) and 0.162% to 0.180% (WCSPH).
Halving WCSPH damping marginally improved RMS to 0.161%, at higher pressure noise.
These are finite-time checks on one flow, not a general stability guarantee.

## Reproduce

Use the [study environment](../README.md#run-the-order-and-cost-study) with the
current checkout developed. From the repository root, start with a fresh output
directory. Pass the environment via `JULIA_PROJECT` or `--project`.

```sh
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d
mkdir -p out
for s in wcsph edac; do
    for phase in wall diffusion; do
        julia --startup-file=no -t1 "$d/development.jl" "out/slip_dev_${phase}_$s.csv" "$phase" "$s" 32 64 128
    done
    julia --startup-file=no -t1 "$d/development.jl" "out/slip_dev_tight_$s.csv" tight "$s" 64 128
    julia --startup-file=no -t1 "$d/development.jl" "out/slip_dev_stress_$s.csv" stress "$s" 48
    julia --startup-file=no -t1 "$d/development.jl" "out/slip_dev_transfer_$s.csv" transfer "$s" 64
    julia --startup-file=no -t1 "$d/development.jl" "out/slip_dev_support_$s.csv" support "$s" 32 40 44 48 64 96
done
julia --startup-file=no -t1 "$d/development.jl" out/slip_dev_mass_wcsph.csv mass wcsph 32 64 128
julia --startup-file=no -t1 -e 'include("validation/slip_wall_2d/development.jl"); SlipWallDevelopment.operators("out/slip_dev_operators.csv")'
taskset -c 1 julia --startup-file=no -t1 "$d/development.jl" out/slip_dev_timing.csv timing both 32 40 44 48 64 96
python3 "$d/development_results/analyze.py" --source out --plots
```

Use `--plots` alone to draw the figures from the saved tables. The numerical
tests are in `test/validation/planar_free_slip.jl` and can be run separately.
They check agreement with the periodic extension, constant tangential
flow, mass and force recovery after a rejected trial state, and invalid settings.
