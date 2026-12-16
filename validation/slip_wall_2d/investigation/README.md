# Why does gradient correction appear to do so little?

The original wide, regular stencil already approximates the continuity operator
well. Gradient correction matters much more with fewer neighbors or irregular
particles. In the moving vortex the largest effects depend on the observable:
wall-normal velocity benefits more than pressure, and the initial pressure-force
error can actually increase.
[Original experiment](../study_results/README.md) · [Reproduction](#reproduction)

Unless stated otherwise, these tests use the original 2D C6 vortex (unit domain,
`h/Δx=2.5`, `c=10`, `ν=0.01`, five dummy layers, `t=0.1`). A wall band is
`min(y,1−y)<2h`. The periodic comparison uses the corresponding virtual band.
Errors below are mass-weighted relative L2 norms, with the analytical **vector**
velocity in the denominator of the normal-component error. The CSVs store
fractions, not percentages. All tests are in the validation harness.

## 1. Does the continuity equation itself benefit?

Yes. The [manufactured tests](experiments.jl) read the actual density row of
`kick!` for WCSPH and EDAC, with `ContinuityDensity`, unit density, zero pressure,
and neither shifting nor diffusion. For `v=(sin(2πx), ½sin(2πy))` the prescribed
material rate is `Dρ/Dt = −2π(cos(2πx) + ½cos(2πy))`. This gives a nonzero
reference even when the flow is smooth. We also used a constant velocity, an
affine field with divergence 1.5, and the divergence-free vortex. The affine
test excludes stencils touching a wall or periodic seam.

On the regular periodic `128²` grid the uncorrected compression error was
**0.139%**, compared with **0.129%** corrected. The corrected errors on
`32² → 64² → 128²` were `2.046 → 0.515 → 0.129%`. The two solvers agree to
roundoff. Gradient and mixed corrections reduced the worst absolute affine
rate error below `2e-14` across all supports and layouts.

Near a stationary wall the corrected compression error was instead
`16.16 → 14.91 → 14.60%`. The vortex's spurious density-rate RMS at `128²`
was `0.0444` near the wall versus `1.36e-15` in the same periodic band. A
stationary dummy supplies zero velocity rather than a smooth continuation
of the slip field. Correcting moments of the particle coordinates cannot supply
the missing velocity values. See [operators.csv](results/operators.csv).

## 2. Why can a more accurate gradient give a worse conservative force?

With particle volumes and gradient matrices fixed, the pressure force is linear
in pressure. On the zero-mean vortex we can split it into `pₐ A[1]` and the
remainder driven by pressure differences. The [replay](results/pressure.csv)
holds the EDAC reference at the vortex mean while probing a unit field.
Recomputing the mean on the unit field would hide the constant moment. The
remainder is an attribution diagnostic; subtracting it or the bias in a live
simulation would require a separate conservation analysis.

For EDAC continuity at `256²` with both gradients corrected, the **exact-pressure**
error is **1.572%**. The norm of `pₐ A[1]` alone is 1.572% of the reference,
and the error after removing this vector contribution is **0.129%**. Norms do
not add. Net fluid–fluid force divided by the sum of particle force magnitudes
was below `2.1e-15` across all 48 probes. Global cancellation does not guarantee
that the local constant-pressure moment vanishes.

## 3. Where does WCSPH summation density acquire the bias?

The fluid's initial mass uses `ρ(x)Δx²`, where `ρ=1+p/100`. The tank assigns
`Δx²` to each dummy. Thus particles entering the **raw** density sum across a
wall carry a different mass from the even continuation of the fluid. The
[stage replay](results/density.csv) follows raw summation, provisional wall
density, Shepard normalization, EOS, final Adami extrapolation, gradient
assembly and interaction. Its unmodified replay reproduces `kick!`.

| Substitution, corrected summation | First-row density RMS, 128² | Wall-force error, 128² | Wall-force error, 256² |
| --- | ---: | ---: | ---: |
| Original | 6.65e-4 | 71.33% | 148.78% |
| Exact provisional wall density only | 4.17e-4 | 46.33% | 96.77% |
| Reflected dummy mass only after reconstruction | 6.65e-4 | 70.65% | 147.32% |
| Reflected mass only through reconstruction | 2.28e-5 | 3.02% | 4.24% |
| Reflected mass throughout | 2.28e-5 | 2.19% | 0.92% |

The dominant error enters through reconstruction. At `128²` the raw first-row
density RMS falls from `9.36e-4` to `2.36e-5` with reflected masses. The linear
EOS amplifies density errors by 100. In the baseline, the corrected first-row
pressure RMS barely changes (`0.0665 → 0.0643`) while the acceleration RMS nearly
doubles (`1.66 → 3.26`) on the last refinement. A fixed analytical mass extension
uses the known initial solution; it is **not** a general moving-wall prescription.
The remaining controls combine reflected masses with exact predictor or Shepard
volumes, or override the corrected fluid density before recomputing pressure.

## 4. Which correction endpoint matters?

The [pair law](../../../src/schemes/fluid/pressure_acceleration.jl#L198-L230)
can use both endpoint gradients. Its [WCSPH specialization](../../../src/schemes/fluid/pressure_acceleration.jl#L276-L289)
uses only the fluid gradient at these extrapolated walls. In EDAC, dummy
particles contributing to a fluid force can themselves have truncated supports.
Doubling the wall depth gives those contributing dummies full support without
adding neighbors to the fluid stencil.

| Gradient variant | EDAC initial wall force, 256² | EDAC peak normal velocity, 128² | WCSPH peak normal velocity, 128² |
| --- | ---: | ---: | ---: |
| Neither | 0.544% | 1.437% | 1.486% |
| Fluid only | 0.545% | 1.084% | 1.305% |
| Wall only | 1.751% | 1.416% | 1.486% |
| Both, five layers | 1.700% | 1.067% | 1.305% |
| Both, ten layers | 0.541% | 1.073% | 1.305% |

The improvement in moving velocity comes mostly from the fluid correction.
For EDAC, extra wall depth reduces the unit-pressure acceleration RMS from
`0.116` to `3.3e-14`, and the exact-pressure force error to `0.129%`. WCSPH
continuity still has `4.12%` native error at `256²` with either depth. Toggling
only its dummy correction leaves the measured moving errors unchanged.

## 5. Smaller support, disorder and alternative corrections

We crossed `h/Δx = 1.3,1.6,2.0,2.5` with regular and jittered clouds on three grids,
both geometries and both solvers. Perturbations are uniform per coordinate within
`±0.1Δx`, with matched seeds 1234, 5678 and 9012. The table gives whole-periodic
compression errors at `128²`; perturbed entries are three-seed means.

| Correction | 2.5 regular | 2.5 jitter | 1.3 regular | 1.3 jitter |
| --- | ---: | ---: | ---: | ---: |
| None | 0.139% | 1.636% | 3.312% | 5.917% |
| Kernel | 0.142% | 2.187% | 4.255% | 7.193% |
| Blended, λ = 0.5 | 0.134% | 0.832% | 1.677% | 2.974% |
| Gradient | 0.129% | 0.147% | 0.041% | 0.107% |
| Mixed | 0.129% | 0.144% | 0.041% | 0.083% |

At 1.3 the jittered gradient result spans `0.106–0.107%` across seeds. At
`h/Δx=1.6` on the **moving** `128²` lattice, correction reduced whole-domain
velocity time-RMS from `2.13% → 0.87%` (WCSPH) and `2.09% → 0.73%` (EDAC).
Both remain above the corresponding corrected wide-support errors. The three
additional corrections were tested on the manufactured operators only.

## 6. Which method is fastest at comparable accuracy?

**Corrected EDAC continuity at 44²** took **5.67 s** (middle 50%: 5.61–5.67 s)
to meet the 5% initial wall-force and 2% peak normal-velocity targets. It had
4.92% force error, 1.75% normal error and **30.58% peak wall-pressure error**.
The original four-grid study missed this crossing. The table shows the fastest
qualifying grid tested for each method, without interpolating between grids.

| Method | Gradient off | Gradient on | Off/on time ratio at target |
| --- | ---: | ---: | ---: |
| WCSPH continuity | 84², 23.12 s | 48², 7.09 s | 3.26× |
| EDAC continuity | 84², 25.09 s | 44², 5.67 s | 4.43× |
| EDAC summation | 80², 39.49 s | 44², 8.34 s | 4.74× |
| WCSPH summation | Unmet | Unmet | — |

The [target sweep](results/targets.csv) keeps the 5% force limit. Tightening
velocity to 1.5% selects corrected EDAC continuity at 64² (19.49 s). Relaxing
it to 2.3% still selects corrected EDAC continuity at 44². Adding a 20% pressure
limit to the original pair instead selects **uncorrected WCSPH continuity at
128²** (80.32 s). The pressure-limited ranking is sensitive to the sampled
grids: both WCSPH continuity runs at 112² narrowly missed 20%.

We added nine resolutions per method (`N=40,44,48,56,72,80,84,96,112`) and
repeated the `64²` benchmark to check comparability. All 400 [new timing
repetitions](results/timings.csv) reproduced the corresponding peak normal
error. The eight 64² medians were within 1.25% of the earlier ones. The
[combined table](results/performance.csv) reuses the original 16², 32² and
128² timings. Doubling the sample count from 10 to 20 intervals changed no
2% classifications on the 24 continuity checks around the crossings. The
rankings apply to this serial run and the specified tolerances.

## 7. Which transport terms limit convergence?

The uniform-density zero-pressure tests also isolate the Adami viscous
acceleration. Compare the vortex to `−8π²νv` and a tangential cosine shear to
`−4π²νv`. On the corrected `128²` lattice the near-wall vortex viscous error
is **341%**, almost entirely normal, versus **0.129%** in the periodic band.
For shear the wall error is **8.76%**. Suppressing viscous interaction with the
wall removes the continuation of the normal velocity needed by the Laplacian.
These are relative errors of the viscous term, not of total acceleration.

With zero velocity, no shift and the original pressure field, the [diffusion
tests](results/diffusion.csv) compare the actual scalar rate to `−16π² D q`, with
`q=ρ−1, D=δhc` for WCSPH or `q=p, D=αhc/8` for EDAC. On `256²`, corrected
WCSPH errors are `0.065%` periodic and `10.88%` near the wall; EDAC gives
`2.37%` and `7.31%`. The coefficients shrink with `h`, so an error in the
normalized stencil need not imply a growing absolute rate error.

**Coupled test:** replace the discrete viscosity by the analytical viscous
acceleration evaluated at the current position and time, keeping the same
decaying reference. Independently disable pressure/density diffusion. The
[moving table](results/moving.csv) also includes inviscid runs against a
non-decaying reference, a no-shift case and periodic controls.

| 128² control, both gradients on | WCSPH velocity RMS | EDAC velocity RMS | WCSPH peak wall pressure | EDAC peak wall pressure |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.664% | 0.576% | 18.91% | 17.90% |
| No diffusion | 0.334% | 0.329% | 27.38% | 25.94% |
| Exact viscosity | 0.201% | 0.229% | 5.80% | 5.98% |
| Exact viscosity, no diffusion | 0.197% | 0.199% | 7.74% | 9.03% |
| Periodic continuation | 0.102% | 0.091% | 2.86% | 2.34% |

The [adjacent orders](results/rates.csv) for whole-domain velocity time-RMS
rose from `0.51, 0.56` to `1.07, 0.90` (WCSPH) and from `0.56, 0.58` to
`1.08, 0.88` (EDAC) when both numerical contributions were removed. All 150
moving metric comparisons passed the original timestep check on `64²` and
`128²`. Spatial agreement is reported separately for each pair of slopes.
Both transport terms contribute; these data do not establish a unique asymptotic
order. Turning off diffusion improves velocity at the expense of pressure.

## Reproduction

From the repository root, use the [study environment](../README.md#run-the-order-and-cost-study)
with this checkout developed, Julia 1.11.9, PointNeighbors 0.6.9,
OrdinaryDiffEqLowStorageRK 3.4.0 and CSV 1.3.0. Use a fresh output directory.
The measured calculations ran independent accuracy batches in parallel, then
the timings sequentially on logical CPU 1 (Intel Core Ultra 9 285, Linux).
The following equivalent serial workflow uses the same case selection:

```sh
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/investigation
output=out/slip_followup
julia --startup-file=no -t1 "$d/run.jl" operators "$output"
julia --startup-file=no -t1 "$d/run.jl" moving "$output"
julia --startup-file=no -t1 "$d/run.jl" accuracy "$output"
taskset -c 1 julia --startup-file=no -t1 "$d/run.jl" timing "$output"
python3 "$d/analyze.py" "$output"
python3 "$d/figures.py"
julia --startup-file=no --check-bounds=yes -t1 test/validation/slip_wall_investigation.jl
```

`analyze.py` uses Python 3.11+ and the original compact tables. Use
`--phases diagnostics moving` to skip benchmarking. `figures.py` needs Matplotlib and
the complete result tables. Each moving control was repeated with half the
step cap and 10× tighter tolerances. The extra-grid timings use the same
warm-up, callbacks, output times, and five randomized blocks per grid as the
original protocol. The stage substitutions and exact sources are diagnostic
controls, not candidates in the performance ranking.
