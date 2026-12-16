# Phase 2 — Reflected compression at planar free-slip walls

**Use reflected continuity for WCSPH. For EDAC with continuity density, reflect
both the density and pressure compression terms.** Keep the Phase 1 viscous
images and Adami pressure extrapolation. Leave diffusion reflection and the
shift taper off for this benchmark. The new scalar and shift switches are
opt-in; see the [solver API](../../../docs/src/systems/boundary.md#continuity-and-edac-pressure-evolution)
and [example](../README.md).

[Manufactured rates](operators.csv) · [Diffusion](diffusion.csv) ·
[Moving cases](moving.csv) · [Adjacent orders and time checks](orders.csv) ·
[Runtime](performance.csv) · [Individual timings](timings.csv)

## Did the density-rate plateau disappear?

Yes. The [manufactured compression field](../development_plan.md#phase-2--reflected-continuity-and-pressure-evolution)
has known nonzero divergence. On a regular lattice, the wall-band density-rate
error for both solvers agrees with the fully periodic reference after reflection.
The EDAC pressure compression has the same relative error when both switches are on.

| Grid | Phase 1 | Reflected compression | Order from previous grid |
| --- | ---: | ---: | ---: |
| 32² | 16.161% | 2.046% | — |
| 64² | 14.910% | 0.515% | 1.99 |
| 128² | 14.601% | 0.129% | 2.00 |
| 256² | 14.524% | 0.0323% | 2.00 |

The [implementation](../../../src/schemes/boundary/wall_boundary/planar_scalar_rates.jl)
recomputes the scalar correction from the actual real and reflected positions
and volumes. This matters when motion or jitter breaks alignment with the dummy
particles. On the four grids with the regular layout and three perturbation
seeds, the maximum compatible affine defect was below `1.5e-14`, the uniform
tangential flow gave zero density rate, and the maximum absolute discrepancy
`|dp/dt / c² − dρ/dt|` was below `1.3e-14` for EDAC with both compression
reflections enabled and shifting and diffusion disabled. Affine tests exclude
incompatible seams.

The vortex divergence RMS was below `3e-15` on the reflected regular lattice.
The worst perturbed RMS decreased from `0.0152` to `0.00195` from 32² to 256².
The regular-lattice second-order finding does not extend to every disordered field.

## How much does it help in a moving flow?

The reference configuration uses `ContinuityDensity()`, `GradientCorrection()`
on the fluid, no gradient correction on the wall, `h/Δx=2.5`, five dummy layers,
standard diffusion, integrated Sun shifting and `c=10`. Wall quantities are
mass-weighted relative L2 norms within one kernel radius of either plane. Normal
velocity uses the full regional vector velocity norm. Pressure uses a single
whole-fluid gauge offset. Peaks use the 11 common samples through `t=0.1`.
Velocity RMS is the trapezoidal time RMS of the whole-fluid relative L2 error.
All CSV errors are fractions. Periodic cases use virtual wall bands.

| 128² run | Velocity RMS | Peak normal error | Peak pressure error |
| --- | ---: | ---: | ---: |
| EDAC, Phase 1 | 0.1534% | 0.2175% | 4.375% |
| EDAC, reflected density only | 0.1536% | 0.2216% | 4.287% |
| EDAC, reflected pressure compression only | 0.0927% | 0.0841% | 2.602% |
| EDAC, both compression terms | 0.0928% | 0.0905% | 2.522% |
| EDAC, periodic | 0.0907% | 0.0504% | 2.338% |
| WCSPH, Phase 1 | 0.1620% | 0.2426% | 4.253% |
| WCSPH, reflected continuity | 0.1025% | 0.0715% | 2.785% |
| WCSPH, periodic | 0.1015% | 0.0539% | 2.859% |

Most of EDAC's improvement comes from pressure compression. Using both switches
keeps the acoustic and density rates consistent. A fixed physical strip of width
`1/8` confirms the improvement: the EDAC peak normal error fell from 0.1794%
to 0.1004% and WCSPH from 0.1999% to 0.1141%.

The **moving solution does not show a single resolved second-order rate**.
The adjacent whole-fluid velocity orders from 32² to 64² and 64² to 128²
were `1.38, 0.59` for reflected EDAC and `1.32, 0.89` for reflected WCSPH.
The corresponding normal-velocity orders were `1.38, 1.06` and `1.72, 1.32`.
`orders.csv` leaves the fit blank when either slope is nonpositive, the two
slopes differ by more than 0.3, or the time check fails. For each of 16 solver
and operator combinations, the 64² and 128² runs were repeated with half the
step cap and 10× tighter tolerances. All 112 metric checks passed: more accepted
steps and a change below both 5% of the error and 10% of the last grid difference.
The largest relative change was `6.23e-7` or less.

## Additional controls

- **Diffusion:** with zero velocity and shifting disabled, compare the density or
  pressure rate against `−16π² D q`, using `q=ρ−1` and `D=δhc` for WCSPH, or
  `q=p` and `D=αhc/8` for EDAC. Reflecting the diffused scalar made the wall
  error match its periodic counterpart. At 256² this reduced WCSPH error from
  10.88% to 0.0645% and EDAC from 7.31% to 2.37%. The remaining EDAC error
  is also present in the periodic stencil. Adding diffusion reflection to
  compression changed the 128² moving velocity RMS by less than 0.0003 percentage points.
- **Shift taper:** `all` adds both reflected diffusion and normal shift limiting
  to `compression`. It slightly improved regular-grid normal errors but was less
  robust on perturbed layouts. In the 48² perturbed run through `t=0.3`, adding
  the taper to `compression_diffusion` increased peak normal error from 0.310%
  to 1.009% (EDAC) and 0.340% to 0.948% (WCSPH). The minimum sampled clearance
  decreased from approximately 0.228 to 0.192 and 0.226 to 0.186 particle spacings,
  respectively. No sampled crossing occurred in the 136 trajectories.
- **Disorder:** at 64² with the three perturbed layouts, compression reduced mean
  peak wall-pressure error from 10.07% to 5.86% for EDAC and from 9.69% to 6.53%
  for WCSPH. Pressure comparisons are finite-time observations on this channel.
- **Conservation:** the [manufactured tests](../../../test/schemes/fluid/manufactured_operators.jl)
  check internal force cancellation, nonzero normal load, zero net tangential
  load and unchanged momentum rows at the same state. They also cover reversing
  system order, restoring a rejected trial state, and warmed RHS allocations
  excluding neighbor-search updates.

## Cost at the same resolution

On a 64² grid the median EDAC solve increased from 19.75 to 20.67 s (+4.65%),
and WCSPH from 16.70 to 18.03 s (+7.95%) with reflected compression. Five
randomized blocks measured eight configurations after warming their solver
specializations. Only integration was timed. Each of the 40 samples reproduced
the peak normal and pressure errors and clearance of its matching accuracy run.
The measurements used one Julia and one BLAS thread pinned to logical CPU 1.

## Reproduce

Use the [validation environment](../README.md#run-the-order-and-cost-study) and
the current checkout. These runs used Julia 1.11.9, PointNeighbors 0.6.9,
`SerialBackend()` and Float64. Use a fresh directory, and finish the accuracy
batches before timing. The operator output is named `affine` because it also
records the compatible affine probe.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase2
out=out/phase2_reproduce
mkdir -p "$out"
for s in edac wcsph; do
    solve() { julia --startup-file=no -t1 "$d/run.jl" "$out/phase2_${s}_$1.csv" "$s" "${@:2}"; }
    solve affine operators 32 64 128 256
    solve diffusion diffusion 32 64 128 256
    solve core core 32 64 128
    solve controls controls 32 64 128
    solve tight tight 64 128
    solve controls_tight controls_tight 64 128
    solve jitter jitter 32 64
    solve stress stress 48
done
flock -n "$out/timing.lock" taskset -c 1 julia --startup-file=no -t1 "$d/run.jl" "$out/phase2_serial.csv" both timing 64
python3 "$d/analyze.py" --source "$out" --output "$out/report" --plots
```

The nonzero seeds (1234, 5678 and 9012) perturb each coordinate by up to
`0.1Δx`. The extended stress check uses seed 1234. `--plots` alone regenerates
the PDF from the saved tables and requires Matplotlib.
