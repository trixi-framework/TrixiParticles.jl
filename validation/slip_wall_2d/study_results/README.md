# Measured consistency and work–accuracy results

The [seven follow-up investigations](../investigation/README.md) extend the grid
ladder, isolate the fluid and wall corrections, and check the continuity,
viscosity and diffusion operators. Use that comparison for the refined cost ranking.

The eight-figure report covers cost at matched accuracy, force and flow convergence,
observed orders, pressure replay, runtime, error versus time and independent
validation checks. Generate the PDF and individual PNG and SVG figures from these tables with
repository root with NumPy and Matplotlib installed:

```sh
python3 validation/slip_wall_2d/plot_study.py
```

The figures are written to `study_results/plots/` next to these tables. Use
`--source` for a different full set of published tables or `--output` for a
different figure directory.

The [study driver](../run_study.jl) uses the solver at `43419def5` (the
`c891aabea` integrated solver) and the [registered protocol](../study_plan.md).
All **445 planned outcomes completed**: 285 accuracy/diagnostic cells and 160
timed solves. All 24 original cases reproduced all eight archived observables
to their printed precision. Errors below are mass-weighted at the current fluid particle positions.
“Wall” denotes the fluid band within one kernel radius of either wall.

## Cost at the specified accuracy

**WCSPH continuity with gradient correction on `64²` was the least expensive
qualifying method:** 16.77 s median (middle 50%: 16.69–16.85 s), with 3.04%
initial wall-force error and 1.77% peak wall-normal velocity error. Its peak
wall-pressure error was 24.90%; the cost criterion does not impose a pressure
tolerance. Here is the cheapest measured grid reaching **both** the 5% force and
2% velocity targets, with nonnegative sampled clearance:

| Formulation | Gradient off: grid; median solve | Gradient on: grid; median solve |
| --- | ---: | ---: |
| WCSPH continuity | 128²; 80.32 s | 64²; **16.77 s** |
| EDAC continuity | 128²; 90.10 s | 64²; 19.59 s |
| EDAC summation | 128²; 147.74 s | 64²; 26.99 s |
| WCSPH summation | Unmet | Unmet |

At equal `64²` resolution, enabling gradient correction increased paired solve
times by **1.22–1.53×**. For WCSPH continuity that overhead still bought a
**4.79×** reduction in time *at target* by avoiding a grid doubling. In its
separate `64²` RHS profile, correction-matrix assembly accounted for 29% of the
measured time, Sun shifting for 29%, and pair interactions for 39%.

Measurements used Julia 1.11.9, OrdinaryDiffEqLowStorageRK 3.4.0, PointNeighbors
0.6.9, `-O2`, Float64 and `SerialBackend()` on an Intel Core Ultra 9 285 under
Linux. All timings used one Julia thread and one BLAS thread, pinned to logical
CPU 1 after the accuracy jobs ended. There were five warmed repetitions in
randomized method order per grid; setup, frozen probes and postprocessing were
outside the solve timer. The peak normal-velocity errors from the timed repeats
matched their accuracy runs exactly.

Data: [primary accuracy](accuracy.csv), [accuracy and control ledger](cases.csv),
[raw timing repetitions](timings.csv), [medians and quartiles](performance.csv),
and [cost at target](cost_at_target.csv).

## Resolution convergence

All eight configurations ran on `16²,32²,64²,128²` cell-centered grids to `t=0.1`.
The force is the initial production pressure acceleration. Normal velocity is the
peak over 11 saved times, normalized by the analytical wall-band vector velocity.
`p` is the observed `64² → 128²` order, not a formal order of the solver.

| Solver / density | Gradient | Wall force at 128² | `p` wall | Interior force at 128² | `p` interior | Peak normal velocity at 128² | `p` normal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WCSPH / summation | off | 71.74% | −1.06 | 1.59% | 1.92 | 3.39% | 0.27 |
| WCSPH / summation | on | 71.33% | −1.06 | 1.58% | 1.93 | 3.45% | 0.32 |
| WCSPH / continuity | off | 2.80% | 0.19 | 0.56% | 1.88 | 1.49% | 0.61 |
| WCSPH / continuity | on | 2.36% | 0.37 | 0.55% | 1.89 | 1.30% | 0.44 |
| EDAC / summation | off | 1.14% | 1.27 | 0.53% | 1.95 | 1.33% | 0.69 |
| EDAC / summation | on | 1.40% | 0.97 | 0.52% | 1.98 | 1.04% | 0.45 |
| EDAC / continuity | off | 1.13% | 1.27 | 0.53% | 1.97 | 1.44% | 0.65 |
| EDAC / continuity | on | 1.39% | 0.98 | 0.52% | 1.99 | 1.07% | 0.43 |

Over `32²,64²,128²` the interior force fits were **1.90–1.97**. All eight passed
the two-interval agreement check in the interior; none passed it for the wall
force. For the peak wall-normal velocity, all eight passed the timestep check;
on the fine grid tightening the controller raised the accepted step count from
230 to 464–470 and changed the error by at most `3.5e-9`. With the gradient on,
the observed velocity fits were **0.39** (WCSPH continuity), **0.46** (EDAC
continuity) and **0.47** (EDAC summation). The WCSPH summation slopes disagreed.

## Why the WCSPH summation wall result differs

On the corrected `128²` grid the local difference gradient of the *analytical*
pressure had **0.52%** wall error. The production momentum force, using the
actual reconstructed pressures, had **71.33%** error. Replaying the same pair
operator with the volumes and correction matrices held fixed gave:

| Pressure supplied to the pair force | Wall force error |
| --- | ---: |
| Production fluid and dummy | 71.33% |
| Analytical fluid only | 56.41% |
| Analytical dummy only | 54.40% |
| Analytical fluid and dummy | 1.84% |

In the first fluid row the RMS density discrepancy was `6.65e-4` and the RMS
pressure discrepancy was `0.0665`, consistent with `Δp=c²Δρ`. With periodic
continuation in place of the dummy walls, the same method and virtual band had
**1.77%** native force error. The large residual therefore depends on the
reconstructed pressure inputs at the wall; correcting the kernel gradient alone
does not cure it. The inferred fluid and dummy contributions are not independent.

The trend is also visible with a fixed physical strip: its force error rose from
**24.15%** at `64²` to **30.32%** at `128²` and **42.43%** at `256²`. In the
one-radius band it reached **148.78%** at `256²`. Growing the neighbor count
reduced that last error to **94.39%**, but did not recover convergence. Turning
off Shepard instead raised the `128²` wall error to **103.87%**.

Both gradient-corrected summation methods also completed the moving `256²` run.
WCSPH's peak near-wall normal-velocity error fell to **1.76%** even as its
initial wall-force error rose to 148.78%. EDAC gave **0.70%** and **1.73%**
respectively. This is why the work–accuracy criterion requires both observables.

## Independent checks

- **Local consistency:** on the growing-neighbor sequence, the wall difference
  gradient with analytical pressures had a fitted order of **1.99 in `h`** for
  all four gradient-corrected formulations. With three jitter seeds at `128²`,
  the maximum corrected near-wall affine defect was `1.58e-15`, with no rejected
  matrices. Exact affine reproduction did not guarantee an accurate assembled force.
- **Layout:** on the `64²` lattice gradient correction reduced the WCSPH continuity
  wall-force error from 3.21% to 3.04%; on the three perturbed clouds it increased
  it from 23.1–24.9% to 26.6–28.6%. In the corresponding moving `128²` runs it
  still reduced peak normal-velocity error from 1.17–1.18% to 1.14%.
- **Sound speed:** doubling `c` left the corrected WCSPH summation wall-force
  error at **71.20%** on `128²`. For EDAC summation it reduced peak normal-velocity
  error from 1.04% to 0.84% (0.68% holding `αc` fixed), but peak wall-pressure
  error increased from 17.80% to 22.91% (20.76% holding `αc` fixed).
- **No-slip Stokes mode:** all eight methods delivered 98.70–98.72% of the exact
  initial drag at `128²`, with peak near-wall velocity errors of 0.52–0.63%.
  Removing wall viscosity left at most `1.3e-19` of the nominal drag across the
  four grids. The drag, wall/interior velocity errors and clearance of all 24
  overlapping runs matched [#1421](https://github.com/trixi-framework/TrixiParticles.jl/pull/1421)
  within `3.4e-15` in absolute value.

## Reproduce the follow-ups

After the two full-study calls in the [run instructions](../README.md#run-the-order-and-cost-study),
run the same `driver` with the following selections to reproduce the additional
moving, Mach and output-frequency checks. Analyze all batch directories together.

```julia
trixi_include(@__MODULE__, driver; protocols=(:core,), resolutions=(256,),
              density_modes=(:summation,), gradients=(:gradient,), output_directory="out/slip_256")
trixi_include(@__MODULE__, driver; protocols=(:jitter_flow,), solvers=(:wcsph,),
              density_modes=(:continuity,), output_directory="out/slip_jitter_flow")
for (s, d) in ((:wcsph, :summation), (:edac, :summation), (:wcsph, :continuity))
    checks = (s, d) == (:wcsph, :summation) ? (:mach, :dense) :
             (:mach, :mach_fixed_diffusion, :dense)
    trixi_include(@__MODULE__, driver; protocols=checks, solvers=(s,), density_modes=(d,),
                  gradients=(:gradient,), output_directory="out/slip_checks_$(s)_$(d)")
end
```

```sh
python3 validation/slip_wall_2d/analyze_study.py out/slip_accuracy out/slip_timings \
  out/slip_256 out/slip_jitter_flow out/slip_checks_* --output out/slip_report \
  --plots --require-reference --publish-tables out/slip_report/compact
```
