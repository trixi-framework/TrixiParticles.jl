# Phase 7 — CPU profiling and work–accuracy

Start with the CPU reference and use the [Phase 6 load checks](../phase6/README.md)
to judge numerical changes. At the finest Couette grid, reflected images with
centrifugal pressure gave 0.0511% velocity RMS error, but the numerical wall-pair
torques were only 51.5% and 71.7% of the analytical loads. The rigid-body case
closed the interface force balance to roundoff while the torque residual reached
3.08%. Keep physical traction estimates, pair torques and interface work as
separate measurements when tuning the solver.

## Backend pilot

[`rhs_pilot.jl`](rhs_pilot.jl) compares serial, four-thread `ThreadsStaticBackend`,
and four-thread `PolyesterBackend` on identical Float64 EDAC and WCSPH vortex
snapshots from the fixed-sound-speed [Phase 4 reference](../phase4/README.md).
The 12 snapshots cover free-slip and periodic cases at 32², 64² and 128². Each
measurement is the mean of ten warmed `kick!` plus `drift!` evaluations,
including the search and system updates. Five blocks randomize backend order;
instrumented stage timings are collected separately. This isolates RHS cost
at a saved state from the cost of advancing an entire trajectory. The kick
and drift outputs agreed exactly across the three backends on these states.

Median RHS milliseconds in the free-slip cases (Julia 1.11.9, PointNeighbors
0.6.9, Core Ultra 9 285, CPU affinity 2–5, one BLAS thread):

| Grid | Solver | Serial | Static | Polyester |
| ---: | --- | ---: | ---: | ---: |
| 32² | EDAC | 5.72 | 12.06 | 96.20 |
| 64² | EDAC | 20.12 | 20.71 | 73.32 |
| 128² | EDAC | 64.27 | 73.54 | 124.03 |
| 32² | WCSPH | 5.85 | 10.63 | 99.20 |
| 64² | WCSPH | 17.19 | 23.20 | 73.79 |
| 128² | WCSPH | 58.93 | 48.76 | 121.38 |

Threading gave no consistent benefit across these sizes on this host. Repeat
on an otherwise idle machine before generalizing the backend ranking. At 128²
the instrumented serial wall runs spent about 28–34 ms per RHS in pair
interactions and 35 ms updating the systems. The latter was mainly shifting
(about 18 ms) and correction matrices (15–16 ms). Updating the primary
neighbor search took about 0.30 ms. The pair timer includes the reflected
operators; it does not isolate the cost of image handling.

## Work–accuracy protocol

Sweep both continuity-density solvers on `N=32,40,44,48,64,96`, at `h/Δx=1.3,1.6,2.0,2.5`,
with no, gradient, and mixed fluid correction. All use the Phase 4 fixed-`c`
reference: `c=10`, Adami pressure, standard diffusion, reflected viscosity and
compression, uncorrected dummies, Sun shifting, and 11 outputs through `t=0.1`.
This compares the reflected-compression configuration; the earlier support
sweep used reflected viscosity alone.

Evaluate ≤5% initial force error, ≤2% peak normal-velocity error and
nonnegative sampled clearance. Repeat with peak pressure limits of 20% and
10%. Apply the force, velocity and pressure limits within the same region:
either the kernel-radius wall band or the fixed physical strip (`d < 1/8`).
The fixed strip checks that a narrower kernel does not simply exclude more of
the measured error. Use each case's current fluid positions and the pressure
gauge and velocity normalization from the preceding phases.

Screen all 144 cases. A warmed snapshot RHS measurement times the number of RHS
evaluations estimates the work for candidate selection. For each target time the
three lowest estimates overall and the lowest estimate in each solver/correction
class, including the two 64² gradient references. The estimates may be noisy in
the parallel screening pass. Only the subsequent single-core timings determine
the reported cost rankings. Rebuild and warm the solver, randomize backend-neutral
case order in five timing blocks, and exclude setup and diagnostics from each solve
timer. Verify all six flow/clearance metrics and the solver step and RHS counts
against the screen. Cost rankings are among **timed candidates**; they are not
global minima over all screened configurations.

[`profile_images.jl`](profile_images.jl) separately measures the full RHS and
counterfactual RHS calls with viscous images, reflected compression, both image
terms, or shifting removed. Each comparison uses the *same* state from the full
reference, for both solvers at `N=64,128,256`. Report paired differences and the
instrumented search, wall pressure, correction, shifting, fluid-pair and wall-pair
times. These differences measure marginal cost in the full stencil; they are
not additive subroutine times or an alternative numerical configuration.

[`load_gate.jl`](load_gate.jl) repeats Couette strain and pair torques, Stokes drag,
translating-wall force and work, and rigid-body force and torque closure. It uses
the established physical configurations, so a change in those diagnostics can
be distinguished from variation in the vortex benchmark. The gate compares
against Phase 6 and does not imply the archived pair torque meets its analytical
target.

The local NVIDIA check still fails with an NVML driver/library mismatch.
Geometry-driven `FreeSlip` requires a CPU backend. GPU precision, adaptation,
and synchronized timings remain outside the measured CPU results.

## Work–accuracy results

[Accuracy screen](work_accuracy_results/accuracy.csv) ·
[Solve timings](work_accuracy_results/timings.csv) ·
[Matched targets](work_accuracy_results/targets.csv) ·
[Load and work gate](work_accuracy_results/load_gate.csv)

All 144 screen runs and 100 timed solves completed. The timed runs reproduced
the screen's accuracy, clearance and step/RHS counts, with no rejected steps.
The minimum sampled clearance over the screen was `0.251Δx`. The fastest
**measured** configurations by target all used WCSPH with fluid gradient
correction:

| Error region | Extra pressure target | N | h/Δx | Median solve | Force | Peak normal | Peak pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kernel-radius band | None or 20% | 32 | 1.6 | 2.102 s | 4.17% | 1.03% | 17.71% |
| Fixed strip | None | 32 | 1.3 | 2.085 s | 3.04% | 1.95% | 32.34% |
| Fixed strip | 20% | 32 | 1.6 | 2.102 s | 3.91% | 0.95% | 17.32% |
| Kernel-radius band | 10% | 40 | 2.0 | 3.922 s | 4.13% | 0.456% | 9.29% |
| Fixed strip | 10% | 40 | 2.0 | 3.922 s | 3.92% | 0.414% | 9.20% |

The no-pressure-limit strip configuration is less than 1% faster than the
`h/Δx=1.6` case and has much higher pressure error. `1.6` is the useful
coarse-grid choice here. The fastest EDAC runs take 2.229 s for the 20% target
and 4.175 s for the 10% target, at the same respective grid and support.
For comparison, the timed 64² WCSPH reference with `h/Δx=2.5` took 18.407 s
and reached 6.16% peak wall-pressure error.

All 24 load and work values reproduced the archived Phase 6 cases (maximum
absolute difference `7.1e-14`). In particular, the Couette pair-torque deficit
and rigid torque residual are still present. The vortex targets above do not
qualify a method for torque-sensitive work.

## Detailed RHS profile

[Paired RHS differences](work_accuracy_results/profile_deltas.csv) ·
[Stage breakdown](work_accuracy_results/profile_stages.csv) ·
[Profile samples](work_accuracy_results/profile_samples.csv)

At 256², the warmed full RHS took 236.49 ms for EDAC and 219.55 ms for WCSPH
on the pinned core. Measured *paired* median differences on the same saved
state were:

| Term removed | EDAC time difference | WCSPH time difference |
| --- | ---: | ---: |
| Viscous images | 2.13 ms | 1.88 ms |
| Reflected compression | 6.38 ms | 3.49 ms |
| Both reflected terms | 7.64 ms | 6.61 ms |
| Sun shifting (including transport terms) | 70.87 ms | 68.92 ms |

The WCSPH compression-only difference is noisier: its middle 50% spans
−0.13 to 6.38 ms. For the full RHS, separate instrumented batches put
gradient correction at about 57 ms and shift assembly at 65 ms per call,
compared with 0.9–1.5 ms for the primary search update and 0.74 ms for wall
pressure. The baseline image terms together cost about 3% of the full RHS
on this grid. **Prioritize the real-fluid interaction, shifting, and correction
passes before the images or primary search.** The ablations measure cost, not
accuracy; retain the reference shifting and reflection options in the solve.

## Reproduce the sweep

Run the accuracy shards on available CPU cores. Wait for them and the load gate
to finish before measuring solve and RHS timings on a quiet core.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase7
root=out/phase7_work_reproduce
cpu=2
for solver in edac wcsph; do
    for ratio in 1.3 1.6 2.0 2.5; do
        julia --startup-file=no -t1 "$d/work_accuracy.jl" "$root" screen "$solver" "$ratio"
    done
done
julia --startup-file=no -t1 --check-bounds=yes "$d/load_gate.jl" "$root/load_gate.csv"
python3 "$d/analyze_work_accuracy.py" "$root" --select
taskset -c "$cpu" julia --startup-file=no -t1 "$d/work_accuracy.jl" "$root" timing
taskset -c "$cpu" julia --startup-file=no -t1 "$d/profile_images.jl" "$root/profile"
python3 "$d/analyze_work_accuracy.py" "$root" --profile "$root/profile" --output "$root/report"
```

## Reproduce the pilot

Use the [validation environment](../README.md#run-the-order-and-cost-study)
with this checkout developed, a fresh output directory and four available
physical cores. The pilot writes raw repetitions, paired speedup quartiles,
stage profiles, allocations and environment metadata.

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 2-5 julia --startup-file=no --threads=4 \
  validation/slip_wall_2d/phase7/rhs_pilot.jl out/phase7_cpu_reproduce
```
