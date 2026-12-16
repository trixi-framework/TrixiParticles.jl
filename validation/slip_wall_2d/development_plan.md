# Development plan: consistent SPH boundary operators

**Start with the continuity equation and EDAC pressure evolution at planar
free-slip walls.** The current reflected-viscosity treatment improves the
observed order of the moving vortex from about 0.5 to about 1.0. The next
question is how much of the remaining error comes from the boundary operators,
and what convergence order is attainable for the complete scheme.

This plan builds on [PR #1420](https://github.com/trixi-framework/TrixiParticles.jl/pull/1420),
the [original study protocol](study_plan.md), the [seven follow-up investigations](investigation/README.md)
and the [planar free-slip development results](development_results/README.md).
The measurements below are the starting point. The proposed changes and
acceptance criteria describe future work.

## Roadmap and milestones

| Phase | Objective | Priority | Cycle |
| --- | --- | --- | --- |
| 1 | Consolidate the existing implementation into reviewable PRs | Critical | 1 |
| 2 | Make continuity and EDAC pressure evolution consistent at slip walls | Critical | 1 |
| 3 | Improve boundary pressure and density reconstruction | High | 2 |
| 4 | Measure the coupled error budget and test higher-order convergence | High | 2 |
| 5 | Generalize to rotated, curved and three-dimensional boundaries | High | 3 |
| 6 | Extend to no-slip walls, moving boundaries and fluid–structure interaction (FSI) | Medium | After geometry validation |
| 7 | Optimize performance and validate GPU execution | Medium | Profile throughout; optimize after validation |

| Cycle | Deliverable | Decision at the end of the cycle |
| --- | --- | --- |
| **1** | Reviewed planar baseline and reflected continuity and pressure-evolution operators | Does the manufactured wall-density-rate error decrease under refinement instead of plateauing near 14.6%? |
| **2** | Validated density reconstruction and a coupled error budget | Which terms limit convergence, and on which refinement paths can we support an order claim? |
| **3** | Geometry-independent free-slip treatment | Do rotated, curved and 3D cases retain the accuracy and conservation properties of the planar reference? |

## Reference configuration

Use the [2D slip-wall vortex](README.md#reference-and-setup) as the common
benchmark. Run EDAC first because it evolves pressure independently, then repeat
with WCSPH to test the effect of the equation of state (EOS).

| Parameter | Reference setting |
| --- | --- |
| Primary / comparison solver | EDAC / WCSPH |
| Density | `ContinuityDensity()`; include `SummationDensity()` in reconstruction tests |
| Kernel | `WendlandC6Kernel{2}()` |
| Smoothing length | `h = 2.5Δx` for accuracy; `h = 2.0Δx` as the performance candidate |
| Fluid / dummy gradient | `GradientCorrection()` / `nothing` |
| Boundary pressure | `AdamiPressureExtrapolation()` |
| Viscosity | `ViscosityAdami` in the fluid; `viscosity=nothing` on the dummy model; reflected viscous images via `PlanarFreeSlip` |
| Numerical diffusion | EDAC `α = 0.5`; WCSPH Molteni–Colagrossi `δ = 0.1` |
| Shifting | `ConsistentShiftingSun2019()` |
| Vortex parameters | Unit square, periodic in `x`, walls at `y = 0, 1`, `ρ₀ = U = 1`, `ν = 0.01`, `c = 10`, `t_end = 0.1` |
| Sampling | 11 common times, `0, 0.01, …, 0.1`; double the frequency when a sampled peak changes the decision |

Keep the original unreflected configuration as a regression control. Compare
one change at a time on matched particle positions, with the same solver,
initialization, time controls and output schedule. Record all non-default settings.

## Phase 1 — Consolidate the current work

The [development study](development_results/README.md#1-viscous-images) found
the following changes at `128²` with the fluid gradient corrected and the wall
gradient disabled. The viscous operator row is a frozen test; the other rows
are moving continuity-density runs.

| Metric | Without viscous images | With viscous images |
| --- | ---: | ---: |
| Vortex viscous acceleration error near the wall | 340.91% | 0.129% |
| EDAC whole-domain velocity time-RMS error | 0.579% | 0.153% |
| EDAC peak wall-pressure error | 17.91% | 4.38% |
| WCSPH whole-domain velocity time-RMS error | 0.664% | 0.162% |
| WCSPH peak wall-pressure error | 18.91% | 4.25% |

Split the work into independently reviewable changes:

| PR | Scope | Evidence to include |
| --- | --- | --- |
| A | Manufactured operator tests and consistency validation | Exact fields, norms, baseline values and small CI cases |
| B | Independent fluid and wall gradient settings | Both endpoints on/off, one versus two support radii of dummy layers |
| C | [Reflected planar viscosity](../../src/schemes/boundary/wall_boundary/planar_free_slip.jl) | Periodic-extension equivalence, tangential shear, convergence and allocation checks |
| D | Experimental dynamic dummy mass prediction | Frozen and moving WCSPH summation results, rejected-stage recovery, immutable initial masses |
| E | Convergence and work–accuracy framework | Reproducible configurations, timing protocol, analysis and compact result tables |

- [ ] Preserve the opt-in behavior and reproduce the [24 original reference cases](validation_reference.csv).
- [ ] Keep compact examples, tests, reference data and reproduction instructions in TrixiParticles.jl.
- [ ] Place full histories, generated figures, large timing archives and extended research scripts in a versioned reproducibility archive or companion repository. Link the archived revision and environment from the PRs.
- [ ] Review the new public API and supported geometries before recommending changes to defaults.

## Phase 2 — Reflected continuity and pressure evolution

The [manufactured compression test](investigation/README.md#1-does-the-continuity-equation-itself-benefit)
uses unit density and the velocity field

$$
\mathbf v=(\sin(2\pi x),\tfrac12\sin(2\pi y)),\qquad
\frac{D\rho}{Dt}=-2\pi\left(\cos(2\pi x)+\tfrac12\cos(2\pi y)\right).
$$

With gradient correction and `h/Δx = 2.5`, the density-rate error was:

| Grid | Fully periodic | Near a stationary dummy wall |
| --- | ---: | ---: |
| 32² | 2.046% | 16.16% |
| 64² | 0.515% | 14.91% |
| 128² | 0.129% | 14.60% |

The viscous operator already uses images. The continuity and pressure-evolution
operators still see stationary dummy velocities. Test whether supplying the
correct velocity extension removes this discrepancy.

### Implementation sequence

1. Extract a shared reflected-state calculation from the planar viscous treatment.
   For a stationary plane through $\mathbf x_w$ with unit normal $\mathbf n$,
   set $d_b=(\mathbf x_b-\mathbf x_w)\cdot\mathbf n$ and compute

   $$
   \mathbf x_b^*=\mathbf x_b-2d_b\mathbf n,\qquad
   \mathbf v_b^*=\mathbf v_b-2(\mathbf v_b\cdot\mathbf n)\mathbf n.
   $$

   Preserve the tangential velocity, reverse the normal component and include
   a particle's own image when it lies inside the kernel support.
2. Introduce independently selectable image contributions for the density
   derivative and EDAC pressure divergence. **Replace the corresponding dummy
   contribution exactly once** while retaining the other wall interactions.
3. Check that the volumes and correction moments used by each operator describe
   its actual stencil. Test a regular lattice first, then perturbed and moving
   particles where the reflected and dummy coordinates differ.
4. Run the operator comparisons below one at a time, then combine the successful
   variants. Keep Adami pressure extrapolation as the reference throughout.

| Operator | Current reference | Candidate to test |
| --- | --- | --- |
| Viscosity | Reflected velocities | Preserve existing periodic-extension agreement |
| Continuity | Stationary dummy velocity | Reflected velocity differences |
| EDAC pressure evolution | Stationary dummy velocity | Reflected divergence contribution |
| Density diffusion | Current WCSPH discretization | Boundary-compatible normal extension |
| Pressure diffusion | Current EDAC discretization | Boundary-compatible normal extension |
| Particle shifting | Current Sun boundary treatment | Wall-compatible normal shift and consistent transport terms |
| Momentum pressure force | Adami extrapolation | Compare extrapolated and reflected pressure states in Phase 3 |

### Acceptance criteria

The [Phase 2 results](phase2/README.md) cover these checks for the planar
benchmark. Reflected compression is the recommended candidate. The optional
shift taper degraded the perturbed stress case.

- [x] Reproduce constants and compatible affine fields to precision-scaled roundoff on full-rank stencils. Exclude incompatible affine data across periodic seams.
- [x] Recover approximately second-order smooth-field decay on regular planar stencils and remove the measured wall plateau.
- [x] Measure absolute divergence residuals for the divergence-free vortex and confirm they vanish under refinement or reach roundoff.
- [x] Verify EDAC pressure compression against `c² Dρ/Dt` with diffusion and shifting disabled and consistent initial density.
- [x] Check internal force cancellation and wall reaction separately. Preserve tangential momentum where the analytical wall exerts no tangential traction.
- [x] Maintain nonnegative sampled clearance, pressure stability and the reference viscous accuracy. Check rejected steps, system ordering and RHS allocations.

## Phase 3 — Boundary pressure and density reconstruction

The [dynamic mass predictor](development_results/README.md#2-dynamic-dummy-masses)
reduced the initial WCSPH summation wall-force error at `256²` from 148.78% to
1.89%. With the predictor and viscous images, the moving `128²` simulation still
had 27.00% peak wall-pressure error and 2.63% peak wall-normal velocity error.
Use that gap to evaluate four approaches:

1. Standard Adami pressure extrapolation with fixed dummy mass.
2. Adami extrapolation with dynamically predicted hydrodynamic mass.
3. First-order pressure extrapolation using corrected reconstruction, with a
   documented fallback for deficient stencils.
4. Direct reflected-fluid contributions in the density sum, replacing the dummy
   contribution there and treating the Shepard denominator consistently.

For each approach, record the raw sum, provisional wall density, normalization
coefficient, corrected density, EOS pressure, final dummy pressure and assembled
force by wall distance. Repeat the exact-fluid, exact-dummy and both-exact
pressure replays. Compare the first five rows, the entire wall band, a fixed
physical strip and the interior. Check the actual moving solution and cost as
well as the frozen force.

Test symmetry, hydrostatic and accelerating-wall conditions separately. An even
pressure extension is appropriate for the symmetry vortex; hydrostatic and
accelerating walls require the corresponding normal pressure gradient. Check
positive finite volumes, conservation, absence of secular pressure drift and
reproducibility after a rejected step. Keep any method requiring analytical
solution data as a diagnostic control only.

**Decision:** retain the simplest reconstruction that reduces both initial
and moving errors across the tested conditions without worsening conservation
or pressure stability. Keep dynamic mass experimental until it passes these checks.

**Phase 3 outcome:** [the matched reconstruction study](phase3/README.md) kept
Phase 2 continuity density as the moving reference. Dynamic masses and direct
reflected summation removed most of the frozen WCSPH summation bias, but their
moving wall errors and pressure drift did not match continuity. Affine pressure
reconstruction helped a smooth accelerating column but amplified the original
vortex density bias when used alone. Carry these controls into the Phase 4
error budget as needed.

## Phase 4 — Coupled error budget and resolution convergence

Use a fully periodic vortex, the planar slip-wall vortex and manufactured
operator tests to distinguish boundary error from discretization and modelling
error. Establish a baseline, vary one factor at a time, then repeat the most
informative combinations to detect interactions.

| Potential limitation | Controlled comparison |
| --- | --- |
| Boundary divergence | Stationary dummy versus reflected continuity and EDAC divergence |
| Artificial compressibility | Fixed versus increasing sound speed |
| Pressure diffusion | Standard, reduced and resolution-dependent EDAC coefficients; disabled as a diagnostic |
| Density diffusion | Molteni–Colagrossi versus Antuono, matched strengths and a disabled control |
| Viscosity | Discrete reflected operator versus analytical viscous acceleration at current positions |
| Particle disorder | Lattice versus `±0.1Δx` jitter with matched seeds `1234, 5678, 9012` |
| Shifting | Enabled, disabled and wall-compatible shifting, including trajectory transport |
| Kernel quadrature | Fixed `h/Δx` versus increasing neighbor count; report actual neighbors |
| Time integration | Same output times, smaller step cap and tighter tolerances |

### Joint Mach-number and spatial refinement

Use `Δx = 1/N` and `U = 1`. Run both paths on the same initial coordinates:

| Grid | Fixed `c` | Increasing `c` | Mach number on increasing-`c` path |
| --- | ---: | ---: | ---: |
| 32² | 10 | 10 | 0.1000 |
| 64² | 10 | 20 | 0.0500 |
| 128² | 10 | 40 | 0.0250 |
| 256² | 10 | 80 | 0.0125 |

Recompute WCSPH EOS densities and initial masses, and update the acoustic step
cap for every `c`. At each grid compare the standard dimensionless diffusion
settings with coefficients matched to the `c = 10` run. Since
`D_EDAC = αhc/8` and `D_WCSPH = δhc`, multiply `α` or `δ` by `10/c` at fixed
`h` for the matched comparison. Report both the coefficients and actual
diffusivities. Separate the Mach study from changes in kernel support.

For the increasing-neighbor path use `h/Δx = 2.5(N/32)^(1/4)`, resize the
dummy layers and search padding accordingly, and report rates against both
`Δx` and `h`. Keep the fixed-support path as the production comparison.

### Measurement and decision rules

- Evaluate the analytical fields at current particle positions. Report
  mass-weighted relative L2 errors and absolute RMS for zero references. Normalize
  normal and tangential velocity errors by the regional vector velocity norm.
  Remove one global mass-weighted pressure offset before regional comparisons.
- Use `d = min(y, 1−y)` for the unit channel. Report `d < 2h`, its complement,
  the fixed strip `d < 1/8`, the fixed core `d ≥ 3/8`, and the whole fluid.
  Include counts, masses, peak times, final errors and time-RMS errors.
- For every adjacent pair `N < M`, report `p = log(E_N/E_M) / log(M/N)`.
  Fit the three finest valid grids and show both adjacent rates. Preserve
  negative slopes, failures and plateaus. Do not fit roundoff-level errors.
- Repeat the two finest moving grids with half the step cap and tenfold tighter
  tolerances. Verify that accepted steps actually shrink. Require the error
  change to be below both 5% of the error and 10% of the last spatial change.
- Summarize a rate only if both adjacent slopes are positive, differ by at
  most 0.3 and the time check passes. Report unresolved trends explicitly.
  Claim second-order convergence only for the observables and refinement
  paths that support it.

**Phase 4 outcome:** the [matched Mach and spatial study](phase4/README.md)
found a strong fixed-sound-speed limit on whole-fluid velocity, also in the
periodic controls. Increasing sound speed while matching diffusion and Sun
shifting gave near-second-order velocity decay on the last short-time interval;
the rates did not yet agree across adjacent intervals. Peak wall pressure
converged more slowly than its periodic counterpart. Use both geometries and
the matched transport settings when measuring geometry effects in Phase 5.

## Phase 5 — Geometry-independent free-slip boundaries

Keep `PlanarFreeSlip` as the reference while developing a geometry interface
that provides the closest point, signed distance, local unit normal, wall
velocity and acceleration. Define how to handle corners, intersecting walls and
multiple candidate images. Evaluate reuse of the existing `SignedDistanceField`
infrastructure, including its interpolation accuracy and cost.

Proposed API sketch for discussion:

```julia
boundary_model = BoundaryModelDummyParticles(
    boundary;
    fluid_system=fluid,
    boundary_density_calculator=AdamiPressureExtrapolation(),
    gradient_correction=nothing,
    velocity_boundary_condition=FreeSlip(),
    geometry=boundary_geometry
)
```

`FreeSlip()` and the two new keywords above are proposed. The current
[`PlanarFreeSlip` example](../../docs/src/systems/boundary.md#stationary-planar-free-slip)
shows the implemented interface.

| Stage | Validation case | Primary measurement |
| --- | --- | --- |
| 1 | Planar slip-wall vortex | Reproduce the current reference and isolate geometry overhead |
| 2 | Rotated planar channel | Rotational invariance of wall forces and normal/tangential velocity errors |
| 3 | Standing acoustic wave | Reflection amplitude, phase, damping and wall-normal leakage |
| 4 | Circular solid-body rotation | Curvature effects, radial pressure gradient and spurious viscous torque |
| 5 | Annular Couette flow | Curved-wall viscosity, analytical velocity profile and torque with prescribed wall conditions |
| 6 | Three-dimensional slip-wall vortex | Dimensional generalization and sensitivity to the wall normal |
| 7 | Oscillating wall | Time-dependent wall velocity, acceleration, force and phase |

Prioritize the rotated channel and standing acoustic wave after the planar
baseline. Compare analytical geometry with sampled geometry before attributing
an error to the SPH operator. Require recovery of the planar limit and report
geometry-specific convergence, conservation and cost.

**Phase 5 outcome:** the [geometry and validation study](phase5/README.md)
recovered the planar results in aligned and oblique 2D/3D channels and
approximately second-order pressure and phase convergence for the standing
wave. Curvature-corrected reflection substantially reduced viscous torque in
solid rotation. Radial pressure errors and no-slip Couette wall torques remain
separate targets for further wall reconstruction and moving-wall validation.

The [sampled-wall extension](phase5/sampled_wall_study.md) connects the existing
mesh preprocessing to the reflected scalar stencils. It validates `SampledWall`
against an ellipse and measures sensitivity to mesh and SDF sampling resolution.
The [mesh curvature extension](phase5/mesh_curvature_study.md) also uses the
normal derivative to construct viscous images on smooth meshes. Corners and
independent wall motion remain outside the sampled-wall assumptions.

Before Phase 6, the [curved-wall discretization study](phase5/curved_discretization_study.md)
tests quadratic viscous consistency and centrifugal pressure extrapolation.
This gives a resolved pressure reconstruction control and distinguishes
remaining sampled geometry error from the first moment of the viscous stencil.

## Phase 6 — No-slip, moving walls and FSI

1. Extend the shared state construction to prescribed no-slip velocities.
   Validate shear, drag and decay against the [Stokes-mode case in PR #1421](https://github.com/trixi-framework/TrixiParticles.jl/pull/1421).
   Retain zero wall viscosity as a zero-drag control.
2. For moving free-slip walls reflect velocity relative to the wall, then add
   back the wall velocity. Include wall acceleration in pressure reconstruction.
   Compare the oscillating-wall amplitude, phase, work and clearance over multiple periods.
3. Test rigid and deformable coupling, including the [plate case in PR #1423](https://github.com/trixi-framework/TrixiParticles.jl/pull/1423).
   Verify equal-and-opposite interface forces, torque, energy transfer, load
   balance and deflection. Keep structural mass distinct from hydrodynamic
   quadrature weights.
4. Check interactions with free surfaces using [PR #1422](https://github.com/trixi-framework/TrixiParticles.jl/pull/1422)
   before extending filled-channel assumptions to partially supported boundaries.

**Phase 6 outcome:** the [wall-load and interface study](phase6/README.md)
validated prescribed no-slip images, translating-cavity force and work,
rigid and elastic interface force exchange, and the free-surface references.
Couette shear estimates improved, but the wall-pair torques remained low.
Rigid interface force closed to roundoff; angular balance did not. Keep these
load and work metrics in the performance and generalization checks.

## Phase 7 — Performance and GPU validation

- Profile neighbor search, image construction, density and pressure reconstruction,
  correction matrices, shifting and pair interactions separately. Check for
  duplicated neighbor traversals, memory traffic and allocations.
- Sweep `h/Δx = 1.3, 1.6, 2.0, 2.5` with uncorrected, gradient and mixed
  formulations. Include intermediate grids near target crossings. Use both the
  kernel-radius wall band and the fixed physical strip to avoid rewarding a
  change in the set of measured particles.
- Warm each specialization and measure at least five repetitions in randomized
  blocks. Separate setup from integration and exclude compilation, file I/O and
  plotting. Report medians, quartiles, accepted/rejected steps, RHS evaluations,
  allocations, peak memory and time per simulated time unit.
- Compare serial CPU, threaded CPU and supported GPU backends. Check Float32
  and Float64 accuracy, device adaptation, synchronization around timers,
  reproducibility, conservation and scaling with particle count.
- Report the cheapest measured grid reaching **≤5% initial wall-force error,
  ≤2% peak wall-normal velocity error and nonnegative sampled clearance**.
  Repeat with 20% and 10% peak wall-pressure limits and show full error–cost
  curves. Mark unmet targets and avoid extrapolating beyond measured grids.

**Phase 7 start:** the [CPU profiling pilot](phase7/README.md) compares three
backends on identical flow snapshots. Shifting, correction matrices and pair
interactions dominate the measured RHS costs. Retain the Phase 6 torque and
work comparisons when deciding whether an optimization is acceptable.

**Phase 7 CPU follow-up:** the [support and accuracy sweep](phase7/README.md#workaccuracy-results)
measured 144 configurations and timed 20 shortlisted cases. At the 10% peak
pressure limit, the fastest measured case is corrected WCSPH at 40² and
`h/Δx=2.0`. Paired snapshot profiles make the image terms a smaller cost than
shifting, correction and fluid pairs at 256². The load/work gate reproduced
Phase 6; GPU performance and precision comparisons remain pending.

## Continuous validation and PR checklist

| Level | Scope | Frequency |
| --- | --- | --- |
| Fast regression | Manufactured fields, 16² and 32² vortex, conservation, clearance, allocations | Every numerical PR |
| Convergence validation | 32², 64², 128², regular and perturbed cases, timestep checks | Nightly or before merge |
| Research benchmark | 256², full method matrix, work–accuracy comparison, CPU/GPU scaling | Milestones and releases |

Each numerical PR should include:

- [ ] A hypothesis, the baseline revision, affected operators and the exact configuration changes.
- [ ] Operator consistency errors, all adjacent convergence orders and the time-refinement check.
- [ ] Wall, interior and whole-domain velocity and pressure errors, including pressure oscillations.
- [ ] Conservation, sampled wall clearance, stability, failures and rejected steps.
- [ ] Runtime, allocations and cost at matched accuracy, with hardware and software versions.
- [ ] Reproduction commands, seeds, compact reference tables, plots and an archive link for raw results.
- [ ] A decision on whether the change is ready for general use, remains experimental or requires another control.

### Starting points in this checkout

- [Vortex setup and measurements](slip_wall_vortex.jl) and [validation runner](validation_slip_wall_2d.jl)
- [Manufactured tests and operator replays](investigation/experiments.jl)
- [Planar development driver](development.jl) and [reproduction commands](development_results/README.md#reproduce)
- [Study campaign runner](run_study.jl) and [offline convergence analysis](analyze_study.py)
- [Planar wall tests](../../test/validation/planar_free_slip.jl) and [investigation tests](../../test/validation/slip_wall_investigation.jl)
