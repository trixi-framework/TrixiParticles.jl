# Extract the solver changes from the correction consistency study

## Current cleanup plan for #1286: ship both validation cases

Use the full study at `489258db9` against #1293 at `c891aabea` as the archival
snapshot. The mergeable PR should keep the **periodic correction consistency**
and **2D decaying shear-wave** cases. Follow `validation/poiseuille_carreau_2d/`
as the structural reference: a case directory, one `validation_<case>.jl`
entry point, a short README explaining the reference, parameters, run command,
outputs and pass criteria, and a separate plot script for manual use. Add small
`@trixi_testset` blocks in `test/validation/validation.jl` that invoke each runner
through `trixi_include` with reduced settings and temporary output directories.

| Case | Keep and adapt for `main` | Numerical regression |
| --- | --- | --- |
| Periodic correction consistency (`validation/corrections/`) | Keep `validation_corrections.jl` and `convergence.jl`. Expose the dimension and resolutions as `trixi_include` overrides. Keep the CSV/report and a simple optional plot of operator errors; remove embedded HTML/Base64 downloads and report-rendering checks. | Cover periodic seams in 1D/2D/3D, representative correction error scaling, and near-zero constant-pressure acceleration on supported configurations. |
| 2D decaying shear wave (`validation/shear_wave_2d/`) | Keep `validation_shear_wave_2d.jl`, the analytical solution and setup in `shear_wave.jl`, a small supported WCSPH/EDAC configuration list, CSV histories, and a simple optional plot. Use deterministic initial conditions and supported solver options (e.g. standard Sun shifting). Remove the research method matrix, projection probes, tracer exports, and TGV-specific comparisons from the maintained runner. | Run a short coarse case for WCSPH and EDAC. Check completion and errors in the shear amplitude, physical velocity, spurious transverse velocity, and absolute pressure against the analytical solution. Establish bounds on the retained configurations; the current projected-WCSPH bounds do not automatically apply to standard Sun. |

- Keep Taylor–Green under `validation/taylor_green_vortex_2d/` using #1418's
  existing runner and the normal validation testset. Fold in any essential
  correction comparison there; archive the separate TGV refinement harness.
- Archive the projection and local shifting speed experiments, Shepard transport
  diagnostics, rotating-core comparisons, transverse-work/scale audits, startup
  mass fitting, pressure-rate preparation, and reference-volume reconstruction
  together with their research tests and results. Remove their includes from CI
  and from the two maintained entry points.
- Keep both validation NEWS entries. Restore the maintained correction docs and
  API reference; replace the long results page and report with short case docs
  and links to the pinned study, preserving the provenance of published figures.
- Before retargeting to `main`, verify that the prerequisite solver PRs have
  landed, inspect the diff against current `main`, run both reduced validation
  cases and the existing Taylor–Green check, and check docs links.

## Historical solver extraction plan

**Goal:** [#1286] measures the correction methods. Each solver change belongs in the PR
that owns the behavior, together with its unit regression, method documentation, and
applicable NEWS entry.

Use the published study head `bfcd099be` and its `drafty_draft` base `4ed48ddba`
([#1293]) as the reference. Their diff touches 11 files under `src/` and 8 unit-test
files. Comparing with `main` or #1285 would also count work already integrated into #1293.

## 1. Move correction-specific changes to their predecessors

| Destination | Changes to move together | Review check |
| --- | --- | --- |
| [#1292] — Shepard density | Move the one-pass Shepard explanation from `src/general/corrections.jl` and the stretched-lattice regression from `test/general/corrections/shepard.jl`. Use `correction=` on this layer and migrate the test to `density_correction=` at [#1285]. | Show that normalization retains the raw summation bias on a uniform stretched lattice. |
| [#1290] — gradient matrices | Move the per-particle reduction for assembling the ordinary gradient moment matrix. | Compare against direct assembly on regular and singular stencils; preserve the existing fallback. |
| [#1288] — mixed correction | Move the fused coefficient and matrix assembly, `weighted_displacement` cache, normalization fallback, and dummy-boundary update. | Compare against the two-pass calculation, including coincident particles, boundary caches, and Float32. |
| [#1289] — conservative pair pressure | Move `momentum_gradients`, the pressure overload accepting the second gradient, the WCSPH and EDAC call sites, and the endpoint regression currently in `test/general/corrections/mixed.jl`. | With equal kernels and smoothing lengths, share the radial evaluation but apply each endpoint's own correction. Check the unequal-smoothing-length fallback and pair momentum. |
| [#1359] — corrected fluid operators | Use the raw radial gradient for Sun's geometric shift. Reuse an available neighbor gradient for reciprocal fluid viscosity. | Compare the shift with an independent sum. Check that the supplied viscous gradient still gives the same force after changing the neighbor's cache. |

[#1289] supplies the second endpoint gradient; [#1359] owns its use in `momentum_viscosity`
and the fallback when no gradient is supplied. [#1293] combines the two PRs for testing only.

## 2. PR bases for the remaining changes

**Open two new PRs, both from and against `main`.** Use `35f7e8724...053c052cd`
([#1293] → [#1286]) as the inventory of hunks to extract. Both PRs must build and pass
their tests on `main` alone (currently `710632ee7`). Only `svchb`-authored PRs are part
of this plan; #1293 tests the combined result.

| New PR | Scope | How to review it |
| --- | --- | --- |
| **A. Kernel, viscosity, and Taylor–Green baseline** | Add 1D Wendland C6. Bound the physical-viscosity denominator below by `εh²` for Morris, Adami, SGS, and Carreau–Yasuda. Fix the example's acoustic timestep; bring over its seeded relaxation, layout defaults, solver controls, and the existing Taylor–Green validation driver's layout selection. | Use separate commits for the kernel, viscosity law, and example. Check kernel normalization and derivatives; compare ordinary and near-coincident viscous pairs with the formula. Check the acoustic and viscous timestep limits, deterministic relaxation, and legacy `perturb_coordinates` overrides. |
| **B. Sun shifting and EDAC transport** | Fix EDAC at `alpha=0`, add constant-preserving continuity and pressure transport along the shifted trajectory, and reduce EDAC neighbor contributions locally. Use standard Sun shifting. | Test uniform density and affine pressure with a nonzero shift, and accumulation into a nonzero RHS. Benchmark the reduction with identical equations and states. |

**How to keep both PRs independent:** On PR B, use `main`'s existing EDAC momentum
call inside `mapreduce_neighbor`. The raw summation-density projection and the local
strain and pair-separation speed comparisons belong to the validation experiment in
#1286. On PR A, use the example API available on `main`;
the relaxation helper already has a 2D C6 kernel there.

**Use existing PRs for the few lines specific to the correction stack.** When refreshing
[#1285], wire the example's `density_correction` and `gradient_correction` keywords and
test the combined configuration. In [#1289], retain the shared endpoint gradients when
adapting its EDAC call to the new loop. In [#1359], tighten its manufactured-viscosity
assertion once it includes the new denominator. If an owning PR has already merged,
include those lines in A or B using the updated `main` API.

## 3. Restack and verify

1. **Start A and B on current `main`.** Review A first for the benchmark setup; B can
   proceed in parallel. Each carries its own method docs, regression tests, and NEWS.
2. **Extract by hunk using the pinned diff.** Commits `9f76c3367`, `ba459b4a4`, and
   `ff5dca136` mix solver, example, and validation work. In particular, split
   `shifting_techniques.jl` and the EDAC RHS by behavior. Run each regression on its
   destination branch before propagating it.
3. **Test the combination.** Bring A, B, and the refreshed correction PRs into #1293,
   then sync #1286. Keep study figures, benchmark protocols, and links to the study-only
   documentation anchors in #1286. Solver docstrings can keep the existing `corrections`
   anchor on `main`.
4. **Retain the reproducible study in #1286:** keep the periodic operator, Taylor–Green,
   and shear-wave runners, diagnostics, plots, and reduced validation tests. Label startup
   mass fitting and pressure-rate preparation as benchmark controls. Treat the optional
   `tgv_reference_problem` and its results as a separate experiment within the study.

### Acceptance checks

- On the restacked #1286 branch, with `origin/drafty_draft` current, the following must
  exit successfully with no diff:

  ```sh
  git diff --exit-code origin/drafty_draft...HEAD -- src/ examples/ test/general/ test/schemes/ test/systems/
  ```

- Rerun the reduced periodic operator, Taylor–Green, and shear-wave cases with the same
  seeds and settings as `bfcd099be`. Compare numerical results before updating the PR
  description and figures; record and explain any differences.

## Section 1 verification (2026-12-10)

The predecessor changes are published in #1292 (`7dd44e849`), #1290 (`26483e981`),
#1288 (`8eda32ebb`), #1289 (`e3f8345c8`), and #1359 (`3ee423213`). The stack refresh
also went through #1284 (`0d0e3602a`), #1291 (`38a012181`), and #1285 (`4c3d8572a`).
The independent-correction API regression uses the split keywords starting at #1285.
#1359 publishes the viscosity change and regression in `3ee423213`. Its focused suites
passed 164/164 checks. #1293 integrates that source head at `35f7e8724` (193/193
combined pressure/viscosity checks). The synced #1286 head is `053c052cd`; its solver,
examples, and validation trees are identical to the verified study at `00ee3a3f9`.

At that checkpoint, the `src/`, `examples/`, and `validation/` Git trees were byte-identical to
`bfcd099be`. The reduced runs used Julia 1.11.9, PointNeighbors 0.6.9, one thread,
`-O1`, bounds checks, and seed 1234 for both moving-particle studies:

| Before/after comparison | Result |
| --- | --- |
| Periodic operators: 1D and 3D at N=12,16; 2D at N=12,24,48 | All 441 measurements matched exactly. |
| Taylor–Green: 32², 18 configurations, through one energy half-life | All 54 history rows and 18 summaries matched, including accepted step counts. |
| Shear wave: 32², projected WCSPH, EDAC summation, and mixed EDAC continuity through t=0.2 | All 123 history rows, summaries, probes, and tracers matched. |

Across all 11 CSVs, all 653 rows matched field-for-field, excluding only
`first_solve_seconds`. The targeted CPU suites passed 53,826 assertions summed across
the tested PR layers (some regressions were deliberately run on multiple layers).

## Section 2 verification (2026-12-10)

Both production PRs target `main` (`710632ee7`):

| PR | Head | Local verification |
| --- | --- | --- |
| [#1418] — kernel, viscosity, and Taylor–Green baseline | `648604e71` | 1,249/1,249 kernel, viscosity, initialization, timestep, and example checks. Includes relaxation on coarse periodic grids. |
| [#1419] — Sun shifting and EDAC transport | `100e82be0` | 228/228 shifting and EDAC checks both before and after the loop reduction. |

On one pinned CPU thread, median EDAC interaction time at 48² went from 16.09 to
15.16 ms with summation density, and from 18.13 to 16.86 ms with continuity density.
Both versions allocated zero bytes per call; every acceleration, pressure, and density
entry agreed to within 5.7e-14. See #1419 for the measurement setup.

The refreshed heads are #1289 (`97e1c4267`), #1285 (`ff21cbc25`), and #1359
(`4c3d54458`). #1293 (`d4bb3b8e1`) integrates them for testing. The production
and unit-test paths in the acceptance command above have **no diff** against #1286
(`4a1c91a67`). The final study rerun reproduced all **653 rows across 11 reference
CSVs** from `bfcd099be`, including accepted step counts, excluding only wall-clock time.
The existing figures did not need regeneration.

### Scope update: validation-only summation-density projection

[#1419] at `76270d7c3` removes `density_neutral_iterations`, its workspace, and the
projection solve from the production Sun technique. The standard EDAC and shifting
suites passed (209 assertions); shared local speeds are now tested with continuity
density. Six additional checks confirmed the three Sun constructors reject the removed
keyword and return only the velocity cache.

[#1286] at `3e3c638ae` owns the projected Sun experiment and its periodic/fixed-wall
regression in `validation/general/projected_sun.jl` and `test/validation/projected_sun.jl`.
It targets #1293 at `8f5a168e1` with no production or unit-test diff. All 653 reference
CSV rows matched again (excluding wall-clock time); reduced projected WCSPH and EDAC
Taylor–Green and rotating-core results also matched the previous study head.

**Final scope:** [#1419] at `997e6e017` also removes the two local speed variants. The
continuity-density comparisons used standard Sun shifting; they did not demonstrate a
need for the summation-density controls. All 169 focused production checks pass.
[#1286] at `589f09ed9` keeps all three controls under `validation/general/` and targets
#1293 at `809d56268`. Across reduced Taylor–Green, shear-wave, and rotating-core runs,
all 63 rows in 19 CSVs matched `3e3c638ae` apart from wall-clock timing.

[#1285]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1285
[#1286]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1286
[#1288]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1288
[#1289]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1289
[#1290]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1290
[#1292]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1292
[#1293]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1293
[#1359]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1359
[#1418]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1418
[#1419]: https://github.com/trixi-framework/TrixiParticles.jl/pull/1419
