# Phase 5: hydrostatic fluid load on a clamped elastic plate

This extends the existing [O’Connor and Rogers plate benchmark](https://doi.org/10.1016/j.jfluidstructs.2021.103312)
with the [coupling checks proposed on #1286](https://github.com/trixi-framework/TrixiParticles.jl/pull/1286#issuecomment-6057087241),
following the slip-wall (#1420), no-slip (#1421), and free-surface (#1422) phases.
`validation.jl` remains the original deflection validation. The new
`validation_plate_corrections.jl` reuses the example's fluid, structure, clamped ends,
side walls, physical parameters, and split structural integrator.

## Measurements

- **Two-sided interface load.** Evaluate the production fluid-from-plate and
  plate-from-fluid interactions independently on the same saved state. Multiply
  accelerations by each receiving particle's own mass, **including clamped structure
  particles**. `residual = ‖F_fluid + F_plate‖/(‖F_fluid‖ + ‖F_plate‖)` must be below
  `1e-10`. This checks interface exchange only: it excludes gravity, elastic forces
  and the side-wall forces. A small residual is not evidence that the load is accurate.
  Histories include signed downward plate and clamp loads. Compare the initial downward
  load to the nominal hydrostatic `ρ₀gHL`, with `H` half a spacing above the translated
  top row; this nominal scale uses the reference, not the compressed, density.
- **Fluid state.** Compare density and pressure to the hydrostatic profiles at the
  current particle heights. Integrate `dp/dd=ρ(p)g` with the example's exponent-7
  Cole EOS for WCSPH; use `ρ₀` and `ρ₀gd` for EDAC. Report relative discrete L2
  errors and mean fields. The hydrostatic profile is a reference, not an exact
  solution on a vibrating plate. Check WCSPH's pressure against its current density;
  EDAC's pressure is an independent state. No pressure offset is removed.
- **Structure.** Track vertical displacement of the same center material particle
  and compare the mean over `[0.25,0.30] s` with the example's small-deflection
  plate reference (`−7.04773e−5 m`). The comparison is blank for short runs or if
  the two endpoints were not sampled. For a full window the default regression
  ceiling is 6%; use `late_deflection_bound=nothing` to report without checking it.
  The startup deflection is a transient.
- **Declaration order.** Repeat mixed-gradient continuity and Shepard + mixed-gradient
  summation configurations with the fluid and plate interchanged in the system list.
  Use the same fixed outer step and physical output times. Check differences in the
  mean pressure (scaled by `ρ₀gH`), mean density (by `ρ₀`), and midspan deflection
  (by the static magnitude) across the entire history against `1e-6`.

Both solvers run with continuity and summation density. The latter crosses Shepard
off/on with mixed gradient correction off/on; continuity has no Shepard reset.
The selected gradient is applied both in the fluid and in the hydrodynamic dummy
models on the wall and plate; the structural smoothing kernel and material law are
unchanged. No particle shifting, pressure clipping or surface density calibration is
used. Each case is rebuilt from the example to avoid sharing its mutable solver caches.

## Reproduce

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "hydrostatic_water_column_2d")
runner = joinpath(dir, "validation_plate_corrections.jl")
# Short matrix; n denotes particles through the plate thickness, not fluid resolution.
trixi_include(@__MODULE__, runner; resolutions=(3,5), t_end=0.01)
# Longer deflection checks for the two baseline density formulations.
for (solver, mode) in ((:edac,:summation), (:wcsph,:continuity))
    trixi_include(@__MODULE__, runner; solvers=(solver,), density_modes=(mode,),
                  summation_shepard=(true,), resolutions=(3,), check_order=false,
                  t_end=0.3, output_directory=joinpath("out", "plate_late_$solver"))
end
trixi_include(@__MODULE__, joinpath(dir, "plot_plate_corrections.jl");
              summary_file=joinpath(dir,"correction_reference.csv"), save_figures=true)
```

Use the validation environment (`OrdinaryDiffEqLowStorageRK`, `CSV`, and `JSON`; `Plots`
for the optional plot). Results are in `out/fsi_plate_corrections/` by default, sampled
every `0.0025 s`. The runner writes a separate history for each case and saves the
summary as each case finishes. Use a fresh directory for each protocol.

## Reference results

The [reference CSV](correction_reference.csv) contains **32 startup runs** through
`0.01 s` (`n=3,5`, including eight reversed-order repeats) and **four longer runs**
through `0.30 s` (`n=3`). On the longer runs the absolute relative mean-deflection
errors were **4.23% → 3.82%** for WCSPH continuity, and **3.10% → 1.21%** for EDAC
summation when enabling mixed gradients. The latter uses Shepard in both runs.
The normalized interface-force imbalance stayed below `2.52e−15` across all 36 runs.

WCSPH summation is retained as a diagnostic: at `n=5` with Shepard + mixed gradients,
its initial load was **167%** of the nominal hydrostatic load and the pressure error
at `0.01 s` was **292%**, despite an interface residual below `1e-14`. Completion of
the short matrix does not establish long-time stability for that method. Measured on
`drafty_draft` at `c891aabea`, Julia 1.11.9, PointNeighbors 0.6.9, serial CPU.
