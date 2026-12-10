# 2D periodic decaying shear wave

This case checks whether SPH reproduces viscous decay without generating transverse
motion or pressure in an initially unidirectional flow. It has an analytical reference
at the sound speed of the simulation, so refinement does not encounter the
incompressible-reference mismatch of the Taylor–Green vortex.

## Reference and setup

On the periodic unit square, the initial velocity is `v = (sin(2πy), 0)` with unit
density and zero pressure. The exact solution for kinematic viscosity `ν` is

```math
v_x(y,t) = A(t)\sin(2\pi y), \qquad A(t)=e^{-4\pi^2\nu t}, \qquad
v_y = 0,\quad \rho=1,\quad p=0.
```

There is no advection of momentum across streamlines: the only nonzero acceleration
is `ν ∂²v_x/∂y²`. The pressure gradient vanishes for both the linear WCSPH equation of
state and the EDAC pressure evolution. The default sweep uses `ν=0.01`, `c=10`, Adami
viscosity, and Wendland C6 at fixed `h/Δx=2.5`. At each of `64²`, `128²` and `192²`
particles, all four methods start on the same relaxed cloud (seed 1234) with equal
masses. All use one-pass Shepard summation density and gradient correction:

| Runner method | Pressure formulation | Particle shifting |
|:--|:--|:--|
| `:sun` | WCSPH | Standard Sun, speed 1 |
| `:auto` | WCSPH | [Validation-only pair-separation speed](../general/local_sun_speed.jl) |
| `:projected` | WCSPH | Sun, speed 1, five iterations of the [validation-only projection](../general/sun_shifting.jl) |
| `:edac` | EDAC, `α=0.5` | Standard Sun, speed 1 |

## Run and plot

From the repository root, use a Julia environment containing `TrixiParticles`,
`OrdinaryDiffEqLowStorageRK` and `CSV`, plus `DataFrames` and `Plots` for postprocessing:

```bash
julia -t 4 --project validation/shear_wave_2d/validation_shear_wave_2d.jl
julia --project validation/shear_wave_2d/plot_shear_wave.jl
```

For a single checked configuration:

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "shear_wave_2d", "validation_shear_wave_2d.jl")
trixi_include(Main, runner; resolutions=(64,), methods=(:edac,),
              output_directory=joinpath("out", "shear_wave_edac"))
```

The runner writes `summary.csv` and one `history_<method>_<N>_<seed>.csv` per solve
to `out/shear_wave_2d/` by default. `tracers_*.csv` measures density along exact material
trajectories; `probe_*.csv` records the projected shift on frozen states. Use distinct
output directories for separate runs. Pass an output directory to the plot script to
read a different sweep, including the saved research runs in
`out/corrections_periodic/shear_wave/`. The plotter writes `shear_decay.png` (measured and
exact amplitudes, amplitude deviation, velocity, transverse-velocity and pressure-error histories
on each grid), `shear_wave.png` (refinement), `shear_refinement.csv` (errors and adjacent
observed orders) and, when probes are available, `shear_projection.png` (density-rate
diagnostics). Use `plot_seed` and `plot_dt_scale` via `trixi_include` to
select a non-default repeat.

## Comparison with the leading Taylor–Green methods

```bash
julia -t 4 --project validation/shear_wave_2d/compare_tgv_methods.jl
julia --project validation/shear_wave_2d/plot_shear_wave.jl
```

This measurement sweep transfers the leading velocity **and** pressure configurations
from the `192²` Taylor–Green results, plus the near-tied Shepard variants and the five
shifting alternatives from its WCSPH shifting panel. There are 19 distinct configurations
at each of `32²`, `64²`, `128²` and `192²`. The seed, relaxed layout, physical viscosity,
sound speed, fixed `h/Δx`, end time and sampling cadence are common to every run.

| Panel | Methods compared |
|:--|:--|
| EDAC, summation density | No correction; gradient; mixed; Shepard + gradient |
| EDAC, continuity density | No correction; gradient; mixed |
| WCSPH, continuity density | No correction; gradient; mixed |
| WCSPH, summation density | No correction; Shepard; Shepard + gradient; Shepard + mixed |
| WCSPH, summation density, Shepard + gradient fixed | Standard Sun; local strain `C=3.6`; pair separation `:auto`; Adami TVF (`p_b=ρ₀c²`); projected Sun (2 and 5 iterations) |

**No correction** means neither density normalization nor gradient correction, with
standard Sun shifting still active. In the first four panels Sun's speed is 1. WCSPH
continuity uses Molteni–Colagrossi density diffusion (`δ=0.1`), as on Taylor–Green;
EDAC uses `α=0.5`. The WCSPH Shepard + gradient curve is shared between the last two
panels. Curves use the Taylor–Green colors and line styles, common axes within each metric,
and a `1/N` guide on refinement plots. Pressure here is absolute RMS **including the mean**;
its analytical value is zero. Summed-density directional rates are left blank for
continuity runs; Shepard rates are reported only when Shepard is applied. The comparison
sweep records measurements without imposing the four-method regression bounds below.

At `192²`, the lowest measured time-RMS velocity error within each formulation was:

| Formulation | No correction, standard Sun | Best tested configuration | Velocity error | Absolute pressure RMS for that configuration |
|:--|--:|:--|--:|--:|
| EDAC, summation | 0.00627% | Shepard + gradient | 0.00569% | 0.0000738 |
| EDAC, continuity | 0.00628% | Gradient | 0.00515% | 0.0000734 |
| WCSPH, continuity | 0.00627% | Gradient | 0.00519% | 0.0000602 |
| WCSPH, summation | 0.369% | Shepard + gradient, projected Sun (2) | 0.123% | 0.00853 |

For EDAC summation the uncorrected pressure RMS was 0.00145, about 20 times the
Shepard + gradient value, even though the velocity curves almost overlap. For WCSPH
summation, standard Sun with Shepard + gradient gave 0.279% velocity error. The
two-iteration projection outperformed five iterations (0.130%) on this shear wave;
their ranking was reversed on Taylor–Green. These comparisons use absolute pressure
error and a single matched particle seed.

## What constitutes a pass?

The solver must reach `t=0.5` and return all 201 requested samples. Errors compare the
**physical velocity at current particle positions** against the analytical field. The
measured amplitude is the mass-weighted least-squares coefficient of `sin(2πy)`.
Velocity, amplitude and transverse-velocity errors are relative to the exact wave;
pressure is an **absolute RMS including the mean**, since the reference is zero.
Spatial norms are mass weighted and then averaged in time by trapezoidal integration
of their squares.

The default time-RMS regression limits apply to the setup and resolutions above:

| Formulation | Relative velocity | Relative amplitude | Relative transverse velocity | Absolute pressure |
|:--|--:|--:|--:|--:|
| WCSPH | 0.60% | 0.05% | 0.50% | 0.030 |
| EDAC | 0.11% | 0.04% | 0.015% | 0.00060 |

The runner raises an error naming the method, grid and failed metric. For a different
regime, supply `error_bounds` keyed by method (velocity limits as fractions) or
`error_bounds=nothing` for measurement only. CI runs a shorter `32²` case for both
solvers with its own coarse-grid limits. The limits test accuracy, not a prescribed
convergence order.

For comparison, the seed-1234 reference sweep gave these time-RMS velocity errors:

| Method | `64²` | `128²` | `192²` |
|:--|--:|--:|--:|
| `:sun` | 0.501% | 0.321% | 0.279% |
| `:auto` | 0.387% | 0.221% | 0.171% |
| `:projected` | 0.336% | 0.170% | 0.130% |
| `:edac` | 0.0832% | 0.0138% | 0.00569% |

For the seed and timestep controls, pressure-force budget and spatial-scale diagnostics,
see the [periodic correction study](../corrections/README.md#decaying-shear-wave-pressure-and-the-projection-target).
The optional [work](audits/audit_shear_wave_work.jl) and [scale](audits/audit_shear_wave_scales.jl)
audits and their plotters live in `audits/` and use the same shear-wave setup as the regression runner.
