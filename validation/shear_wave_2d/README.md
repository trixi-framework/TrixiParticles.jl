# 2D periodic decaying shear wave

On the periodic unit square, the analytical solution is
`vₓ = exp(-4π²νt) sin(2πy)`, `vᵧ = 0`, `ρ = 1`, and `p = 0`.
The velocity is divergence-free and its advective acceleration vanishes, so the
solution describes purely viscous decay even at finite sound speed.

## Setup

All four configurations start from the same seeded, relaxed particle layout and use
Wendland C6 with `h = 2.5Δx`, gradient correction, Adami viscosity, and standard
integrated Sun shifting. Both EDAC configurations use `alpha = 0.5`.

| Solver | Summation density | Continuity density |
| --- | --- | --- |
| WCSPH | Shepard correction | Molteni–Colagrossi density diffusion (`delta = 0.1`) |
| EDAC | Shepard correction | No density diffusion |

The defaults are `32²` particles, seed `1234`, `ν = 0.01`, sound speed `10`, and
`t_end = 0.2`. The runner limits the time step using both acoustic and viscous bounds.

## Run and plot

- `validation_shear_wave_2d.jl`: runs WCSPH and EDAC and checks their errors.
- `shear_wave.jl`: analytical solution, setup, and error calculations.
- `plot_shear_wave.jl`: plots the amplitude and errors from the saved histories.

From the repository root in an environment with the validation dependencies:

```julia
using TrixiParticles
case_dir = joinpath(validation_dir(), "shear_wave_2d")
include(joinpath(case_dir, "validation_shear_wave_2d.jl"))
trixi_include(@__MODULE__, joinpath(case_dir, "plot_shear_wave.jl"); save_figures=true)
```

Use `trixi_include` for the runner to override parameters such as `resolutions`,
`solvers`, `density_modes`, `t_end`, or `output_directory`. Results go to
`out/shear_wave_2d/` by default: one `history_<solver>_<density_mode>_<resolution>_<seed>.csv`
per run and a `summary.csv`. The plot script requires `CSV` and `Plots`;
`save_figures=true` writes a PNG.

## What constitutes a pass?

Each configuration must reach the final time and satisfy these time-RMS limits for the
default case:

| Metric | WCSPH summation | WCSPH continuity and both EDAC configurations |
| --- | ---: | ---: |
| Relative shear amplitude error | `0.001` | `0.001` |
| Relative L2 physical velocity error | `0.012` | `0.001` |
| Transverse velocity RMS relative to exact velocity RMS | `0.009` | `0.0003` |
| Absolute pressure RMS, including any spatial mean | `0.035` | `0.002` |

WCSPH summation has wider limits because its equation of state turns errors in the
summed density directly into pressure errors, which can drive transverse motion.
For other settings, pass `error_bounds` keyed by `(solver, density_mode)` or use
`error_bounds=nothing` to report the errors without checking the default bounds.

See the [archived shear-wave study](https://github.com/trixi-framework/TrixiParticles.jl/tree/489258db91ed0da8829de8a4fa71f9c4f503eca8/validation/shear_wave_2d)
for the experimental shifting comparisons and diagnostic scripts.
