# Periodic SPH correction consistency

This case measures local SPH operator errors on a periodic unit line, square, or cube.
It uses a uniform lattice with `N` particles per axis, the Wendland C6 kernel, and
`h = 2Δx`. No time integration is involved. A converging gradient on this lattice
does not imply the same convergence order for a flow with moving particles.

## Reference

The manufactured scalar field is `2 + sin(2πx)`, plus `0.5 cos(2πy)` in 2D and 3D
and `0.25 sin(2πz)` in 3D. The runner compares SPH interpolation, density, gradients,
and pressure acceleration with their analytical values. It also checks the response
to constant pressure, for which the acceleration should vanish.

## Run and plot

- `validation_corrections.jl`: entry point; defaults to 2D.
- `convergence.jl`: manufactured fields and numerical error calculation.
- `plot_correction_results.jl`: plots selected error curves from the saved CSV.

From the repository root in an environment with the validation dependencies:

```julia
using TrixiParticles
case_dir = joinpath(validation_dir(), "corrections")
trixi_include(@__MODULE__, joinpath(case_dir, "validation_corrections.jl");
              dimension=3, resolutions=(12, 16, 24))
trixi_include(@__MODULE__, joinpath(case_dir, "plot_correction_results.jl");
              dimension=3, save_figures=true)
```

The runner writes `correction_convergence.csv` and `correction_convergence.md` under
`out/corrections_periodic/<dimension>d/` by default. Errors are relative L2 norms
except for the constant-pressure response, which is an absolute RMS acceleration.
The plot script requires `CSV` and `Plots`; `save_figures=true` writes a PNG.

The reduced regression checks periodic neighbor wrapping in all dimensions,
near-second-order scaling for selected corrected operators, and constant-pressure
acceleration below `1e-12` for the tested configurations.

The [archived research study](https://github.com/trixi-framework/TrixiParticles.jl/tree/489258db91ed0da8829de8a4fa71f9c4f503eca8/validation/corrections)
contains the moving-particle comparisons and their original setup and results.
