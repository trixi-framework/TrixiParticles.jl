# Phase 4: a free surface under gravity

These two 2D cases follow the slip- and no-slip-wall validations (#1420, #1421).
The unit column is periodic in `x`, has a stationary Adami pressure-extrapolating
bottom, and is open to the atmosphere at the top. There are **no top particles**,
no surface tension, and no particle shifting. The material surface is allowed to
move. Both cases use `g=1`, `ρ₀=1`, `c=10`, a regular initial grid, Wendland C6 at
`h=2.5Δx`, and Monaghan artificial viscosity (`α=0.02`, `β=0`).

## Hydrostatics

`validation_free_surface_2d.jl` compares WCSPH and EDAC, continuity and summation
density, with gradient correction off/on. Summation always uses Shepard correction.
With depth `d=max(1−y,0)`, EDAC is initialized with `ρ=1`, `p=gd`; WCSPH uses the
hydrostatic solution for its linear Cole EOS: `ρ=exp(gd/c²)`, `p=c² expm1(gd/c²)`.
Negative WCSPH pressures are clipped at atmospheric pressure for both density modes;
density errors are reported separately. EDAC does not subtract a pressure reference.
All comparisons retain the atmospheric datum: no mean pressure offset is removed.

The initial acceleration should vanish. Report the mass-weighted RMS residual divided
by `g` for material particles initially within one support radius of the surface and for
the bulk (more than one radius from either boundary). Histories track the same groups,
pressure errors relative to `ρ₀gH`, density errors relative to `ρ₀`, spurious speed
relative to `√(gH)`, and top-row mean height plus `Δx/2`. The runner checks completion,
finite values, positive density and bottom clearance at sampled times. The default
peak ceilings for surface pressure, density, speed and height change are 0.18, 0.14,
0.065 and 0.006 respectively. Set `error_bounds=nothing` for alternate protocols.

## Standing gravity wave

`validation_gravity_wave_2d.jl` uses continuity density and initializes a flat surface
at the maximum-velocity phase of a small standing wave. For `k=2π`, `a=0.01`, and
`ω²=gk tanh(kH)`, linear finite-depth theory gives `η=a cos(kx) sin(ωt)` and the
initial velocity `aω/sinh(kH) (−sin(kx)cosh(ky), cos(kx)sinh(ky))`. The numerical
bottom is impermeable with free slip. At the top **particle row**, initially
`y₀=H−Δx/2`, the expected displacement amplitude is `a sinh(ky₀)/sinh(kH)`, not `a`.
Fit the vertical displacements against `cos(kx₀)` using the material labels. Follow
the rise to the first crest (`t=π/(2ω)`); `max_error` is the maximum sampled difference
from the reference divided by this row's analytical crest amplitude. The default
regression limit is `0.12`. The comparison includes finite-amplitude, weak-compressibility
and artificial-viscosity effects; it is not an exact solution of the discrete solver.

## Reproduce

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "free_surface_2d")
trixi_include(@__MODULE__, joinpath(dir, "validation_free_surface_2d.jl"); resolutions=(16,32,64))
trixi_include(@__MODULE__, joinpath(dir, "validation_gravity_wave_2d.jl"); resolutions=(16,32))
trixi_include(@__MODULE__, joinpath(dir, "plot_free_surface_2d.jl"); save_figures=true)
```

Use an environment with `OrdinaryDiffEqLowStorageRK`, `CSV` and (to plot) `Plots`.
The runners write per-case histories and `summary.csv` into `out/free_surface_2d/`
and `out/free_surface_wave_2d/`. Use new output directories when changing settings.
The plot also accepts `hydrostatic_file` and `wave_file` pointing to the two reference CSVs.

**Measured results** on `c891aabea` (Julia 1.11.9, PointNeighbors 0.6.9, serial CPU):

- [24 hydrostatic runs](validation_reference.csv), through `t=0.1`: at 64² WCSPH
  continuity with gradient correction had peak surface pressure error **0.74%**
  of the bottom pressure scale. WCSPH summation had **8.49%**, despite only
  **0.35%** change in mean surface height. Near-surface density error with summation
  was about **11.4%** in both solvers. A quiet-looking interface is not a pressure test.
- [8 standing-wave runs](wave_reference.csv): at 32², with gradient correction,
  WCSPH reached **96.5%** and EDAC **95.7%** of the analytical top-row crest. Without
  gradient correction the corresponding ratios were **105.8%** and **105.5%**.
