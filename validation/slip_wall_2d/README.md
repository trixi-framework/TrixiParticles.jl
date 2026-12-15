# Vortex between two free-slip walls

This is the slip-wall case in the [correction study roadmap](https://github.com/trixi-framework/TrixiParticles.jl/blob/9f76c3367e0dfb37a1090e4791f0b4472787d3e5/validation/corrections/README.md#L3-L5): periodic conditions → slip walls → no-slip walls → fluid–structure interaction.

## Reference and setup

The unit square is periodic in `x`, with stationary dummy-particle walls at `y=0,1`.
With `k=2π`, unit reference density and velocity, and `A=exp(-2νk²t)`, the
incompressible Taylor–Green solution in this orientation is

```math
v_x=A\sin(kx)\cos(ky),\qquad v_y=-A\cos(kx)\sin(ky),\qquad
p=\tfrac14 A^2\,[\cos(2kx)+\cos(2ky)].
```

The walls lie on symmetry planes: `v_y=0` and `∂v_x/∂y=0`, but `v_x` and `p` vary
along each wall. The test uses `AdamiPressureExtrapolation()` with `viscosity=nothing`
on the wall (free slip), and Adami viscosity **in the fluid**. Five layers of fixed
dummy particles cover the C6 support `2h=5Δx`. The periodic search box is extended
in `y` so its images do not connect the two walls.

At each resolution all configurations start on the same cell-centered lattice.
The default runner crosses WCSPH/EDAC with continuity/summation density and compares
gradient correction off/on for both fluid and wall. Summation always uses Shepard
density correction; WCSPH continuity uses Molteni–Colagrossi density diffusion.
EDAC starts with the analytical pressure; WCSPH initializes density (and particle
mass) using the inverse linear Cole equation of state. WCSPH summation recomputes
that density before evaluating pressure. All moving cases use integrated Sun shifting,
`ν=0.01`, `c=10`, and `Re=100` by default.

## Measurements

1. **Initial pressure force.** On a separate copy of the initial setup, set the
   velocity, shifting and viscosity to zero. Evaluate the production momentum RHS
   against `−∇p/ρ₀ = π(sin(4πx), sin(4πy))`. This includes the actual wall pressure
   extrapolation and, for WCSPH, the equation of state.
2. **Moving vortex.** Compare physical velocity and pressure with the analytical
   values at the current fluid particle positions. The wall band contains fluid
   particles less than one kernel radius from either wall; all others form the
   interior. Both near-wall velocity components use the analytical **vector** velocity
   norm of that band as denominator, not the small normal velocity alone. Subtract
   one mass-weighted pressure offset for the whole fluid before either regional
   pressure comparison. Errors are mass-weighted relative L2 norms. `min_clearance_dx`
   is the smallest signed fluid-to-wall distance over the saved times in units of `Δx`.

The reference is incompressible: coupled errors include finite-sound-speed and pressure
evolution effects, not just wall or gradient truncation. Wall and interior regions are
recomputed at each time and the wall band's physical width shrinks with refinement.

## Run and plot

From a Julia environment containing the checkout, `OrdinaryDiffEqLowStorageRK`, `CSV`,
and `Plots` (only needed for plotting):

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "slip_wall_2d")
trixi_include(@__MODULE__, joinpath(dir, "validation_slip_wall_2d.jl");
              resolutions=(16, 32, 64), output_directory="out/slip_wall_2d")
trixi_include(@__MODULE__, joinpath(dir, "plot_slip_wall_2d.jl"); save_figures=true)
```

The default run uses `(16, 32)` and saves 11 samples through `t=0.1`. `summary.csv`
records the two initial force errors, peak sampled flow errors, minimum clearance,
and one history filename per case. The plot reads the summary; `save_figures=true`
writes `slip_wall_errors.png`. To plot the [24 reference runs](validation_reference.csv)
without a solve, pass `summary_file=joinpath(dir, "validation_reference.csv")` to the
plot script. Use a fresh `output_directory` for different parameters.

The runner requires successful solves, finite metrics, and no wall crossing at the
sampled times. Across the default configurations the regression ceilings for peak
velocity errors are 0.05 for each near-wall component and 0.06 for the interior.
Peak pressure error ceilings are 1.0 at the wall and 0.95 in the interior; these
are coarse-run regression bounds, not design accuracy targets. Set `error_bounds=nothing`
to omit these numerical ceilings when exploring other parameters.

### Independent fluid and wall corrections

`gradients` selects the fluid correction. The default `wall_gradients=(:inherit,)`
matches it on the wall. Pass explicit choices to cross the two independently.
Each endpoint accepts `:none`, `:gradient`, `:mixed`, `:kernel` or `:blended`
(weight 0.5). The summary and the plot distinguish these pairs.

```julia
trixi_include(@__MODULE__, joinpath(dir, "validation_slip_wall_2d.jl");
              resolutions=(32, 64), density_modes=(:continuity,),
              gradients=(:none, :gradient), wall_gradients=(:none, :gradient),
              wall_depth=:auto, h_over_dx=2.5, reflect_viscosity=true,
              output_directory="out/slip_wall_endpoints")
```

`wall_depth=1` covers one kernel radius on either side. Use `2` to give the
dummy particles that contribute to fluid forces a full correction stencil.
`:auto` selects two radii for corrected dummies and one otherwise. Hold depth
fixed when isolating the effect of a gradient change. `reflect_viscosity=true`
enables the [planar viscous images](../../docs/src/systems/boundary.md#stationary-planar-free-slip)
while retaining Adami pressure extrapolation. For a separate WCSPH summation run
use `solvers=(:wcsph,)`, `density_modes=(:summation,)` and `dynamic_mass=true`
to test the experimental dummy mass predictor. Both planar options default to
`false` for the reference comparison.

### Reflected density and EDAC pressure compression

For EDAC continuity density, enable both `reflect_continuity` and `reflect_edac`.
For WCSPH continuity density, enable only `reflect_continuity`. The switches are
independent so the contribution of the EDAC pressure equation can be isolated.
The original CSV uses both switches off.

The following paired runs keep reflected viscosity, Adami pressure extrapolation,
standard diffusion, integrated Sun shifting and fluid-only gradient correction
in both cases. This isolates the effect of compression. Use a fresh output directory
per case:

```julia
for solver in (:edac, :wcsph), compression in (false, true)
    trixi_include(@__MODULE__, joinpath(dir, "validation_slip_wall_2d.jl");
                  solvers=(solver,), density_modes=(:continuity,), resolutions=(32, 64, 128),
                  gradients=(:gradient,), wall_gradients=(:none,), reflect_viscosity=true,
                  reflect_continuity=compression, reflect_edac=compression && solver === :edac,
                  output_directory="out/slip_$(solver)_compression_$(compression)")
end
```

| Grid | EDAC peak wall-normal error, off → on | EDAC peak wall-pressure error, off → on | WCSPH peak wall-normal error, off → on | WCSPH peak wall-pressure error, off → on |
| ---: | ---: | ---: | ---: | ---: |
| 32² | 1.044% → 0.491% | 22.74% → 19.05% | 0.998% → 0.587% | 22.48% → 19.24% |
| 64² | 0.482% → 0.189% | 8.65% → 5.45% | 0.531% → 0.178% | 8.48% → 6.16% |
| 128² | 0.218% → 0.091% | 4.38% → 2.52% | 0.243% → 0.072% | 4.25% → 2.79% |

In the separate manufactured compression test, the regular-lattice wall-density-rate
error at 128² fell from **14.60% to 0.129%**. The reflected operator's errors at
32², 64², 128² and 256² were 2.046%, 0.515%, 0.129% and 0.0323%, respectively,
matching the periodic stencil. In the moving vortex, the reflected case's adjacent
wall-normal orders are 1.38 and 1.06 (EDAC) and 1.72 and 1.32 (WCSPH). The
manufactured second-order result does not imply second-order flow convergence.

## Measured refinement

Near-wall errors with gradient correction on, seed-free lattice, 11 samples through
`t=0.1`. Force is the initial pressure acceleration error; normal velocity is the
maximum sampled component error defined above. Entries give `16² → 32² → 64²` (%).

| Solver / density | Initial wall force | Peak normal velocity near wall |
| --- | ---: | ---: |
| WCSPH / summation | 68.2 → 32.1 → 34.3 | 4.06 → 4.32 → 4.31 |
| WCSPH / continuity | 29.3 → 8.67 → 3.04 | 2.67 → 2.24 → 1.77 |
| EDAC / summation | 29.3 → 8.57 → 2.75 | 2.65 → 2.01 → 1.42 |
| EDAC / continuity | 29.2 → 8.57 → 2.75 | 2.65 → 2.01 → 1.44 |

At `64²`, enabling gradient correction reduced the peak near-wall normal velocity
error from 2.15% to 1.42% for EDAC summation and from 2.27% to 1.77% for WCSPH
continuity. For WCSPH summation it instead rose slightly (4.09% to 4.31%).
WCSPH summation did not improve its wall force between the finest two grids, even
though its interior force error fell from 22.0% to 6.03%. None of the 24 runs
crossed a wall at a sampled time. Measured on the #1293 solver (`c891aabea`),
Julia 1.11.9, PointNeighbors 0.6.9, serial CPU.
