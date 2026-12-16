# Phase 3: tangential momentum loss at stationary no-slip walls

This follows the [free-slip case (#1420)](https://github.com/trixi-framework/TrixiParticles.jl/pull/1420).
On the unit channel, periodic in `x`, set `uₓ(y,0)=sin(πy)`, `uᵧ=0`, `p=0`, `ρ=1`.
Advection and compression vanish. The no-slip Stokes solution is
`uₓ(y,t)=exp(−νπ²t) sin(πy)`: velocity vanishes at each solid wall, the velocity
gradient there is nonzero, and the walls remove tangential momentum. Per unit
periodic length the total initial drag on the fluid is `−2νπ`.

The runner uses five stationary dummy layers per wall, Adami pressure extrapolation
and **Adami viscosity on the wall as well as in the fluid**. The kernel is Wendland
C6 at `h=2.5Δx`, `ν=0.1`, `c=10`. It compares WCSPH and EDAC, continuity and
summation density, with gradient correction off/on for both fluid and wall.
Summation uses Shepard correction; WCSPH continuity uses Molteni–Colagrossi
diffusion. All cases use the same cell-centered grid and integrated Sun shifting.

## Run

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "no_slip_2d")
trixi_include(@__MODULE__, joinpath(dir, "validation_no_slip_2d.jl"); resolutions=(16,32,64))
trixi_include(@__MODULE__, joinpath(dir, "plot_no_slip_2d.jl"); save_figures=true)
```

Use an environment with `OrdinaryDiffEqLowStorageRK`, `CSV`, and (for plotting) `Plots`.
By default the runner uses `16²` and `32²`, writes per-case histories and `summary.csv`
in `out/no_slip_2d/`, and samples 11 times through `t=0.25`. Use a fresh
`output_directory` for a different protocol. Set `summary_file=joinpath(dir,
"validation_reference.csv")` on the plot script to plot the [recorded runs](validation_reference.csv).

`drag_ratio` uses only the initial fluid–wall RHS divided by the analytical wall
force. The test removes the wall viscosity as a negative control: the tangential
drag then vanishes. The two velocity errors are peak mass-weighted relative L2
errors in the one-support-radius wall band and its complement, evaluated at the
current particle positions. `momentum_error` is the peak absolute difference between
the measured momentum fraction `Pₓ(t)/Pₓ(0)` and `exp(−νπ²t)`.

## Reproducible result

Across all eight setups the initial drag was **97.89–97.90%**, **98.51–98.52%**,
and **98.66–98.68%** of the analytical value at `16²`, `32²`, and `64²`, respectively.
At `64²`, peak wall-band velocity error was **0.48–0.53%**. The band shrinks with
refinement and its exact velocity tends to zero; its relative error need not decrease
along with the absolute error. Default regression ceilings are `0.008` wall and
`0.004` interior velocity error and `0.002` momentum-fraction error. A run must also
finish with finite metrics, drag opposing the flow, and nonnegative sampled wall
clearance. `error_bounds=nothing` skips the numerical ceilings for other protocols.

Reference: `drafty_draft` at `c891aabea`, Julia 1.11.9, PointNeighbors 0.6.9,
serial CPU, `-O2`. This is a wall-shear benchmark; it makes no convergence claim
for a free surface or for a moving solid.
