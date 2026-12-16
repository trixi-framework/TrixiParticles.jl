# Phase 5 follow-up — Curvature-aware free slip on smooth meshes

Use the [sampled-wall setup](../../../docs/src/systems/boundary.md#geometry-driven-free-slip)
with `SampledWall(sdf; curvature=true)` and fluid `ViscosityAdami`. The geometry
comes from the same preprocessing normals as the [normal-only study](sampled_wall_study.md).
Curvature is opt-in. The model assumes a stationary smooth wall with a unique
closest point within the support band.

[Ellipse](curvature_results/ellipse.csv) · [Sphere](curvature_results/sphere.csv) ·
[Moving sphere](curvature_results/moving.csv) · [Orders](curvature_results/orders.csv)

## Reflection map

With fluid-positive distance `d` and inward unit normal `n`, reflect the source
position as `x* = x − 2dn`. Differentiate the normalized, weighted normal
interpolation at the source. Project that derivative onto the tangent plane
in both slots and symmetrize it to estimate `B = Dn`. The normal difference
quotient is evaluated on the parallel surface through the fluid particle,
so for an exact sphere `B = −(I − nnᵀ)/r` at the source radius `r`.

The tangent stretch `A = I − 2dB` maps the tangential velocity; the normal
component changes sign. The image volume is the source volume multiplied by
`det(A)`. The mesh viscous stencil applies this determinant as a multiplier on
the image pair contribution; the existing analytic radial reference applies
it to the image mass in Adami's pair coefficient. An invalid or folded local
stretch is rejected rather than giving a negative quadrature weight. The
normal interpolation and stretch are cached from the current fluid state per
RHS stage. Use normalized, consistently oriented mesh normals and keep the
support smaller than the reach of the surface.

## Frozen operators

In the ellipse, the manufactured velocity is divergence-free, tangent to the
ellipse and satisfies zero tangential strain traction on its surface. The
comparison uses the vector Laplacian of the polynomial velocity, evaluated
with automatic differentiation. Pressure is zero during the probe. The
sphere uses solid-body rotation, for which the exact viscous acceleration
is zero. Both cases measure absolute mass-weighted RMS acceleration error in
one kernel-support radius of the wall.

| Probe at finest fluid grid | Ordinary dummies | Analytic geometry | Smoothed mesh |
| --- | ---: | ---: | ---: |
| Ellipse, `N=48` per major radius | 0.7274 | 0.01377 | 0.01472 |
| Sphere, `N=20` per radius | 0.08104 | 0.06845 | 0.06319 |

The finest ellipse mesh uses 384 facets and SDF spacing `1/256` with
interpolation length `2.5/256`. Its acceleration error is about **1.50%** of
the wall reference RMS; the ordinary error is **74.0%**. The fine mesh improves
with particle refinement, but its adjacent orders (about `0.83, 0.48`) do not
justify a single convergence rate. On the coarser mesh the wall error increases
on the last refinement (the signed slopes are retained in the order table).
The sphere's frozen error increases with refinement for **both** sampled and
analytic geometry on the tested Cartesian-cut clouds. Geometry alone does not
remove the remaining viscous discretization error in this 3D test.

The [geometry probes](curvature_results/ellipse_curvature.csv) vary the mesh
and SDF spacing independently. On the ellipse at sample spacing `1/128`,
curvature-tensor RMS error falls from `0.0712` to `0.00459` as the mesh goes
from 96 to 384 facets, measured at inward distance `0.07`. Refining just the
SDF grid at fixed mesh does not monotonically improve the derivative. The
[sphere probes](curvature_results/sphere_curvature.csv) show the same distinction
between distance and derivative errors. The test on an ellipsoid verifies two
different principal stretches and the reversed sign on the solid exterior.

## Moving sphere

For the moving test, a prescribed centripetal source balances solid rotation
at constant exact pressure. This tests the coupled stencil with moving fluid
particles against a stationary wall. It is not a test of pressure extrapolation
for a physical centrifugal pressure gradient. At `N=16` per sphere radius
through `t=0.05`:

| Wall treatment | Velocity time-RMS | Peak wall-normal error | Peak wall pressure RMS / Ω² |
| --- | ---: | ---: | ---: |
| Ordinary dummies | 5.579% | 6.060% | 64.203% |
| Analytic sphere | 0.115% | 0.0797% | 0.514% |
| Sampled sphere | 0.235% | 0.209% | 2.090% |

Sampled reflection substantially reduces the ordinary-wall error, but its
velocity error levels off between `N=12` and `N=16`. Both refinement levels
use the same 3,072-face mesh, SDF spacing `1/28`, and interpolation length
`2.5/28`. All eight trajectories retained positive sampled clearance and all
six finer-grid timestep checks passed, so the velocity trend cannot be
explained by the measured timestep sensitivity.

The campaign includes 36 frozen operator cases and eight geometry-query
comparisons. All 46 mesh-curvature assertions passed, alongside 23 existing
sampled-wall assertions, 49 analytic geometry assertions, and eight packing
assertions. These results validate smooth-mesh curvature and image quadrature;
the 3D viscous convergence and wall-pressure accuracy are separate numerical
targets for refinement.

The [discretization follow-up](curved_discretization_study.md) adds a quadratic
viscous stencil and centrifugal pressure extrapolation, with separate tests for
the two errors.

## Reproduce

Use the [Phase 5 environment](README.md#reproduce) with this checkout developed:

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase5
root=out/phase5_curvature_reproduce
for phase in ellipse sphere moving; do
    julia --startup-file=no -t1 "$d/mesh_curvature.jl" "$root" "$phase"
done
python3 "$d/analyze_mesh_curvature.py" "$root" --output "$root/report" --plots
julia --startup-file=no -t2 --check-bounds=yes test/validation/mesh_free_slip_curvature.jl
```
