# Phase 5 follow-up — Use the preprocessed surface normals in free slip

[`SampledWall`](../../../src/schemes/boundary/wall_boundary/sampled_wall.jl) adapts
a `SignedDistanceField` to `FreeSlip`. It uses the same weighted interpolation
as particle packing at the **current fluid position**. The resulting distance
and normalized inward normal are cached at each RHS stage. For inward normal
`n` and fluid-positive distance `d`, an image is formed at `x − 2dn` and the
normal velocity changes sign. Dummy particles sampled by `sample_boundary` now
also retain their preprocessing normals in `InitialCondition.normals`.

[Query errors](sampled_results/queries.csv) ·
[Moving cases](sampled_results/runs.csv) · [Signed adjacent orders](sampled_results/orders.csv) ·
[API and setup](../../../docs/src/systems/boundary.md#geometry-driven-free-slip)

## Geometry accuracy

The ellipse has semi-axes 1 and 0.75. Its independent closest-point solver is
checked against known surface positions displaced by −0.08 to +0.08 along the
exact normals. The mesh path refines from 32 to 256 edges at fixed SDF sample
spacing `1/256`; the sample path uses 256 edges and refines the spacing from
`1/32` to `1/256`. Both use the same interpolator, with and without
`SignedDistanceField(...; smooth_normals=true)`. The option interpolates
vertex normals on the closest edge or triangle while retaining the original
distance and sign. Use it for facets that approximate a smooth surface.

At points on the analytical ellipse, with the finest SDF sampling grid:

| Facets | Distance RMS | Normal RMS, raw facets | Normal RMS, interpolated vertices |
| ---: | ---: | ---: | ---: |
| 32 | 3.05e-3 | 5.72e-2 | 4.11e-3 |
| 64 | 7.63e-4 | 2.80e-2 | 1.04e-3 |
| 128 | 1.94e-4 | 1.28e-2 | 2.67e-4 |
| 256 | 6.11e-5 | 3.09e-3 | 7.63e-5 |

Smoothing reduced the finest normal error by about **40×** at the same
distance error. Refining only the sampling grid eventually hits a mesh-error
floor. With raw facet normals it can expose the normal jumps rather than
improving the estimate.

## Moving ellipse check

The inviscid manufactured EDAC flow `v = Ω(−ay/b, bx/a)`, with `Ω=0.7`,
is tangent to the ellipse and divergence-free. The prescribed acceleration
`−Ω²x` balances its material acceleration, so exact pressure and density are
constant. This isolates geometric reflection in the compression terms. Runs
use the same ellipse-mapped polar particle cloud, Adami pressure model and
kernel at each fluid resolution. The sampled cases vary mesh resolution at
fixed SDF spacing `1/128`; all six wall treatments run with 24, 32 and 48
particles per major radius.

At the finest fluid resolution:

| Wall treatment | Initial wall density-rate RMS | Velocity time-RMS | Peak wall pressure RMS / Ω² |
| --- | ---: | ---: | ---: |
| Ordinary dummies | 5.38e-4 | 0.0106% | 0.111% |
| Analytic reflection | 1.07e-3 | 0.0136% | 0.108% |
| 192 facets, raw normals | 1.39e-2 | 0.0942% | 1.831% |
| 192 facets, interpolated normals | **3.41e-4** | **0.00491%** | **0.0427%** |

Analytic reflection shows adjacent velocity orders of 2.01 and 2.01 in
this test. The finer smoothed mesh reduces the velocity and pressure errors
across the tested grids; the 48- and 96-facet meshes do not show the same
decrease. The smoothed result falling below the analytic result on this
particle cloud does not imply a more accurate wall query than the analytic
one; the coupled errors can cancel. The ordinary wall also has low error for
this particular manufactured flow.

All 22 trajectories kept positive sampled clearance (minimum `0.371Δx`).
All six time checks for velocity, normal velocity and pressure on the two
finest grids of the analytic and fine-smoothed paths passed. There are also
23 focused sampled-wall checks: 2D and 3D normal queries, sign convention,
stage refresh, and EDAC pressure and density rates. The existing complex-shape
and packing tests and analytic free-slip tests passed.

Use the sampled geometry for stationary smooth walls with sufficient SDF
coverage and a unique nearby wall. The [curvature follow-up](mesh_curvature_study.md)
adds tangential stretch and image quadrature for viscous reflection on the same
smooth sampled walls. Geometric corners require a separate treatment.

## Reproduce

Use the [Phase 5 environment](README.md#reproduce) with this checkout developed:

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase5
root=out/phase5_ellipse_reproduce
for mode in queries ordinary analytic mesh48 mesh96 mesh192 raw192; do
    julia --startup-file=no -t1 "$d/ellipse.jl" "$root" "$mode"
done
python3 "$d/analyze_ellipse.py" "$root" --output "$root/report" --plots
julia --startup-file=no -t2 --check-bounds=yes test/validation/sampled_free_slip.jl
```
