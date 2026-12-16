# Phase 5 follow-up — Curved-wall viscous and pressure consistency

Two separate errors dominate the original curved-wall probes. At zero
viscous acceleration, the Adami stencil does not annihilate affine velocity
on a sphere cut out of a Cartesian lattice. In the radial pressure probe,
the pressure samples at the dummies account for most of the force error:
supplying exact dummy pressures reduces the disk's 32-ring wall error from
**30.09% to 0.158%** with the same force operator.

[Frozen pressure](discretization_results/pressure.csv) ·
[Frozen viscosity](discretization_results/sphere.csv) ·
[Joint sphere refinement](discretization_results/sphere_joint.csv) ·
[Moving disk and annulus](discretization_results/swirl.csv) ·
[Moving sphere](discretization_results/moving_sphere.csv)

## First and second viscous moments

Constant velocity vanishes in the difference operator. With a linear velocity,
the force instead depends on the first moment of the weighted pair displacement.
Real and reflected particles do not generally cancel that moment. The analytic
sphere continued the solid-rotation field correctly, so improving just the
sampled normals did not remove the error.

`FreeSlip(...; viscous_operator=:quadratic)` replaces the pair viscosity with
an opt-in weighted fit to velocity differences over the real and image stencil.
The second-derivative coefficients give `ν Δv`; using scaled displacements,
all first and second moments of the fit are reproduced on a full-rank support.
Physical volume and the image Jacobian enter the fit weights. The operator is
used consistently on the fluid interior and at the wall; it requires constant
kinematic viscosity and does not ensure pairwise momentum conservation.

| Sphere, frozen near-wall acceleration RMS | N=12 | N=16 | N=20 |
| --- | ---: | ---: | ---: |
| Analytic geometry, Adami | 0.0454 | 0.0598 | 0.0684 |
| Analytic geometry, quadratic | 2.83e-16 | 2.37e-16 | 3.90e-16 |
| Sampled geometry, Adami | 0.0438 | 0.0569 | 0.0632 |
| Sampled geometry, quadratic, fixed mesh and SDF spacing | 1.04e-3 | 1.80e-3 | 2.98e-3 |
| Sampled geometry, quadratic, jointly refined mesh and SDF | 1.04e-3 | 8.00e-4 | 7.37e-4 |

The joint path moves from 16 to 24 and 32 subdivisions per cube-face axis
and from 28 to 36 and 48 samples per unit length. At fixed `N=16`, the same
geometry refinements reduce the residual from `1.80e-3` to `4.60e-4`.
Once the affine defect is removed, geometry accuracy controls the residual
in this test. The improvement is field-dependent: in the manufactured shear-free
ellipse at `N=48`, the curved sampled Adami residual is `0.01472` (1.50% of
the exact wall viscous RMS), versus `0.01711` (1.74%) for the quadratic fit.

## Curved-wall pressure

`FreeSlip(...; curvature_pressure=true)` adds the acceleration needed to
keep tangential flow on the curved surface to Adami pressure samples. In
layer coordinates this is the local normal derivative `ρ v_t⋅B v_t`, with
the shear-free tangential stretch integrated along the normal. It is added
to the existing body-force and wall-acceleration contribution. For an
analytic radial wall, integrate in radius using local angular velocity;
this gives the exact pressure difference for uniform-density solid rotation.
The sampled implementation uses its local shape operator and the projected
normal offset. This continuation models locally wall-tangent flow and
neglects the normal viscous acceleration.

| Frozen radial wall-force error | Standard Adami | Centrifugal pressure | Exact wall pressure |
| --- | ---: | ---: | ---: |
| Disk, 32 rings, analytic wall | 30.09% | 0.158% | 0.158% |
| Disk, 32 rings, sampled wall | 30.09% | 0.404% | 0.158% |
| Forced annulus, N=48, analytic wall | 26.96% | 0.279% | 0.272% |

The force still uses the original symmetric pressure-pair stencil. The
change isolates the reconstructed boundary state; unlike the quadratic
viscous fit, it does not replace the real fluid pair forces.

## Moving tests and recommendation

In the moving 32-ring disk, centrifugal extrapolation with the existing
Adami viscosity reduces peak whole-fluid pressure error from **11.08% to
2.15%**. In the forced annulus at `N=48` it reduces the peak pressure error
from **8.54% to 0.158%**, and velocity time-RMS from 0.0305% to 0.00145%.
Using the quadratic fit as well gives 0.160% peak pressure error and 0.00212%
velocity time-RMS in that annulus. Centrifugal pressure with Adami viscosity
is the better reference there.

In the moving solid-rotation sphere with the prescribed centripetal source,
the quadratic fit with analytic geometry preserves the reference velocity
to roundoff through `t=0.05`. With the fixed sampled geometry at `N=16`, the
velocity time-RMS improves from 0.235% to 0.211%. The sampled velocity error
is almost flat from `N=12` to `N=16`; particle refinement alone does not
remove the remaining error from the fixed mesh and SDF. All three sampled
moving metrics passed the finer-grid timestep check. The analytic errors
were below the roundoff threshold for order estimation.

The campaign includes 24 matched viscous probes, 27 pressure replays, five
joint geometry/particle probes, six new moving sphere runs, and 18 moving
disk/annulus runs. No sampled crossing occurred. All 11 new assertions and
140 existing manufactured operator assertions passed. The quadratic fit
is useful for isolating the affine defect; pressure reconstruction gives
the larger improvement in the tested physical-pressure flows.

## Reproduce

Use the [Phase 5 environment](README.md#reproduce) with this checkout developed:

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase5
root=out/refined_curved_walls
mkdir -p "$root"
for spec in pressure_matched:pressure visc_ellipse:ellipse visc_sphere:sphere \
            sphere_joint:sphere_joint swirl_final:swirl moving_analytic:analytic moving_sampled:sampled; do
    julia --startup-file=no -t1 "$d/curved_discretization.jl" "$root/phase5_curved_${spec%:*}.csv" "${spec#*:}"
done
python3 "$d/analyze_curved_discretization.py" "$root" --output "$root/report" --plots
julia --startup-file=no -t2 --check-bounds=yes test/validation/curved_wall_discretization.jl
```
