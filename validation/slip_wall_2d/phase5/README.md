# Phase 5 — Free slip beyond axis-aligned planar walls

The geometry-driven reflection recovers the planar and rotated-channel results
and corrects the spurious viscous shear of solid rotation. **Peak radial
pressure-force error is still substantial in curved channels.** The curved
results separate that error from the now much smaller viscous and geometry-fit
errors.

[Run summaries](results/runs.csv) ·
[Histories](results/histories.csv) · [Adjacent orders](results/orders.csv) ·
[Paired rotation checks](results/rotation.csv) · [Radial pressure probes](results/radial_probes.csv) ·
[SDF samples](results/sdf.csv) · [RHS timing](results/performance.csv)

The [sampled-wall follow-up](sampled_wall_study.md) uses the SDF normals
directly in `FreeSlip` and verifies the interpolation against an analytical
ellipse. It includes independent mesh, SDF sample, and fluid refinements.
The [mesh curvature follow-up](mesh_curvature_study.md) adds viscous reflection
to the smooth sampled walls and measures its accuracy on an ellipse and sphere.
The [curved-wall discretization study](curved_discretization_study.md) addresses
the sphere's viscous consistency defect and isolates the radial pressure error.

## Geometry implementation

`WallBoundarySystem(boundary, model; free_slip=FreeSlip(geometry; ...))` uses
the same Adami dummy pressure model and reflected scalar terms as the planar
reference. Set `reflect_continuity=true` for continuity density and additionally
`reflect_edac=true` for EDAC. See the [wall API](../../../docs/src/systems/boundary.md#geometry-driven-free-slip).

- [`ParallelPlanes`](../../../src/schemes/boundary/wall_boundary/free_slip_geometry.jl)
  takes an arbitrary plane normal and the lower and upper distances along it.
  The signed-distance query returns the closest wall point, inward unit normal,
  distance, velocity and acceleration. An inactive wall does not change the
  fluid stencil. The ordinary fluid search suffices for planar images, including
  oblique tangential periodic copies. The support bands of the two faces must
  not overlap.
- `RadialShell` supports a circular/spherical exterior wall and an optional
  concentric inner wall. Reflection uses the wall point at the source radius,
  with normal velocity odd and tangential **angular** velocity even. This
  implements zero shear for solid rotation. Image volumes account for the
  radial reflection's tangential stretching. A 3R candidate search captures
  images inside the kernel radius R whose real source is farther away.
  It is rebuilt from the current fluid state. Use a nonperiodic search.
- Parallel planes can share a uniform `PrescribedMotion` translation. The
  relative velocity is reflected in the instantaneous wall frame, while the
  Adami pressure model uses the prescribed acceleration. The implementation
  checks every dummy against the frame at each RHS stage and rejects nonuniform
  motion. Geometry-driven reflection supports CPU execution; the class of
  supported geometries excludes wall intersections and corner images.

## Validation matrix

| Case | Resolutions | Primary quantities |
| --- | --- | --- |
| 2D Coupled vortex | 32², 48², 64² per unit square; three tangential periods | Aligned `PlanarFreeSlip`, aligned `FreeSlip`, and 45° channel; fixed c and a matched Mach path |
| 3D Coupled vortex | 12³, 16³, 24³ per unit cube; four spanwise periods | Extruded analytical solution, aligned and oblique wall normals |
| Standing wave | 32, 64, 96 per normal axis | Acoustic phase, modal amplitude, normalized pressure/velocity error and estimated wall leakage |
| Translating acoustic cavity | Same three normal resolutions | Moving-frame velocity and pressure against the forced linear solution |
| Solid-body disk | 16, 24, 32 per outer radius | Viscous residual, torque, radial force, pressure and angular momentum |
| Forced annular swirl | 24, 32, 48 per outer radius | Stress-free curved shear and centrifugal pressure, compared with truncated viscosity |
| Classical annular Couette | Same annular resolutions | Prescribed no-slip rotor torque and analytical velocity profile as an independent control |
| Sampled geometry | 16–64 per outer radius | Polygon SDF distance, normal, projection error and effect of fitted radius on disk flow |

The 2D periodic vortex is repeated tangentially to make its 45° strip
commensurate with the Cartesian periodic box. Adjacent copies in the normal
direction are separated by a gap wider than the dummy layers plus the kernel
support. The same particle labels, spacing, and tangential length are used in
all three wall variants. The 3D vortex is extruded across the third coordinate
and rotated in the normal/spanwise plane; it tests a genuinely oblique 3D wall
and uses an analytical field invariant in the spanwise direction. The 2D
matched path raises `c` from 10 to 15 and 20 while holding diffusivity and the
Sun shift speed fixed relative to the reference at each grid.

For the standing wave, initialize `p = A cos(πy)`, `u=0`, with `A=0.02` and
`c=10`. Compare to `p=A cos(πy) cos(πct)` and
`u_y=(A/c) sin(πy) sin(πct)`. Use 121 samples over three periods. Fit the
cosine pressure and sine velocity amplitudes at current positions; their
scaled combination gives the modal phase and amplitude. Estimate normal
velocity at each wall from a two-layer linear extrapolation, normalized by
`A/c`. This estimates leakage from the sampled particles.

For the translating cavity, both walls accelerate with `a=A₀ cos(Ωt)`,
`A₀=0.02`, `Ω=4π`, starting at rest. In the translating frame, solve the
linear acoustic equations with the uniform forcing `−a` and zero relative
wall velocity. The reference sums the first 32 odd sine velocity modes and
the associated cosine pressure modes. The pressure error is normalized by
`A₀` and the relative velocity error by `A₀/c`. Both wave tests disable
viscosity, numerical pressure/density diffusion, and shifting, matching the
linear-acoustic reference to leading order in amplitude.

The radial tests use polar quadrature areas and area-weighted masses. In the
disk `uθ=0.7r`; the pressure gradient balances centrifugal acceleration.
The forced annulus uses `uθ = r Ω(r)` with `Ω′=0` at both walls, and an
analytical azimuthal source balances viscous diffusion. The isolated viscous
operator is evaluated with zero pressure and no extra source. The reported
residual uses `ν Uᵣₘₛ/R_outer²` as the scale, so a zero exact viscous force
is well defined. The no-slip annulus uses `uθ = ar+b/r` and wall speeds
`Ω_inner=0.6`, `Ω_outer=0.1`; its reference torques on the fluid are
`±4πνb`. Estimate initial viscous torque for each side with the pressure
zeroed and only the corresponding wall interaction.

The SDF diagnostic uses polygon edges of length about `Δx`, and evaluates
sampled distances and normals at points offset from the facets. The moving
disk comparison fits a concentric radius to the recovered surface positions
while retaining the same particle cloud and analytical reference. It measures
the effect of that radius discrepancy; the raw facet normals are quantified
separately.

## Results

### Planar equivalence and rotated vortices

The operator tests compare the RHS per particle after rotating the momentum data
back to the aligned frame. The geometry API reproduced the aligned
`PlanarFreeSlip` RHS and passed the rotated 2D and 3D comparisons. Across
the moving cases, the maximum difference in the sampled error values was
`6.5e-8` in 2D and `2.46e-7` in 3D, in relative-error units before converting
to percent.

| Oblique channel | Grid | Velocity time-RMS | Peak normal error | Peak pressure error |
| --- | ---: | ---: | ---: | ---: |
| 2D EDAC, c=10 | 64² | 0.1397% | 0.1891% | 5.451% |
| 2D EDAC, c=20 matched | 64² | 0.0600% | 0.1394% | 4.952% |
| 2D WCSPH, c=10 | 64² | 0.1894% | 0.1783% | 6.155% |
| 2D WCSPH, c=20 matched | 64² | 0.0647% | 0.1300% | 4.551% |
| 3D EDAC, c=10 | 24³ | 0.2799% | 0.4257% | 15.150% |

Grid sizes denote particles per unit length in the original coordinates. The
3D 24³ run has 55,296 fluid particles including the four spanwise periods, and
uses the shorter horizon `t=0.05`. On this 12³–24³ path the 3D rotated EDAC
fits are **1.70** for whole-fluid velocity and **1.95** for peak wall pressure.
The peak normal-velocity rates disagree across doublings (`1.52, 0.93`).

In warmed single-core 2D RHS tests at 48² per unit square, the medians were
25.27 ms (aligned `PlanarFreeSlip`), 24.84 ms (aligned `FreeSlip`) and
28.09 ms (oblique). The aligned implementations have similar cost. The radial
32-ring disk cost 9.79 ms with images versus 4.52 ms with the ordinary wall,
including the widened neighbor search. See the [timing samples](results/rhs_timing.csv).

### Standing and translating acoustic cavities

At 96 particles per normal axis, the EDAC results through the stated horizon were:

| Observable | Ordinary dummies | Geometry-driven reflection |
| --- | ---: | ---: |
| Standing wave: final phase lag | 0.3968 rad | **0.0108 rad** |
| Standing wave: final modal amplitude | 0.9842 | **0.999998** |
| Standing wave: pressure time-RMS (scaled by A) | 11.28% | **0.315%** |
| Translating cavity: pressure time-RMS (scaled by A₀) | 4.90% | **0.988%** |

WCSPH gives nearly the same results. Both solvers show fitted order about
**2.0** for the reflected standing-wave pressure, velocity and phase error.
For the translating cavity, pressure and relative velocity errors instead
give order about **1.05**. At the finest grid the estimated wall leakage in
the translating EDAC cavity falls from 3.07% to 0.55% of `A₀/c`. This is a
finite-resolution estimate of the wall trace, not an integrated flux.

### Curved-wall behavior and sampled geometry

| EDAC case | Wall viscous residual, ordinary → reflected | Initial radial pressure-force error with reflection |
| --- | ---: | ---: |
| Solid-body disk, 32 radial layers | 19.78 → **0.0281** | 30.09% |
| Forced annular swirl, 48 particles per outer radius | 26.33 → **0.0388** | 26.96% |

The residual uses the viscous scale defined above. Disk angular-momentum drift
through `t=0.1` improves from −0.384% to +0.000705% at the finest spacing.
The frozen radial pressure-force errors are unchanged by the image option when
velocities are zero, because the two cases use the same Adami pressure force.
Improving the shear extension does not supply the radial pressure gradient
required by centrifugal acceleration. The coupled disk pressure error at this
spacing is 11.08% (reflected) versus 13.12% (ordinary).

The no-slip Couette reference isolates a separate torque issue. At 48 particles
per outer radius, the analytical torque magnitude is `0.02094`. The existing
Adami wall viscous contributions give `+0.00181` (inner) and `−0.00821` (outer),
even though velocity time-RMS is only 0.529%. The measured torques remain
well below the reference across the three grids. Use torque as a separate
acceptance metric when extending curved no-slip walls.

The polygon SDF distance error decreases from `4.51e-4` to `2.83e-5` as the
edge spacing is refined fourfold, while the normal error decreases from
`8.09e-3` to `2.03e-3`. At 32 radial layers the fitted radius is `0.999887`
instead of `1`. Using it raises the disk viscous residual from 0.0281 to 0.153,
with essentially unchanged moving pressure error (11.075% versus 11.073%).
This separates sensitivity to surface placement from the much larger radial
pressure-force discrepancy. A generic facet- or SDF-based wall still needs
a smooth reconstruction of position and normal and its own validation.

All **113 trajectories** completed without a sampled wall crossing or a
rejected step. The minimum sampled clearance was `0.253Δx`. **69 of 70**
velocity, pressure and other metric/interval time checks passed. The fine
annular-swirl velocity rate is unresolved by the time check; its relative
change reaches 4.3%, exceeding 10% of the last spatial error difference.
The 49 new geometry assertions, all 140 manufactured operator assertions
and 29 existing planar-wall assertions passed.

**Next focus:** improve and verify pressure reconstruction on curved walls,
and use both wall torque and moving-wave phase as independent checks in
Phase 6. Retain the tested planar and radial reflection treatments as
reference configurations for those comparisons.

## Reproduce

Use the [validation environment](../README.md#run-the-order-and-cost-study)
with this checkout developed. These runs used Julia 1.11.9, PointNeighbors
0.6.9 and Float64 on CPU. The normal and tight cases share initial conditions
and sample times; the tight cases halve the step cap and tighten both ODE
tolerances tenfold. The analysis retains signed orders and records a fitted
rate only when the two finest slopes agree to within 0.3 and the time gate
passes. Cases without a tighter solve keep their interval rates.

```bash
set -e
d=validation/slip_wall_2d/phase5
root=out/phase5_reproduce
export JULIA_PROJECT=/path/to/validation-env
for group in rotation vortex3d waves curved geometry_controls; do
    python3 "$d/campaign.py" "$root" "$group" --jobs 4 --threads 2
done
OPENBLAS_NUM_THREADS=1 julia --startup-file=no -t1 "$d/radial_probes.jl" "$root/radial_probes.csv"
OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --startup-file=no -t1 "$d/benchmark.jl" "$root"
python3 "$d/analyze.py" "$root" --output "$root/report" --plots --require-complete
OPENBLAS_NUM_THREADS=1 julia --startup-file=no -t2 --check-bounds=yes test/validation/free_slip_geometry.jl
```

Warmed RHS timings use one pinned CPU and include the stage geometry and search
updates. They are taken after the moving campaigns; solve timings in separate
parallel Julia processes are diagnostics rather than geometry-overhead estimates.
