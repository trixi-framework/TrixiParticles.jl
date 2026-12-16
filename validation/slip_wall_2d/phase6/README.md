# Phase 6 — No-slip velocities, moving-wall loads, and FSI

The new [`NoSlip` condition](../../../docs/src/systems/boundary.md#prescribed-no-slip-velocities-on-fixed-shapes)
extends the shared reflected-state operator to prescribed tangential velocities
on fixed planes and concentric radial walls. The reference campaign covers
Couette traction, Stokes drag, an accelerating cavity, a rigid disk, a clamped
elastic plate, hydrostatic free surface, and a standing gravity wave.

[Histories](results/histories.csv) ·
[Adjacent orders](results/orders.csv) · [Couette](results/couette.csv) ·
[Stokes](results/stokes.csv) · [Cavity](results/cavity.csv) ·
[Rigid body](results/rigid.csv) · [Elastic plate](results/plate.csv)

## No-slip traction and decay

The surface velocity is prescribed at the nearest point on the *physical*
wall. At a plane the image velocity is `2v_wall − v`. In the annulus we apply
the corresponding odd extension to angular velocity, then scale by the
image radius. A solid-rotation field is continued exactly when both walls
rotate with the fluid. Pressure still uses the Adami wall model.

For the annular Couette profile `uθ = ar + b/r`, the exact inner and outer
torques on the fluid are `±4πνb = ±0.02094`. The **wall-pair torque** is the
moment of the numerical fluid–wall force at the fluid particle locations,
measured initially with zero pressure. A separate **strain estimate** fits
the near-wall angular velocity through the prescribed wall speed and integrates
the stress `ν r ∂(uθ/r)/∂r`. The strain estimate is a flow diagnostic rather
than a substitute for the reaction applied by the solver.

| Couette, N=48 | Adami dummies | No-slip images | Images + centrifugal pressure |
| --- | ---: | ---: | ---: |
| Inner/outer wall-pair torque, fraction of reference magnitude | 8.6% / 39.2% | 51.5% / 71.7% | 51.5% / 71.7% |
| Peak inner/outer strain torque error | 40.3% / 28.9% | 3.39% / 2.57% | 3.38% / 2.57% |
| Whole-flow velocity time-RMS | 0.529% | 0.0606% | 0.0511% |
| Peak pressure error | 0.743% | 19.56% | 2.445% |

The image wall recovers shear and velocity but increases pressure error for
this Couette case. The centrifugal correction reduces the pressure penalty,
though the ordinary wall still gives lower pressure error at this resolution.
The direct pair torque remains low. The strain-derived work of the two rotors
over `t=0.1` with images is about `1.081e-3` (reference `1.047e-3`). It is
reported separately from numerical pair work. No wall viscosity gives a
zero wall-pair torque control.

For planar Stokes decay, the no-slip image gives **99.945%** of the analytical
initial drag at 64², versus 98.678% for the matched Adami EDAC case. The
velocity RMS orders across 16²–64² are 1.99 and 1.99 for both EDAC and WCSPH
with images. At 64², EDAC velocity time-RMS is 0.00928% with images, versus
0.0407% with Adami. The zero-viscosity wall gives zero initial drag and
preserves tangential momentum to the measured precision of the no-drag case.

## Moving free-slip wall

The Phase 5 translating cavity moves both walls with the same harmonic
acceleration. Phase 6 compares the total force exerted on the fluid with the
linear acoustic reference and evaluates work by integrating `F · v_wall`.
The balance uses the change in kinetic plus linear acoustic pressure energy.

At 96 particles per normal axis, EDAC moving-frame reflection reduced
force-history error from **12.84% to 2.60%** over one driving period. Force
errors converge at approximately first order. The reflected work and energy
change are `4.713e-7` and `4.703e-7`, a 0.21% difference. In the two-period
64-particle check, force error fell from **36.70% to 5.61%**, and residual net
work decreased from `1.42e-7` to `1.67e-9`. The linear reference returns to
its initial state at the second period for the chosen acoustic and driving
frequencies. See [one period](results/cavity.csv), [two periods](results/cavity_long.csv)
and the Phase 5 [amplitude and phase histories](../phase5/results/histories.csv).

## FSI and partially supported walls

- **Rigid disk:** the independent, two-sided interface force residual is below
  `1.1e-15` at all three spacings. The initial buoyancy is 99.96% of the
  displaced fluid weight, using hydrodynamic mass. The disk's material mass is
  1.2 times its hydrodynamic mass. At 64² the relative torque residual reaches
  **3.08%**, even with exact opposite interface forces. This is consistent
  with non-central pair forces contributing a couple. Body work and change
  in body kinetic plus gravitational energy agree to about 0.18% at that grid
  at the stated output cadence. The two work histories need not cancel:
  interface power uses the velocity on each receiving side.
- **Elastic plate:** the [#1423](https://github.com/trixi-framework/TrixiParticles.jl/pull/1423)
  driver still gives independent interface force residuals below `4e-15` and
  identical summaries when the order of the systems is reversed. At 7 particles
  through the thickness, the initial hydrostatic load is 99.78% (WCSPH) and
  99.15% (EDAC) of nominal. Over `t=0.25–0.30` with 3 through-thickness
  particles, the relative mean deflection errors are 3.82% and 2.28%.
- **Free surface:** the [#1422](https://github.com/trixi-framework/TrixiParticles.jl/pull/1422)
  hydrostatic pressure error decreases under refinement. However, the initial
  surface-band acceleration RMS remains about `0.124g` (WCSPH) and `0.235g`
  (EDAC) with this kernel and unchanged sample definition. The 64² first-crest
  histories for the small gravity wave agree to about 1.87% and 2.11%; their
  measured orders are close to one. These cases use the existing surface and
  FSI wall models without invoking the filled-channel image construction.

The campaign includes **89 cases**, including the reversed-order and
timestep checks. The local wall and rigid trajectories have positive sampled
clearance and no rejected steps. All 14 tested metric/interval time checks
passed. The nine new wall and rigid assertions and 49 existing geometry
assertions passed. The unresolved point is traction and angular momentum:
velocity and force closure are good, but the curved pair loads still need
their own consistent discretization and validation.

## Reproduce

Use the [study environment](../README.md#run-the-order-and-cost-study) with the
current checkout developed, `CSV`, `OrdinaryDiffEqLowStorageRK` and `JSON`.
The reference drivers from #1423 at `c569d2e50` and #1422 at `3461676f7`
are included in `validation/hydrostatic_water_column_2d` and
`validation/free_surface_2d`. The plate example exposes their correction keywords.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase6
root=out/phase6_reproduce
for spec in couette:edac stokes:edac stokes:wcsph; do
    julia --startup-file=no -t1 "$d/run.jl" "$root/phase6_local_verified" "${spec%:*}" "${spec#*:}"
done
for spec in cavity:edac cavity:wcsph cavity_long:edac rigid:edac; do
    julia --startup-file=no -t1 "$d/run.jl" "$root/phase6_local" "${spec%:*}" "${spec#*:}"
done
julia --startup-file=no -t2 "$d/references.jl" "$root" plate
for phase in surface wave; do
    julia --startup-file=no -t1 "$d/references.jl" "$root" "$phase"
done
python3 "$d/analyze.py" "$root" --output "$root/report" --plots
julia --startup-file=no -t2 --check-bounds=yes test/validation/phase6_wall_loads.jl
```
