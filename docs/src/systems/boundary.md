# Boundary System

```@docs
    WallBoundarySystem
```

```@docs
    BoundaryDEMSystem
```

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "prescribed_motion.jl")]
```


# [Boundary Models](@id boundary_models)

## Dummy Particles

Boundaries modeled as dummy particles, which are treated like fluid particles,
but their positions and velocities are not evolved in time. Since the force towards the fluid
should not change with the material density when used with a [`TotalLagrangianSPHSystem`](@ref), the
dummy particles need to have a mass corresponding to the fluid's rest density, which we call
"hydrodynamic mass", as opposed to mass corresponding to the material density of a
[`TotalLagrangianSPHSystem`](@ref).

Here, `initial_density` and `hydrodynamic_mass` are vectors that contain the initial density
and the hydrodynamic mass respectively for each boundary particle.
Note that when used with [`SummationDensity`](@ref) (see below), this is only used to determine
the element type and the number of boundary particles.

To establish a relationship between density and pressure, a `state_equation` has to be passed,
which should be the same as for the adjacent fluid systems.
To sum over neighboring particles, a `smoothing_kernel` and `smoothing_length` needs to be passed.
This should be the same as for the adjacent fluid system with the largest smoothing length.

In the literature, this kind of boundary particles is referred to as
"dummy particles" ([Adami et al., 2012](@cite Adami2012) and [Valizadeh & Monaghan, 2015](@cite Valizadeh2015)),
"frozen fluid particles" ([Akinci et al., 2012](@cite Akinci2012)) or "dynamic boundaries" ([Crespo et al., 2007](@cite Crespo2007)).
The key detail of this boundary condition and the only difference between the boundary models
in these references is the way the density and pressure of boundary particles is computed.

Since boundary particles are treated like dummy fluid particles, the force
on fluid particle ``a`` due to boundary particle ``b`` is computed by the
pressure acceleration formulation of the fluid system, e.g., for [`ContinuityDensity`](@ref),
```math
\bm{f}_{ab}^{p}
= -m_a m_b \frac{p_a + p_b}{\rho_a \rho_b}
\nabla_{r_a} W(\Vert r_a - r_b \Vert, h).
```
The quantities to be defined here are the density ``\rho_b`` and pressure ``p_b``
of the boundary particle ``b``.

```@docs
    BoundaryModelDummyParticles
```

### Stationary planar free slip

For a single fluid in a straight channel, use image velocities to complete
the viscous stencil of [`ViscosityAdami`](@ref). For example, with walls at
``y=0`` and ``y=1`` and a tank containing only those two faces:

```julia
model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                    boundary_density_calculator=AdamiPressureExtrapolation(),
                                    gradient_correction=nothing, viscosity=nothing)
slip = PlanarFreeSlip(axis=2, lower=0.0, upper=1.0)
wall = WallBoundarySystem(tank.boundary, model; free_slip=slip)
```

For each real neighbor in range of the plane, the fluid evaluates the
viscous contribution of its reflection, with the tangential velocity unchanged
and the normal velocity reversed. This includes the target's own image. For
asymmetric gradient corrections, the reflected endpoint gradient is evaluated
in its real frame and transformed back. Adami pressure extrapolation and
the physical velocity of the wall remain separate from this viscous stencil.

The example corrects only the fluid if the fluid has a gradient correction.
To correct both endpoints when the pressure law uses the wall gradient, provide
two kernel radii of dummy layers so that the dummies interacting with the fluid
have complete stencils. Pad a periodic search box beyond the outermost layer.

For WCSPH with [`SummationDensity`](@ref), `dynamic_mass=true` first estimates
the fluid density near the wall from real and mirrored **fluid** masses. It projects
these estimates onto each dummy with normalized kernel weights and multiplies
by its reference volume ``m_b^0/\rho_b^0``. Dummies outside the fluid support
use their initial mass. The resulting hydrodynamic masses are used by the raw
density sum, any Shepard normalization, and the pair forces. Rebuilding at each
RHS evaluation avoids dependence on the previous solver stage. This experimental
option assumes a filled channel and an even density extension across the wall.

#### Experimental density and pressure reconstruction

For WCSPH summation in a filled planar channel with an even density extension,
`PlanarFreeSlip(...; reflect_summation=true)` replaces **only** the density
stencil. It sums real fluid particles and their reflected images. When using
Shepard correction, the numerator and denominator use the same positions: each
image inherits its source mass and its volume from the uncorrected density.
The dummies retain fixed masses and are still used in the momentum force. This
option is mutually exclusive with `dynamic_mass=true`.

`AdamiPressureExtrapolation(reconstruction_order=1)` fits an affine pressure to
neighbor samples after applying the usual Adami fluid and wall acceleration
correction. The fitted intercept is evaluated at the dummy particle. The fit
reverts to the weighted average when the stencil has insufficient rank or
would over-amplify sample errors. If neither estimate admits a positive density
for a built-in EOS, it uses the dummy's reference density and its EOS pressure.
This pressure fit can also run on prescribed moving walls without `PlanarFreeSlip`.
The default is `reconstruction_order=0`.

#### Continuity and EDAC pressure evolution

For `ContinuityDensity`, set `reflect_continuity=true` to evaluate the physical
compression using real fluid neighbors and their images. For EDAC, set
`reflect_edac=true` to use that same divergence in the pressure equation. For example:

```julia
slip = PlanarFreeSlip(axis=2, lower=0.0, upper=1.0,
                      reflect_continuity=true, reflect_edac=true) # EDAC, continuity density
wall = WallBoundarySystem(tank.boundary, model; free_slip=slip)
```

For WCSPH omit `reflect_edac`. EDAC with summation density supports
`reflect_edac` alone. These switches are independent to allow comparisons,
but turn both on for EDAC with continuity density to keep the compression
terms consistent. All scalar options are off by default.

Within one kernel radius of a plane the selected terms use a complete fluid
stencil with images. The image of ``b`` has the same volume ``m_b/\rho_b``
as the real particle. Its velocity is even tangentially and odd normally.
The operator includes the target's own image. It recomputes the local gradient
correction on these positions because the fixed dummy positions generally differ
from the reflected positions. The momentum force still uses the Adami model.
With diffusion and shifting disabled, the EDAC pressure compression equals
``c^2`` times the continuity rate when both are reflected.

Two additional experimental controls are available:

- `reflect_diffusion=true` uses an even extension of density for WCSPH with
  Molteni–Colagrossi or Ferrari diffusion, or of pressure for EDAC. Use this
  only when the diffused field has zero normal derivative at the wall. It is
  inappropriate for hydrostatic pressure varying in the wall-normal direction.
- `limit_normal_shift=true` multiplies the wall-normal component of the Sun
  shifting velocity by ``\min(1,d/R)`` for distance ``d`` and kernel radius
  ``R``. The trajectory and transport terms use the same modified velocity.
  The taper can worsen errors on perturbed layouts; check clearance and
  velocity errors before using it.

```@docs
    PlanarFreeSlip
```

### Geometry-driven free slip

For a channel with an oblique normal, use the same reflection options with
`FreeSlip(ParallelPlanes(normal, lower, upper); ...)`. For example:

```julia
geometry = ParallelPlanes((-1.0, 1.0), 0.0, 1.0)
slip = FreeSlip(geometry; reflect_continuity=true, reflect_edac=true)
wall = WallBoundarySystem(boundary, model; free_slip=slip)
```

Supply both faces in `boundary` and use the same Adami dummy model as in
the planar example. Use `reflect_edac`
only with EDAC. Rotate the dummies, coordinates, velocity and any prescribed
fields together. If using a periodic neighbor search, periodic copies that
interact must differ by a translation tangent to the channel; pad the
normal direction to prevent interactions with other copies of the strip.

For a circular or spherical cavity, `RadialShell(center, outer; inner=0)`
also supports a concentric solid core. Radial reflections reverse the normal
velocity and continue the angular velocity evenly: the tangential linear
velocity scales by the ratio of image radius to source radius. The image
quadrature volume scales by that ratio to the power `NDIMS - 1`. An auxiliary
search includes inner-wall images whose source is outside the normal kernel
cutoff. Radial shells use nonperiodic neighbors and require an inner radius
greater than the support radius when a core is present.

`wall_state(geometry, x)` returns the closest point, signed distance (positive
in the fluid), inward normal, velocity and acceleration. Parallel planes can
share a prescribed uniform translation of every dummy; the images reflect
velocities relative to the moving wall. Adami pressure extrapolation uses the
wall acceleration. The geometry-driven implementation uses a CPU backend.

For a smooth stationary mesh, reuse the normals from preprocessing:

```julia
mesh = load_geometry("wall.stl")
# R is the fluid kernel support radius; ds is the geometry sampling spacing.
sdf = SignedDistanceField(mesh, ds; max_signed_distance=R + 4ds,
                          use_for_boundary_packing=true, smooth_normals=true)
geometry = SampledWall(sdf; fluid_inside=true)
slip = FreeSlip(geometry; reflect_continuity=true, reflect_edac=true)
wall = WallBoundarySystem(boundary, model; free_slip=slip)
```

Supply `boundary` and the Adami model at the fluid discretization's spacing.
The SDF may use its own finer spacing. Use `fluid_inside=false` for fluid on
the positive side of a closed mesh. The query interpolates and normalizes the
stored normals at the current fluid positions and caches the result for each
RHS stage. Enable `smooth_normals` for samples of smooth surfaces: it blends
vertex normals without changing signed distances. The sampled wall treats
continuity and scalar terms using local normal reflection. For viscous free slip
on a smooth mesh, enable `SampledWall(sdf; curvature=true)` and use
`ViscosityAdami` on the fluid with `viscosity=nothing` on the dummy model. The
normal derivative is estimated from the interpolated normals, projected onto the
tangent plane and symmetrized. Writing this derivative at the fluid particle as
``B``, the tangential image velocity is multiplied by ``A=I-2dB`` and the image
quadrature weight by ``\det A``. This recovers the analytic radial stretch and
extends it to two unequal principal curvatures in 3D. A singular or folded
stretch indicates that the support or geometry resolution needs to be changed.
Corner images and independent wall motions are outside the geometry API's scope.

Two experimental `FreeSlip` options address different discretization errors:

- `viscous_operator=:quadratic` computes the constant-kinematic-viscosity term
  by fitting velocity differences on the fluid and image stencil. The
  Laplacian is exact for quadratic data on a full-rank stencil, including zero
  viscous acceleration for affine velocity fields. Use `ViscosityAdami(nu=...)`
  to set the viscosity. This local fit does not have pairwise momentum
  conservation. A deficient stencil requires a larger support.
- `curvature_pressure=true` includes the normal acceleration of tangential flow
  in Adami pressure extrapolation on stationary curved walls. It uses radial
  angular-velocity continuation for `RadialShell` and local normal continuation
  for `SampledWall(sdf; curvature=true)`. The extrapolation assumes locally
  wall-tangent flow and negligible normal viscous acceleration. It is exact for
  solid rotation at uniform density on concentric walls. Use normal force and
  pressure measurements together when selecting the reconstruction.

#### Prescribed no-slip velocities on fixed shapes

Use [`NoSlip`](@ref) instead of `FreeSlip` to prescribe a tangential surface
velocity on parallel planes or concentric radial walls. Pass the result as
`free_slip` and set `viscosity=nothing` on the Adami dummy model. The fluid
still uses `ViscosityAdami`. The `wall_velocity` callable receives the physical
surface point, and the viscous image enforces an odd extension of the
wall-relative velocity. On a radial wall the extrapolated vector is scaled by
the image/source radius ratio so its tangential component extends angular
velocity. This is a fixed-shape kinematic boundary condition, for example a
concentric rotating cylinder, rather than a hydrodynamically coupled rotor.

```@docs
    FreeSlip
    NoSlip
    ParallelPlanes
    RadialShell
    SampledWall
    wall_state
```


### Hydrodynamic density of dummy particles

We provide six options to compute the boundary density and pressure, determined by the `density_calculator`:
1. (Recommended) With [`AdamiPressureExtrapolation`](@ref), the pressure is extrapolated from the pressure of the
   fluid according to [Adami et al., 2012](@cite Adami2012), and the density is obtained by applying the inverse of the state equation.
   This option usually yields the best results of the options listed here.
2. (Only relevant for FSI) With [`BernoulliPressureExtrapolation`](@ref), the pressure is extrapolated from the
   pressure similar to the [`AdamiPressureExtrapolation`](@ref), but a relative velocity-dependent pressure part
   is calculated between moving bodies and fluids, which increases the boundary pressure in areas prone to
   penetrations.
3. With [`SummationDensity`](@ref), the density is calculated by summation over the neighboring particles,
   and the pressure is computed from the density with the state equation.
   For the boundary models of a [`TotalLagrangianSPHSystem`](@ref) or a
   [`RigidBodySystem`](@ref), the sum uses the current hydrodynamic neighborhood.
4. With [`ContinuityDensity`](@ref), the density is integrated from the continuity equation,
   and the pressure is computed from the density with the state equation.
   This option is not supported for a [`TotalLagrangianSPHSystem`](@ref).
   Note that this causes a gap between fluid and boundary where the boundary is initialized
   without any contact to the fluid. This is due to overestimation of the boundary density
   as soon as the fluid comes in contact with boundary particles that initially did not have
   contact to the fluid.
   Therefore, in dam break simulations, there is a visible "step", even though the boundary is supposed to be flat.
   See also [dual.sphysics.org/faq/#Q_13](https://dual.sphysics.org/faq/#Q_13).
5. With [`PressureZeroing`](@ref), the density is set to the reference density and the pressure
   is computed from the density with the state equation.
   This option is not recommended. The other options yield significantly better results.
6. With [`PressureMirroring`](@ref), the density is set to the reference density. The pressure
   is not used. Instead, the fluid pressure is mirrored as boundary pressure in the
   momentum equation.
   This option is not recommended due to stability issues. See [`PressureMirroring`](@ref)
   for more details.
   Pressure mirroring also applies to TLSPH and rigid-body boundary models.
   In EDAC, the mirrored pressure is used in the momentum equation,
   the pressure evolution equation, and the average-pressure reduction.
   Mirroring makes the pressure diffusion contribution from a fluid-boundary pair zero.

With WCSPH or EDAC using [`SummationDensity`](@ref) and [`ShepardKernelCorrection`](@ref),
Adami and Bernoulli boundaries with an equation of state use a provisional density
to compute the boundary particle volumes in the Shepard normalization. This pass uses
the uncorrected fluid density and, for EDAC, the pressure from the ODE state. If the predicted
pressure cannot yield a positive, finite density with a built-in equation of state,
or if a custom equation of state is used, the provisional volume uses the boundary
particle's initial hydrodynamic density. Supply positive, finite `initial_density`
values for pressure extrapolation with an equation of state.

After Shepard normalization, the boundary pressure and density are recomputed
from the corrected fluid density for the force calculation. This one-pass predictor
does not solve for a common boundary density across the two stages.

Adami and Bernoulli walls that exert forces on an [`ImplicitIncompressibleSPHSystem`](@ref)
must not have a state equation. The fluid is incompressible, so the wall density is the
initial density. The wall pressure is extrapolated from the fluid pressure in every
iteration of the IISPH pressure solve, and these walls require the default fluid–wall
interaction. See [IISPH pressure extrapolation](@ref iisph_pressure_extrapolation).

#### 1. [`AdamiPressureExtrapolation`](@ref)

The pressure of the boundary particles is obtained by extrapolating the pressure of the fluid
according to [Adami et al., 2012](@cite Adami2012).
The pressure of a boundary particle ``b`` is given by
```math
p_b = \frac{\sum_f (p_f + \rho_f (\bm{g} - \bm{a}_b) \cdot \bm{r}_{bf}) W(\Vert r_{bf} \Vert, h)}{\sum_f W(\Vert r_{bf} \Vert, h)},
```
where the sum is over all fluid particles, ``\rho_f`` and ``p_f`` denote the density and pressure of fluid particle ``f``, respectively,
``r_{bf} = r_b - r_f`` denotes the difference of the coordinates of particles ``b`` and ``f``,
``\bm{g}`` denotes the gravitational acceleration acting on the fluid, and ``\bm{a}_b`` denotes the acceleration of the boundary particle ``b``.
```@docs
    AdamiPressureExtrapolation
```

#### 2. [`BernoulliPressureExtrapolation`](@ref)
Identical to the pressure ``p_b`` calculated via [`AdamiPressureExtrapolation`](@ref),
but with an added dynamic pressure term:
```math
p_b = \frac{\sum_f (p_f + p_{f,\mathrm{dyn}} + \rho_f (\bm{g} - \bm{a}_b) \cdot \bm{r}_{bf}) W(\Vert r_{bf} \Vert, h)}{\sum_f W(\Vert r_{bf} \Vert, h)},
```
with
```math
p_{f,\mathrm{dyn}} = \frac{1}{2} \, \text{factor} \, \rho_f
\left(
\frac{(\bm{v}_b - \bm{v}_f) \cdot \bm{r}_{bf}}{\Vert \bm{r}_{bf} \Vert}
\right)^2,
```
where ``\bm{v}_f`` is the fluid velocity and ``\bm{v}_b`` is the boundary velocity.
This implementation-specific term raises the boundary pressure based on the normal
component of the relative boundary-fluid velocity and is not taken from a literature formula.

```@docs
    BernoulliPressureExtrapolation
```

#### 5. [`PressureZeroing`](@ref)

This is the simplest way to implement dummy boundary particles.
The density of each particle is set to the reference density and the pressure to the
reference pressure (the corresponding pressure to the reference density by the state equation).
```@docs
    PressureZeroing
```

#### 6. [`PressureMirroring`](@ref)

Instead of calculating density and pressure for each boundary particle, we modify the
boundary pressure used in the pressure-acceleration operator.
With [`SummationDensity`](@ref), this corresponds to modifying the pressure force
```math
\bm{F}_a^{p} = -m_a \sum_b m_b \left( \frac{p_a}{\rho_a^2} + \frac{p_b}{\rho_b^2} \right) \nabla_a W_{ab},
```
to replace the unknown density ``\rho_b`` if ``b`` is a boundary particle by the reference density
and the unknown pressure ``p_b`` if ``b`` is a boundary particle by the pressure ``p_a`` of the
interacting fluid particle. The force therefore becomes
```math
\bm{F}_a^{p} = -m_a \sum_f m_f \left( \frac{p_a}{\rho_a^2} + \frac{p_f}{\rho_f^2} \right) \nabla_a W_{af}
-m_a \sum_b m_b \left( \frac{p_a}{\rho_a^2} + \frac{p_a}{\rho_0^2} \right) \nabla_a W_{ab},
```
where the first sum is over all fluid particles and the second over all boundary particles.

This approach was first mentioned by [Akinci et al. (2012)](@cite Akinci2012) and written down in this form
by [Band et al. (2018)](@cite Band2018a).
```@docs
    PressureMirroring
```

### No-slip conditions

For the interaction of dummy particles and fluid particles, [Adami et al. (2012)](@cite Adami2012)
impose a no-slip boundary condition by assigning a wall velocity ``v_w`` to the dummy particle.

The wall velocity of particle ``a`` is calculated from the prescribed boundary particle
velocity ``v_a`` and the smoothed velocity field
```math
v_w = 2 v_a - \frac{\sum_b v_b W_{ab}}{\sum_b W_{ab}},
```
where the sum is over all fluid particles.
The wall velocity is computed in this way for all density calculators.
For IISPH, it is available before the advection prediction and pressure solve.

In IISPH the continuity term uses the physical wall velocity at the current evaluation
time. Only the viscosity term uses the no-slip ghost velocity, which is computed from
the current fluid velocity before the pressure solve.

By choosing the viscosity model [`ViscosityAdami`](@ref) for `viscosity`, a no-slip
condition is imposed. It is recommended to choose `nu` in the order of either the kinematic
viscosity parameter of the adjacent fluid or the equivalent from the artificial parameter
`alpha` of the adjacent fluid (``\nu = \frac{\alpha h c }{2d + 4}``). When omitting the
viscous interaction (default `viscosity=nothing`), a free-slip wall boundary
condition is applied.

!!! warning
    The viscosity model [`ArtificialViscosityMonaghan`](@ref) for [`BoundaryModelDummyParticles`](@ref)
    has not been verified yet.

### [Corrections](@id boundary_corrections)

When the adjacent fluid system or boundary model uses a [correction](@ref corrections) with a kernel gradient
that is not antisymmetric, i.e., [`KernelCorrection`](@ref), [`GradientCorrection`](@ref),
[`BlendedGradientCorrection`](@ref) or [`MixedKernelGradientCorrection`](@ref),
the pressure acceleration cannot use
``\nabla_{r_b} W(\Vert r_b - r_a \Vert, h) = -\nabla_{r_a} W(\Vert r_a - r_b \Vert, h)``.
Instead, each of the two particles uses its own corrected kernel gradient, e.g.,
for [`ContinuityDensity`](@ref),
```math
\bm{f}_{ab}^{p}
= -\frac{m_a m_b}{\rho_a \rho_b}
\left( p_a \tilde{\nabla}_{r_a} W_{ab} - p_b \tilde{\nabla}_{r_b} W_{ba} \right),
```
where ``\tilde{\nabla}_{r_a} W_{ab}`` is the corrected kernel gradient of the fluid particle ``a``
and ``\tilde{\nabla}_{r_b} W_{ba}`` is the corrected kernel gradient of the boundary particle ``b``.
The latter is computed with the `gradient_correction` of the boundary model. With `gradient_correction=nothing`,
the boundary gradient is uncorrected, even when the fluid uses a correction.
With [`ContinuityDensity`](@ref), the density of the boundary particles also evolves with the
corrected kernel gradient of the boundary particles.

For WCSPH with [`AdamiPressureExtrapolation`](@ref) or
[`BernoulliPressureExtrapolation`](@ref), the built-in pressure formulations instead use
the fluid's corrected gradient for both pressure terms. This preserves equilibrium at
uniform pressure. The boundary gradient is still used for boundary continuity and the
transport-velocity operators.

For a [`TotalLagrangianSPHSystem`](@ref) or a [`RigidBodySystem`](@ref), the kernel gradient
at each boundary particle uses the smoothing kernel, smoothing length and correction of the
boundary model. Its smoothing kernel and smoothing length must match those of the fluid
systems. The smoothing kernel of the [`TotalLagrangianSPHSystem`](@ref) is used for solid
mechanics instead.
The correction values of the boundary particles and, with [`SummationDensity`](@ref), their
density are sums over the hydrodynamic neighborhood in the current configuration,
i.e., over all particles of fluids, boundaries and structures, including the structure itself,
within the compact support of the boundary model, using their hydrodynamic masses and
densities.

The correction of the boundary model may differ from the correction of the fluid.
Pairs of a fluid particle and a structure particle at the same position are skipped only
when both endpoint gradients vanish there. The two corrections can therefore be configured
independently, including when only the boundary model uses [`KernelCorrection`](@ref) or
[`MixedKernelGradientCorrection`](@ref).

## Repulsive Particles

Boundaries modeled as boundary particles which exert forces on the fluid particles ([Monaghan, Kajtar, 2009](@cite Monaghan2009)).
The force on fluid particle ``a`` due to boundary particle ``b`` is
```math
\bm{f}_{ab} = m_a \left(\tilde{\bm{f}}_{ab} - m_b \Pi_{ab}
\nabla_{r_a} W(\Vert r_a - r_b \Vert, h)\right)
```
with
```math
\tilde{\bm{f}}_{ab} =
\frac{K}{\beta^{n-1}} \frac{\bm{r}_{ab}}
{\Vert \bm{r}_{ab} \Vert (\Vert \bm{r}_{ab} \Vert - d)}
\Phi(\Vert \bm{r}_{ab} \Vert, h),
```
where ``m_a`` and ``m_b`` are the masses of fluid particle ``a`` and boundary particle ``b``
respectively, ``\bm{r}_{ab} = \bm{r}_a - \bm{r}_b`` is the difference of the coordinates of particles
``a`` and ``b``, ``d`` denotes the boundary particle spacing and ``n`` denotes the number of
dimensions (see [Monaghan & Kajtar, 2009](@cite Monaghan2009), Equation (3.1) and [Valizadeh & Monaghan, 2015](@cite Valizadeh2015)).
The implemented repulsive acceleration ``\tilde{\bm{f}}_{ab}`` does not depend on the particle masses.
The denominator ``\Vert \bm{r}_{ab} \Vert - d`` is clipped from below by ``d/100`` in the
implementation to avoid the singularity at ``\Vert \bm{r}_{ab} \Vert = d``.
Here, ``\Phi`` denotes the 1D Wendland C4 kernel, normalized to ``1.77`` for ``q=0``
([Monaghan & Kajtar, 2009](@cite Monaghan2009), Section 4), with ``\Phi(r, h) = w(r/h)`` and
```math
w(q) =
\begin{cases}
  (1.77/32) (1 + (5/2)q + 2q^2)(2 - q)^5  & \text{if } 0 \leq q < 2 \\
  0                                       & \text{if } q \geq 2.
\end{cases}
```

The boundary particles are assumed to have uniform spacing by the factor ``\beta`` smaller
than the expected fluid particle spacing.
For example, if the fluid particles have an expected spacing of ``0.3`` and the boundary particles
have a uniform spacing of ``0.1``, then this parameter should be set to ``\beta = 3``.
According to [Monaghan & Kajtar (2009)](@cite Monaghan2009), a value of ``\beta = 3`` for the Wendland C4 that
we use here is reasonable for most computing purposes.

The parameter ``K`` is used to scale the force exerted by the boundary particles.
In [Monaghan & Kajtar (2009)](@cite Monaghan2009), a value of ``gD`` is used for static tank simulations,
where ``g`` is the gravitational acceleration and ``D`` is the depth of the fluid.

The viscosity ``\Pi_{ab}`` is calculated according to the viscosity used in the
simulation. When a boundary density is needed, it is computed from the boundary
hydrodynamic mass and boundary particle spacing as ``m_b / d^n``.

### No-slip condition

By choosing the viscosity model [`ArtificialViscosityMonaghan`](@ref) for `viscosity`,
a no-slip condition is imposed. When omitting the viscous interaction
(default `viscosity=nothing`), a free-slip wall boundary condition is applied.

!!! warning
    The no-slip conditions for `BoundaryModelMonaghanKajtar` have not been verified yet.

```@docs
    BoundaryModelMonaghanKajtar
```

# [Open Boundaries](@id open_boundary)

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "system.jl")]
```

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "boundary_zones.jl")]
```

```@autodocs
Modules = [TrixiParticles]
Filter = t -> typeof(t) === typeof(TrixiParticles.planar_geometry_to_face)
```

# [Open Boundary Models](@id open_boundary_models)
We offer three models for open boundaries, with the choice depending on the specific problem and flow characteristics near the boundary:
1. [**Dynamical Pressure**](@ref dynamical_pressure): Highly robust and recommended for complex simulations with bidirectional flow.
2. [**Method of characteristics**](@ref method_of_characteristics): The method of characteristics is typically used in problems where tracking of wave propagation
    or flow in a domain that interacts with open boundaries (e.g., shock waves, wave fronts, or any behavior that depends on the direction of propagation) is needed.
    It avoids artificial reflections that could arise from boundary conditions. Limited to unidirectional flow.
3. [**Mirroring**](@ref mirroring): The mirroring method is often applied when the flow near the boundary is expected to behave in a way that is easier to model by using symmetry
    or when the fluid does not exhibit complex wave behavior near the boundary (e.g., free-surface flows and simple outflow).

## [Method of characteristics](@id method_of_characteristics)

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "method_of_characteristics.jl")]
```

The difficulty in non-reflecting boundary conditions, also called open boundaries, is to determine
the appropriate boundary values of the exact characteristics of the Euler equations.
Assuming the flow near the boundaries is normal to the boundary
and free of shock waves and significant viscous effects, it can be shown that three characteristic variables exist:

- ``J_1``, associated with convection of entropy and propagates at flow velocity,
- ``J_2``, downstream-running characteristics,
- ``J_3``, upstream-running characteristics.

[Giles (1990)](@cite Giles1990) derived those variables based on a linearized set of governing equations:
```math
J_1 = -c_s^2 (\rho - \rho_{\text{ref}}) + (p - p_{\text{ref}})
```
```math
J_2 = \rho c_s (v - v_{\text{ref}}) + (p - p_{\text{ref}})
```
```math
J_3 = - \rho c_s (v - v_{\text{ref}}) + (p - p_{\text{ref}})
```
where the subscript "ref" denotes the reference flow near the boundaries, which can be prescribed.

Specifying the reference variables is **not** equivalent to prescription of ``\rho``, ``v`` and ``p``
directly, since the perturbation from the reference flow is allowed.

[Lastiwka et al. (2009)](@cite Lastiwka2008) applied the method of characteristic to SPH and determined the number of variables that should be
**prescribed** at the boundary and the number which should be **propagated** from the fluid domain to the boundary:

- For an **inflow** boundary:
    - Prescribe *downstream*-running characteristics ``J_1`` and ``J_2``
    - Transmit ``J_3`` from the fluid domain (allow ``J_3`` to propagate upstream to the boundary).

- For an **outflow** boundary:
    - Prescribe *upstream*-running characteristic ``J_3``
    - Transmit ``J_1`` and ``J_2`` from the fluid domain.

Prescribing is done by simply setting the characteristics to zero. To transmit the characteristics from the fluid
domain, or in other words, to carry the information of the fluid to the boundaries, [Negi et al. (2020)](@cite Negi2020) use a Shepard Interpolation
```math
f_i = \frac{\sum_j^N f_j W_{ij}}{\sum_j^N W_{ij}},
```
where the ``i``-th particle is a boundary particle, ``f`` is either  ``J_1``, ``J_2`` or ``J_3`` and ``N`` is the set of
neighboring fluid particles.

To express pressure ``p``, density ``\rho`` and velocity ``v`` as functions of the characteristic variables, the system of equations
from the characteristic variables is inverted and gives
```math
 \rho - \rho_{\text{ref}} = \frac{1}{c_s^2} \left( -J_1 + \frac{1}{2} J_2 + \frac{1}{2} J_3 \right),
```
```math
u - u_{\text{ref}}= \frac{1}{2\rho c_s} \left( J_2 - J_3 \right),
```
```math
p - p_{\text{ref}} = \frac{1}{2} \left( J_2 + J_3 \right).
```
With ``J_1``, ``J_2`` and ``J_3`` determined, we can easily solve for the actual variables for each particle.

## [Mirroring](@id mirroring)
```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "mirroring.jl")]
```

## [Dynamical Pressure](@id dynamical_pressure)
```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "dynamical_pressure.jl")]
```

Unlike the [method of characteristics](@ref method_of_characteristics) or the [mirroring](@ref mirroring) method,
which compute the physical properties of buffer particles within the [`BoundaryZone`](@ref)
based on information from the fluid domain, this model directly solves the momentum equation for the buffer particles.

A key challenge arises from the truncated support close to the free surface within the [`BoundaryZone`](@ref).
This truncation leads to inaccurate evaluation of the pressure gradient.
To address this issue, [Zhang et al. (2025)](@cite Zhang2025) introduce an additional term
(second term in eq. (13) in [Zhang2025](@cite)) in the momentum equation:
```math
+ 2 p_b \sum_j \left( \frac{m_j}{\rho_i \rho_j} \right) \nabla W_{ij},
```
where ``p_b`` is the prescribed dynamical boundary pressure.
Note the positive sign, which compensates for the missing contribution due to the truncated support domain.
This term vanishes for particles with full kernel support.
Thus, it can be applied to all particles within the [`BoundaryZone`](@ref)
without the need to specifically identify those near the free surface.

To further handle incomplete kernel support, for example in the viscous term of the momentum equation,
the updated velocity of particles within the [`BoundaryZone`](@ref) is projected onto the face normal,
so that only the component in flow direction is kept.

When a shifting technique or transport velocity formulation is used with this boundary model,
the shifting velocity is modified near the free surface of the [`BoundaryZone`](@ref).
The free-surface region is defined as the layer within one compact support of the free surface;
inside this region, shifting is set to zero because the kernel support is incomplete.
From one to two compact supports away from the free surface, the shifting velocity is ramped
from zero to the unmodified value using a kernel-weighted transition.
Particles farther away from the free surface use the unmodified shifting velocity.
With integrated Sun shifting and `MomentumEquationTermSun2019()`, the buffer uses this
local shift to [transport its evolved velocity](@ref sun_field_transport), just as the
fluid does. A zone with a prescribed velocity samples the supplied profile instead and
does not add the Sun momentum term.

# Pressure Models
```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "boundary", "open_boundary", "pressure_model.jl")]
```
