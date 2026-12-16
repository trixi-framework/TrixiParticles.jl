# Changelog

TrixiParticles.jl follows the interpretation of
[semantic versioning (semver)](https://julialang.github.io/Pkg.jl/dev/compatibility/#Version-specifier-format-1)
used in the Julia ecosystem. Notable changes will be documented in this file for human readability.

## Version 0.6.0

### API Changes

- Replaced the `correction` keyword of `WeaklyCompressibleSPHSystem`,
  `EntropicallyDampedSPHSystem`, and `BoundaryModelDummyParticles` with
  `density_correction`, `gradient_correction`, and `force_correction`.
  Use `density_correction=ShepardKernelCorrection()` for density normalization,
  `gradient_correction` for kernel/gradient corrections, and `force_correction` for
  `AkinciFreeSurfaceCorrection` (#1285).
- Custom functions passed as `pressure_acceleration` must accept both pair gradients
  (`W_a`, `W_b`) when either interacting system uses an asymmetric gradient correction
  (#1289).
- Adami and Bernoulli walls that exert forces on an `ImplicitIncompressibleSPHSystem`
  must not have a state equation, since the fluid is incompressible, and must use the
  default fluid–wall interaction (#1394).
- The relaxation parameter `omega` of `ImplicitIncompressibleSPHSystem` must be between
  0 and 1 (exclusive), since the relaxed Jacobi scheme can diverge for `omega >= 1`
  (#1394).

### Features

- Added a 2D free-slip vortex validation comparing WCSPH and EDAC pressure forces
  and flow errors near stationary walls and in the interior.
- `ImplicitIncompressibleSPHSystem` supports GPU execution, also in single precision.
- Added `PlanarFreeSlip` to complete the viscous stencil of WCSPH and EDAC fluids
  at stationary parallel walls using reflected fluid velocities.
- Added experimental dynamic dummy masses to `PlanarFreeSlip` for WCSPH with
  summation density.
- Added opt-in reflected continuity and EDAC pressure compression at planar free-slip walls.

### Important Bugfixes

- Fixed SPH correction updates to apply density corrections before pressure and update
  boundary, gradient, and surface quantities in consistent phases across fluid and
  structure systems (#1284).
- Fixed Shepard density correction to handle invalid normalization coefficients,
  finalize corrected density before pressure evaluation, and use evolved continuity
  density for particle volumes during density reinitialization (#1292).
- Fixed a stale boundary-density cache in Shepard-corrected WCSPH and EDAC with summation
  density and Adami or Bernoulli pressure extrapolation. Shepard normalization now uses
  a boundary density predicted from the current fluid state (#1368).
- Updated Zhang open-boundary pressures before dummy-wall pressure extrapolation so
  the wall uses the current inlet or outlet pressure regardless of system order (#1368).
- Fixed the coupling of IISPH with Adami and Bernoulli walls. The pressure solve treated
  the wall pressure as zero, while the forces used the extrapolated wall pressure. The
  wall pressure is now extrapolated from the fluid pressure in every iteration of the
  pressure solve, so the forces satisfy the solved density balance. The solve runs after
  the pressure updates of all other systems, whose pressure the walls can also extrapolate.
  With these walls, the solve starts from zero pressure and terminates on the average
  absolute density error. This changes results and requires more iterations, about
  3 times as many in the 2D dam break example (#1394).
- Fixed the IISPH prediction to use the no-slip velocity of Adami and Bernoulli walls
  computed from the current fluid velocity (#1394).
- Fixed the IISPH density prediction to use the velocity of moving walls, and made the
  IISPH prediction independent of the order of systems (#1394).
- Fixed missing off-diagonal pressure contributions in IISPH `PressureBoundaries` rows
  (#1394).
- Fixed `ImplicitIncompressibleSPHSystem` in single precision, where parameters with
  default values were not converted to the element type of the system.
- Fixed `KernelCorrection` to fall back to uncorrected gradients for invalid normalization
  coefficients and preserve Float32 boundary correction caches (#1291).
- Fixed gradient correction matrices to use raw kernel gradients, scale-independent
  singularity detection, and identity fallback. Added validation of blended correction
  factors and preserved boundary cache element types (#1290).
- Fixed `MixedKernelGradientCorrection` to assemble its matrix from the kernel-corrected
  raw gradient and preserve matching cache element types (#1288).
- Fixed linear-momentum conservation for corrected pressure forces, made EDAC
  average-pressure reduction pair-symmetric, and applied exact fluid-structure pressure
  reaction forces (#1289).
- Fixed EDAC pressure reduction to share a spatially constant reference across connected
  fluids, preserving affine pressure gradients and reciprocal pressure forces (#1359).
- Fixed viscous momentum conservation for asymmetric corrected fluid gradients and removed
  the dependence of mirrored ghost reconstruction on unrelated fluid correction caches
  (#1359).
- Sun particle shifting uses the radial kernel gradient for particle regularization and
  excludes zero-distance interactions to avoid spurious self-shifting and clustering (#1359).

## Version 0.5.6

### Features

- Added history-dependent static and kinetic friction to `RigidContactModel` for
  rigid-wall and rigid-rigid contact. Tangential spring history requires
  `UpdateCallback(interval=1)` and currently supports CPU backends (#1126).
- Added optional suppression of attractive pressure forces at sparsely wetted boundaries
  through `AdamiPressureExtrapolation(anti_sticking_threshold=...)`. The default threshold
  of zero disables this anti-sticking technique (#1315).
- Added an optional Makie recipe for rendering two- and three-dimensional particle systems
  with `plot`, `plot!`, `trixi2makie`, and `trixi2makie!` (#1257).

## Version 0.5.5

### API Changes

- `load_geometry` now closes 2D `.asc` and `.dxf` curves by default. Use `close_curve=false`
  for intentional open curves. `ComplexShape`, geometric `intersect` and `setdiff`, and
  `SignedDistanceField` with `use_for_boundary_packing=true` now require closed
  geometries (#1187).
- Boundary models of `TotalLagrangianSPHSystem` and `RigidBodySystem` now support
  `SummationDensity` and kernel corrections over the current hydrodynamic neighborhood
  (#1351).

### Features

- Added the normalized one-dimensional `WendlandC6Kernel` (#1418).
- The Taylor–Green example uses the same seeded, relaxed layout for continuity and
  summation density. Select `particle_layout=:perturbed` or `:lattice` for comparisons
  (#1418).
- Added `BoundaryModelDummyParticles(initial_condition; fluid_system, ...)`, which infers
  kernel, smoothing length, correction, and state equation from the adjacent fluid system.
  `OpenBoundarySystem` now defaults to `BoundaryModelMirroringTafuni` and infers its
  buffer size from the fluid system (#1145).

### Important Bugfixes

- `ConsistentShiftingSun2019()` and the default `ParticleShiftingTechnique()` use each
  particle's shift to transport momentum and evolved density in WCSPH and EDAC, preserving
  uniform fields on single-fluid stencils. Integrated Sun shifting also transports EDAC
  pressure. Setting EDAC `alpha=0` disables pressure diffusion while retaining compression
  and shift transport (#1419).
- The Taylor–Green reference uses the configured box length, density, and physical
  viscosity. Its timestep is bounded by both `h / (4 * (c + abs(U)))` and `h^2 / (8nu)`.
  Validation now compares pressure up to one global offset and exports the pressure
  fluctuation for every particle (#1418).
- Physical viscosity (Morris, Adami, their SGS variants, and Carreau–Yasuda) now
  bounds the squared distance below by `epsilon * h^2` instead of adding it to
  every denominator. This changes viscous forces even at fixed `h / Δx` (#1418).
- Fixed plane interpolation coordinates to match the requested bounds and corrected
  filtering of tensor-valued interpolation results (#1183).
- Fixed EDAC with `KernelCorrection`, `GradientCorrection`, `BlendedGradientCorrection` and
  `MixedKernelGradientCorrection`, whose correction values were never computed, and fixed
  `ShepardKernelCorrection` not being applied to the density with `SummationDensity` (#1218).
- Fixed stale connectivity, normals, and bounding boxes after geometry face deletion.
  The new `delete_faces(geometry, indices)` function returns a geometry with the selected
  faces removed and derived data rebuilt (#1190).
- Fixed zero vertex normals in triangle meshes being normalized to `NaN` for degenerate
  or duplicated faces (#1191).
- Fixed `RectangularTank` to trim overlapping fluid regions to the tank dimensions,
  handle empty fluid regions, and validate sizes, boundary layers, and spacing ratio (#1198).
- Fixed `sample_boundary` to respect `boundary_thickness` and the offset implied by
  `place_on_shell`. Added a matching `boundary_thickness` keyword to `ParticlePackingSystem`
  so boundary packing uses the sampled thickness (#1199).
- Fixed validation of `SphereShape` cutout bounds and `extrude_geometry` direction
  dimensionality, zero directions, and non-positive extrusion layer counts (#1200).
- Fixed 3D `BoundaryZone` validation to reject collinear or non-orthogonal face edges
  and inconsistent face normals before sampling particles (#1202).
- Fixed surface-tension configuration checks across fluid systems and corrected the
  Morris surface tension curvature when more than one fluid system uses a surface
  normal method (#1214).
- Fixed configuration validation to reject mixing `ImplicitIncompressibleSPHSystem`
  with `EntropicallyDampedSPHSystem` (#1217).
- Fixed double-counted Monaghan–Kajtar repulsion in the TVF momentum and
  background-pressure shifting operators (#1344).
- Shared the physical fluid-pair momentum operator with structure reactions so
  transport-only terms do not contribute to structural loads (#1345).
- Fixed correction-cache updates after open-boundary interpolation and particle transfers
  so callback-based particle shifting uses current density and gradients (#1353).
- Fixed the no-slip wall velocity for `SummationDensity`, `ContinuityDensity`,
  `PressureZeroing`, and `PressureBoundaries`. With IISPH, Adami and Bernoulli
  extrapolation now provide the wall velocity before advection prediction (#1361).
- Fixed corrected WCSPH pressure forces at Adami/Bernoulli dummy boundaries to use the
  fluid-side gradient, removing spurious constant-pressure forces while retaining
  the exact opposite structural reaction (#1369).

## Version 0.5.4

### API Changes

- Replaced the experimental `MechanicalWorkCalculatorCallback` with
  `MechanicalWorkCalculator`, which can be passed as a custom quantity to
  `PostprocessCallback` (#1228).
- The smoothing kernel and smoothing length of a `BoundaryModelDummyParticles` of a
  `TotalLagrangianSPHSystem` or `RigidBodySystem` must now be the same as those of all
  fluid systems in the simulation (#1338, #1348).
- A `BoundaryModelDummyParticles` with `SummationDensity` is no longer accepted for a
  `TotalLagrangianSPHSystem` or `RigidBodySystem`. The boundary density was never computed
  for structures, so this combination behaved like `PressureZeroing`, which can be used
  instead (#1341).
- The `correction` of a `BoundaryModelDummyParticles` of a `TotalLagrangianSPHSystem` or
  `RigidBodySystem` must now be `nothing`. Previously, it was ignored or caused an error
  (#1342).
- `ViscosityCarreauYasuda` now bounds the distance used to estimate the pairwise shear rate
  from below by `shear_rate_epsilon` times the pair-averaged smoothing length. The existing
  `epsilon` keyword now only regularizes the viscous force (#1207).

### Features

- Added GPU support for particle packing (#1296).
- `StepsizeCallback` now applies a capillary timestep limit at interfaces between fluid
  systems that use the same Morris surface-tension model (#1024).
- Added the `ThrustCalculator` custom quantity to calculate the hydrodynamic force exerted by
  interacting fluid systems on a `TotalLagrangianSPHSystem` along a given `direction` (#1229).
- Added `StructureMotionCalculator`, a custom quantity for the `PostprocessCallback`
  that reconstructs displacement, deformation gradient and rotation
  of a `TotalLagrangianSPHSystem` around a point in the initial configuration (#1356).
- Added `plot(system, sol)` and `plot(system, v_ode, u_ode, semi)` to plot the particles
  of a single system, which allows coloring by per-particle quantities via `zcolor` (#1298).

### Performance

- Improved multithreaded TLSPH performance on NUMA systems by initializing runtime
  arrays in parallel (#1294).
- Added a profiling timer for transport-velocity updates (#1319).

### Important Bugfixes

- Fixed the viscous force on structures in fluid-structure interaction, which had the wrong
  sign (#1348).
- Fixed the fluid–structure pressure acceleration of fluids with `KernelCorrection`,
  `GradientCorrection`, `BlendedGradientCorrection` or `MixedKernelGradientCorrection` to use
  the smoothing kernel and smoothing length of the boundary model at the structure particles
  instead of those of the `TotalLagrangianSPHSystem`. Also fixed the assembly of the
  correction matrix, which made `GradientCorrection` have no effect and
  `BlendedGradientCorrection` depend on the order of the neighbors, so results with these
  corrections change. `DensityDiffusionAntuono` now always uses the uncorrected kernel
  gradient (#1342).
- Fixed pressure mirroring for TLSPH and rigid-body neighbors and for EDAC momentum,
  pressure diffusion, and average-pressure reduction at walls and structures.
  With a boundary viscosity, `PressureMirroring` now computes the wall velocity of the
  no-slip condition, which was zero before (#1341).
- Fixed the advection prediction of `ImplicitIncompressibleSPHSystem` depending on the
  order of the systems in the `Semidiscretization`. The densities and predicted velocities
  of systems that are updated later in the same step were taken from the previous update.
  This affected `PressureBoundaries` and simulations with multiple IISPH systems (#1341).
- Fixed structure-fluid reaction forces with asymmetric corrected fluid kernel
  gradients by evaluating the fluid-first gradient directly. The continuity equation
  of `RigidBodySystem` boundaries with `ContinuityDensity` now uses the kernel gradient
  of the boundary model instead of the corrected fluid gradient (#1338).

### Bugfixes

- Fixed the IISPH pressure solve to use the correct neighbor coordinates for other IISPH
  systems and walls using `PressureBoundaries` (#1216).
- Fixed precomputed neighborhood searches when query and neighbor particle counts differ
  (#1350).
- Fixed restarting with EDAC from solution objects (#1213) and from VTK files (#1297).
- Fixed the IISPH pressure solver to clear stale density error contributions of
  zero-pressure particles instead of retaining them in the termination condition (#1215).
- Fixed incorrect `hydrodynamic_density` values in GPU VTK output for dummy-particle
  boundaries using `ContinuityDensity` (#1330).
- Fixed characteristic open boundaries to keep fallback values local to each boundary zone
  and reject unsupported bidirectional zones (#1203).
- Fixed the sign of the quadratic term in `ArtificialViscosityMonaghan` (#1295).
- Fixed `RectangularShape` handling of coordinate-dependent density in hydrostatic pressure
  initialization and prevented coordinate perturbation from changing the global random state (#1196).
- Fixed the custom quantities `kinetic_energy`, `total_mass`, `max_pressure`, `min_pressure`,
  `avg_pressure`, `max_density`, `min_density` and `avg_density` to only take active particles
  into account (#1184).
- Fixed asymmetric DEM contact forces near coincidence by using a pair-local
  radius scale for the near-zero distance cutoff (#1347).
- Fixed unnecessary right-hand-side evaluations after state-mutating callbacks when using
  `SymplecticPositionVerlet` (#1264).
- Fixed matrix point inputs, including non-contiguous views, for winding-number algorithms
  and `SignedDistanceField`. `WindingNumberJacobson()` now defaults to non-hierarchical
  winding when no geometry is provided (#1188).
- Restored boundary-layer sampling and signed-distance field export in the
  `complex_shape_3d.jl` example (#1308).

### Documentation

- Added a tutorial on visualizing particle data and fields interpolated with
  `interpolate_plane_2d` using Plots.jl (#1298).
- Added a tutorial for setting up 2D simulations from geometry files, including a curved
  pipe and a coastline dam-break basin (#1094).
- Added a Poiseuille-flow example and validation case for `ViscosityCarreauYasuda`
  (#1207).
- Fixed mathematical inconsistencies in the SPH documentation, including incorrect
  formulas, inconsistent force-vs-acceleration notation, and wrong LaTeX text-mode
  commands (#1086).

## Version 0.5.3

### Features

- Added normal vectors to `InitialCondition`, with automatic computation for boundary
  particles generated by `RectangularTank` and `SphereShape` (#1036).
- Added configurable system-pair interactions through the `interaction_matrix` keyword
  of `Semidiscretization`, allowing interactions to be disabled or replaced with custom
  interaction functions (#1057).
- Added `flush` keyword argument to `InfoCallback` to flush `stdout` after each output,
  useful for monitoring progress in real-time on clusters or batch systems (#1246).
- Added the number of split integration time steps to the `InfoCallback` output
  when a `SplitIntegrationCallback` is used (#1194).

### Important Bugfixes

- Fixed signed-distance constraints in `ParticlePackingSystem` when using a separate
  interpolation smoothing length (#1189).
- Fixed open boundaries with periodic boundary zones (#1237).
- Fixed Bernoulli pressure extrapolation for moving wall boundaries and wall boundary
  restarts with `ContinuityDensity` (#1201).
- Fixed `StepsizeCallback` for inviscid simulations (#1244).

## Version 0.5.2

### API Changes

- Migrated to the new SciML stack with SciMLBase 3, dropping support for older versions
  of the SciML ecosystem (#1171).
- `DensityReinitializationCallback` now requires the `Semidiscretization` as second
  positional argument, i.e. `DensityReinitializationCallback(system, semi; ...)`.
  The previous one-argument syntax was removed because it did not behave as expected (#1181).

### Features
- Added the ability to restart simulations from VTK solution files generated by `SolutionSavingCallback`.
  Users can now pass the `restart_with` keyword argument to `semidiscretize` (#1190).
- Added vortex street example (#1221).

### Important Bugfixes

- Fixed density reinitialization for systems with inactive buffer particles (#1181).
- Fixed `SteadyStateReachedCallback` interval handling (#1180).

## Version 0.5.1

### Features

- Implemented stage-level coupling for split integration (#1049).
- Added `MechanicalWorkCalculatorCallback` (#940).

### Important Bugfixes

- Fixed empty PVD collections in `SolutionSavingCallback` output and incorrect metadata
  when using `save_times` (#1176).
- Fixed `DensityDiffusionAntuono` on GPUs (#1193).
- Fixed `SortingCallback` (#1178).
- Fixed interpolation with `cut_off_bnd=false` and `interpolate_wall_velocity=true` (#1185).
- Fixed interpolation from a `PostprocessCallback` on GPUs (#1192).
- Fixed interpolation with different smoothing length on the GPU (#952).
- Disabled shifting in the free-surface region of `OpenBoundarySystem` with
  `BoundaryModelDynamicalPressureZhang` and ramp it only between one and two compact
  supports away from the free surface (#1195).

## Version 0.5

### API Changes

- Clipping of negative pressure values in the `BoundaryModelDummyParticles` is now disabled
  by default and can be enabled with the keyword argument `clip_negative_pressure=true` (#1143).
- The example files are now loading sub-packages of OrdinaryDiffEq.jl instead of
  OrdinaryDiffEq.jl itself. For example, `using OrdinaryDiffEqLowStorageRK` instead of
  `using OrdinaryDiffEq` (#1154).
- `DensityDiffusionAntuono` now only has the kwarg `delta` and no positional
  arguments (#1142).
- Return type of `vtk2trixi` changed to `NamedTuple` including an optional
  `:initial_condition` field if `create_initial_condition=true` is passed (#959).
- Public system constructors now use keyword arguments for configuration values.
  This affects `WeaklyCompressibleSPHSystem`, `EntropicallyDampedSPHSystem`,
  `ImplicitIncompressibleSPHSystem`, `TotalLagrangianSPHSystem`, `DEMSystem`,
  and `BoundaryDEMSystem`.

#### Migration Guide for Keyword-Based System Constructors

The initial condition remains the only positional argument for the affected system
constructors. All method, material, and configuration arguments that were previously
passed positionally now need to be passed as keywords.
Existing optional keyword arguments remain available. For example, the
`density_calculator` keyword of `EntropicallyDampedSPHSystem` still defaults to
`SummationDensity()`.

Here are examples, where `ic` is the initial condition, `kernel` is the
smoothing kernel, and `h` is the smoothing length:

```julia
WeaklyCompressibleSPHSystem(ic, density_calculator, state_equation, kernel, h;
                            kwargs...)
# becomes
WeaklyCompressibleSPHSystem(ic; smoothing_kernel=kernel, smoothing_length=h,
                            density_calculator, state_equation, kwargs...)

EntropicallyDampedSPHSystem(ic, kernel, h, sound_speed; kwargs...)
# becomes
EntropicallyDampedSPHSystem(ic; smoothing_kernel=kernel, smoothing_length=h,
                            sound_speed, kwargs...)

ImplicitIncompressibleSPHSystem(ic, kernel, h, reference_density; kwargs...)
# becomes
ImplicitIncompressibleSPHSystem(ic; smoothing_kernel=kernel, smoothing_length=h,
                                reference_density, kwargs...)

TotalLagrangianSPHSystem(ic, kernel, h, young_modulus, poisson_ratio; kwargs...)
# becomes
TotalLagrangianSPHSystem(ic; smoothing_kernel=kernel, smoothing_length=h,
                         young_modulus, poisson_ratio, kwargs...)

DEMSystem(ic, contact_model; kwargs...)
# becomes
DEMSystem(ic; contact_model, kwargs...)

BoundaryDEMSystem(ic, normal_stiffness)
# becomes
BoundaryDEMSystem(ic; normal_stiffness)
```

### Performance

- Greatly improved GPU performance of WCSPH and TLSPH
  (#1128, #1117, #1124, #1125, #1130, #1116, #1139, #1149).
  See [#1131](https://github.com/trixi-framework/TrixiParticles.jl/issues/1131)
  for a detailed breakdown including benchmark results.

### Features

- Added a `SortingCallback` that can be used to sort particles by their spatial location
  to improve performance (#1044).

### Important Bugfixes

- Fixed a bug where `DensityDiffusionAntuono` could not be used together with open
  boundaries and `BoundaryModelDynamicalPressureZhang` (#1043).
- Fixed a bug where no-slip boundary conditions were not applied correctly when not using
  `ViscosityAdami` (#1089).

## Version 0.4.4

### API Changes

- Custom quantities called in the `PostprocessCallback` are now passed CPU arrays when
  the simulation is run on a GPU (#1065).

### Features

- Added `StateEquationAdaptiveCole` an adaptive sound speed version of the Cole state equation (#875).
- Added `RigidBodySystem` that supports rigid body dynamics for FSI (#1076).
- Added `RigidContactModel` that supports rigid-wall and rigid-rigid collisions (#1090, #1091).
- Added a specialized neighborhood search for TLSPH self-interaction (#1016).
- Added CFL condition for TLSPH and split integration (#1030).
- Added new validation case hydrostatic water column (#724).
- Added Carreau–Yasuda non-Newtonian viscosity model (#1010).

### Important Bugfixes

- Fixed the periodic array of cylinders example file (#975).
- A `StepsizeCallback` can now be used with open boundaries (#1074).
- Fixed a bug with no-slip boundary conditions when using any viscosity model other than `ViscosityAdami` (#1089).

### Documentation

- Added a new tutorial for rigid body dynamics (#1095).
- Better overview page for tutorials (#1093).

## Version 0.4.3

### API Changes

- Added the keyword `coordinates_eltype` to `RectangularTank`,
  `RectangularShape` and `SphereShape`, which defaults to `Float64` (#956).

- Added keywords `element_type` and `coordinates_eltype` to `vtk2trixi` (#991)

### Features
- Added support for ASCII STL files with multiple patches as separate geometries,
  plus a function `extrude_geometry` and a union operation for `TrixiParticles.TriangleMesh` (#962).

- Added an `RCRWindkesselModel` open-boundary pressure model as a lumped-parameter
  description of vascular systems (#935, #1019, #992).

- Added support for FP64 coordinates when using FP32 GPU computations, fixing
  stability issues at high resolutions (#956).

- Added a new `LaguerreGaussKernel` smoothing kernel (#893).

- Added GPU and FP32 support for DEM (#979).

### Performance
- Improved GPU performance with shifting up to a factor of 10x (#974, #993).

- Significantly improved GPU performance of TLSPH (#1014).

## Version 0.4.2

### API Changes

- Keyword argument `n_clamped_particles` of the `TotalLagrangianSPHSystem`
  has been deprecated in favor of a new kwarg `clamped_particles`.

### Features

- Added `OscillatingMotion2D` to create an oscillating `PrescribedMotion` combining
  translation and rotation (#915).
- Added `BoundaryModelDynamicalPressureZhang` for `OpenBoundarySystem` (#900).
- Added `PrescribedMotion` to clamped particles in `TotalLagrangianSPHSystem` (#896).
- Added new boundary density calculator `PressureBoundaries` specifically for
  `ImplicitIncompressibleSPHSystem` (#946).
- Included wall velocity in interpolation (#941).
- 2D dam break validation now compares against the results from De Courcy et al. (#934).
- Improved performance of `TotalLagrangianSPHSystem` on GPUs (#968).

### Important Bugfixes

- Fixed transport velocity formulation with tensile instability control (#948).
- Fixed `TotalLagrangianSPHSystem` close to open boundaries (#954).
- `extrude_geometry` now doesn't adjust the particle spacing (#965).
- Reduced overhead of `UpdateCallback` when no update operations are performed (#973).

## Version 0.4.1

### Features

- Added an incompressible SPH solver `ImplicitIncompressibleSPHSystem` (#751).
- Added `SplitIntegrationCallback` to integrate the `TotalLagrangianSPHSystem`s
  in a `Semidiscretization` separately from the other systems (#794).

### Important Bugfixes

- Fixed `kernel_grad` threshold with single precision and small particle spacing (#913).
- Fixed error with `UpdateCallback` when `SaveSolutionCallback` comes first in the
  `CallbackSet` (#924).
- Fixed error when using shifting techniques without `UpdateCallback` (#925).
- Updated program flow diagram (#917).

## Version 0.4

### API Changes

- Renamed `BoundarySPHSystem` to `WallBoundarySystem` and the keyword argument
  `movement` to `prescribed_motion`.

- Renamed `OpenBoundarySPHSystem` to `OpenBoundarySystem`.

- Renamed `BoundaryMovement` to `PrescribedMotion`. The `movement_function` must now be
  a function of `(x, t)` returning the *new position* instead of an offset.
  For example, `movement_function(t) = SVector(t, 0.0)` now needs to be
  `movement_function(x, t) = x + SVector(t, 0.0)`.

- Renamed directory `solid` to `structure` in the examples file tree.
  VTK files for the `TotalLagrangianSPHSystem` are now also called `structure_*`.

- Renamed keyword argument `n_fixed_particles` of the `TotalLagrangianSPHSystem`
  to `n_clamped_particles`.

- API for `OpenBoundarySystem` and `BoundaryZone` changed.
  It is now possible to pass multiple `BoundaryZone`s to a single `OpenBoundarySystem`.
  Reference values are now assigned individually to each `BoundaryZone`. (#866)

- Rename keyword arguments `plane` and `plane_normal` for `BoundaryZone` to `boundary_face` and `face_normal` (#597).

- The argument of `TransportVelocityAdami` is now a keyword argument.
  `TransportVelocityAdami(1000.0)` now becomes
  `TransportVelocityAdami(background_pressure=1000.0)` (#884).

- Combined transport velocity formulation (TVF) and particle shifting technique (PST) into
  one unified framework.
  The keyword argument `transport_velocity` now changed to `shifting_technique`.
  The `ParticleShiftingCallback` has been removed. To use PST, use the `UpdateCallback`
  instead, and pass `shifting_technique=ParticleShiftingTechniqueSun2017()` to the system (#884).

- Renamed the keyword argument `tlsph` to `place_on_shell` for `ParticlePackingSystem`,
  `sample_boundary`, `extrude_geometry`, `RectangularShape`, and `SphereShape` (#814).

- Custom quantity functions passed to `SolutionSavingCallback` or `PostprocessCallback`
  that were not using the documented API but were functions of
  `(system, v_ode, u_ode, semi, t)` now need to be functions
  of `(system, dv_ode, du_ode, v_ode, u_ode, semi, t)` (#879).

- Renamed `each_moving_particle` to `each_integrated_particle`,
  `n_moving_particles` to `n_integrated_particles`
  and `active_particles` to `each_active_particle`.

### Features

- Added consistent particle shifting by Sun et al. (2019) as `ConsistentShiftingSun2019` (#888).


## Version 0.3.2
### Features

- **Open boundaries**:
  - Averaging of the inflow velocities has been added as an option. (#833)
  - New mirroring methods 0th order, 1st order and simple mirroring have been added. (#855)

- **TLSPH**:
  - The option to add artificial viscosity has been added to increase stability of FSI. (#869)


### Important Bugfixes

- Fix the coordinates used for TLSPH in Adami extrapolation (#853)
- Fix PST for small smoothing length factors (#834)
- The TVF model has been improved to integrate correctly with time stepping (#864)


## Version 0.3.1

### Features

- **Simplified SGS Viscosity Models**: Added ViscosityMorrisSGS and ViscosityAdamiSGS,
  which implement a simplified Smagorinsky-type sub-grid-scale viscosity. (#753)

- **Multithreaded Integration Array**: Introduced a new array type for CPU backends
  that enables multithreaded broadcasting, delivering speed-ups of up to 5× on systems
  with many threads when combined with thread pinning. (#722)

- **Tensile Instability Control (TIC)**: Implemented TIC to mitigate tensile
  instability artifacts in simulations. (#769)

- **DXF file format support**: Import complex geometries using the DXF file format. (#821)

- **Improved Plane interpolation**: Massively improved interpolation performance for planes (#763).

### GPU

 - Make PST GPU-compatible (#813).

 - Make open boundaries GPU-compatible (#773).

 - Make interpolation GPU-compatible (#812).

### Important Bugfixes

 - Fix validation setups (#801).

 - Calculate interpolated density instead of computed density when using interpolation (#808).

 - Fix allocations with Julia 1.10 (#809).

 - Fix Tafuni extrapolation for open boundaries (#829).

## Version 0.3

### API Changes

- Rescaled the Wendland kernels by a factor of 2 to be consistent with literature.
  This requires adjusting the previously used smoothing length for the Wendland Kernels
  by dividing them by 2 as well to obtain the same results (#775).

- API for custom quantities and functions in the `PostprocessCallback` changed (#755).

- The API for choosing parallelization backends changed. The keyword argument `data_type`
  in `semidiscretize` was removed and a keyword argument `parallelization_backend` was added
  to `Semidiscretization`. See [the docs on GPU support](@ref gpu_support) for more details.

### Features

- **Explicit Contact Models:** Added explicit contact models, `LinearContactModel` and `HertzContactModel`, to the DEM solver. (#756)

- **Particle Shifting Technique (PST) for Closed Systems:** Integrated the
  Particle Shifting Technique to enhance particle distribution, reduce clumping
  and prevent void regions due to tensile instability in closed system simulations. (#735)

- **Open Boundary Model:** Added an open boundary model based on Tafuni et al. (2018),
  utilizing mirroring and extrapolation to transfer fluid quantities to the buffer zones.
  This enhancement allows for more accurate handling of simulation boundaries in open systems,
  ensuring better consistency between the computed domain and its buffer areas. (#574)

- **Transport Velocity Formulation (TVF) for WCSPH Solver:** Added support for TVF
  to the WCSPH solver, improving the consistency and stability
  of weakly compressible SPH simulations. (#600)

### Refactoring

- **Variable Smoothing Length Structures:** Introduced new structures to support a variable
  smoothing length, providing enhanced flexibility in simulation configurations. (#736)

- **Flexible Parallelization Backend:** Improved the parallelization backend support,
  making it possible to switch the parallelization backend for single simulations. (#748)

- **Total Lagrangian SPH:** Added per-particle material parameters. (#740)

## Version 0.2.7

### Features

- Added the classic **Continuum Surface Force (CSF)** model based on Morris 2000 (#584), which computes
  surface tension as a **body force** proportional to curvature and directed along the interface normal.
  This method is efficient and accurate for capillary effects but does not explicitly conserve momentum.

- Added the classic **Continuum Surface Stress (CSS)** model based on Morris 2000 (#584), which is
  a **momentum-conserving** approach that formulates surface tension as the **divergence of a stress tensor**.
  However, it requires additional computation and stabilization to handle **high-density interfaces** and reduce numerical instabilities.

- Added `BoundaryZone` to allow for bidirectional flow (#623)

- Added the symplectic time integration scheme used in DualSPHysics (#716)

### Documentation

- Added documentation for time integration (#716)

### Testing

- Run CI tests on GPUs via Buildkite CI (#723)

### Bugs

- Fix GPU computations (#689)

## Version 0.2.6

### Features

- Support for surface tension was added to EDAC (#539)

### Refactored

- Surface normal calculation was moved from `surface_tension.jl` to `surface_normal_sph.jl` (#539)

## Version 0.2.5

### Features

- Add particle packing for 2D (.asc) and 3D (.stl) geometries (#529)

### Compatibility Changes

- Dropped support for Julia 1.9

## Version 0.2.4

### Features

- A method to prevent penetration of fast moving particles with solids was added (#498)
- Added the callback `SteadyStateReachedCallback` to detect convergence of static simulations (#601)
- Added ideal gas state equation (#607)
- Simulations can be run with `Float32` (#662)

### Documentation

- Documentation for GPU support was added (#660)
- A new user tutorial was added (#514)
- Several docs fixes (#663, #659, #637, #658, #664)

## Version 0.2.3

### Highlights

Transport Velocity Formulation (TVF) based on the work of Ramachandran et al. "Entropically damped artiﬁcial compressibility for SPH" (2019) was added.

## Version 0.2.2

### Highlights

Hotfix for threaded sampling of complex geometries.

## Version 0.2.1

### Highlights

Particle sampling of complex geometries from `.stl` and `.asc` files.

## Version 0.2.0

### Removed

Use of the internal neighborhood search has been removed and replaced with PointNeighbors.jl.

## Development Cycle 0.1

### Highlights

#### Discrete Element Method

A basic implementation of the discrete element method was added.

#### Surface Tension and Adhesion Model

A surface tension and adhesion model based on the work by Akinci et al., "Versatile Surface Tension and Adhesion for SPH Fluids" (2013) was added to WCSPH.

#### Support for Open Boundaries

Open boundaries using the method of characteristics based on the work of Lastiwka et al., "Permeable and non-reflecting boundary conditions in SPH" (2009) were added for WCSPH and EDAC.

## Pre Initial Release (v0.1.0)

This section summarizes the initial features that TrixiParticles.jl was released with.

### Highlights
#### EDAC

An implementation of EDAC (Entropically Damped Artificial Compressibility) was added,
which allows for more stable simulations compared to basic WCSPH and reduces spurious pressure oscillations.

#### WCSPH

An implementation of WCSPH (Weakly Compressible Smoothed Particle Hydrodynamics), which is the classical SPH approach.

Features:

- Correction schemes (Shepard (0. Order) ... MixedKernelGradient (1. Order))
- Density reinitialization
- Kernel summation and Continuity equation density formulations
- Flexible boundary conditions e.g. dummy particles with Adami pressure extrapolation, pressure zeroing, pressure mirroring...
- Moving boundaries
- Density diffusion based on the models by Molteni & Colagrossi (2009), Ferrari et al. (2009) and Antuono et al. (2010).


#### TLSPH

An implementation of TLSPH (Total Lagrangian Smoothed Particle Hydrodynamics) for solid bodies enabling FSI (Fluid Structure Interactions).
