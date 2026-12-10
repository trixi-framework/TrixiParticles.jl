# [First-order accuracy](@id first_order_accuracy)

A first-order accurate simulation has an error proportional to the particle spacing
``\Delta x`` under refinement: halving the spacing approximately halves the error.
For two unit-square runs with ``N_1`` and ``N_2`` particles per axis, the observed order
is ``\log(E_{N_1}/E_{N_2}) / \log(N_2/N_1)``. Specify the observable (for example,
velocity or pressure), its norm, and the reference solution when reporting an order.

For particle methods, distinguish this measured rate from **first-order consistency of
an operator**. A corrected gradient can reproduce the gradient of an affine field on
a given particle cloud. That property alone does not determine the error in a flow
where particle positions, density and pressure evolve together.

## [SPH corrections](@id sph_corrections)

Density and gradient corrections act on different quantities. With
[`SummationDensity`](@ref), `density_correction=ShepardKernelCorrection()` normalizes
the mass sum using volumes inferred from the *raw* summed densities. On a uniformly
stretched periodic lattice with equal masses, every particle has the same raw sum
``S``. The Shepard denominator is then ``\sum_b m_b W_{ab}/S=1``: normalization leaves
any density bias unchanged. Setting `gradient_correction=GradientCorrection()` instead
corrects the kernel gradient using the local moment matrix. The two keywords can be
used together; correcting the pressure gradient does not correct an inaccurate
pressure value supplied by the [WCSPH](@ref wcsph) equation of state.

### Pair forces and conservation

Gradient corrections generally make a particle pair's two kernel gradients asymmetric.
If either particle's hydrodynamic correction can produce an asymmetric gradient, the
solver selects the eight-argument pressure formulation. Both directed evaluations use
the same two gradients with reversed roles, preserving pairwise linear momentum. If
``\nabla W_b=-\nabla W_a``, this formulation reduces to the usual symmetric one. A
corrected gradient need not be parallel to the particle separation, however, so the
force need not be central and angular momentum is not generally conserved.

When [EDAC](@ref edac) average-pressure reduction is enabled, two interacting EDAC
particles use the arithmetic mean of their local pressure offsets. Both evaluations
then use identical reduced pressures. This does not imply a conservation guarantee
for interactions between schemes with different pressure formulations.

In fluid–structure interaction, the hydrodynamic correction uses the kernel and
smoothing length of the boundary model, independently of the structural kernel of a
[`TotalLagrangianSPHSystem`](@ref). For both that system and a [`RigidBodySystem`](@ref),
the structure's [`BoundaryModelDummyParticles`](@ref) can specify its own
`gradient_correction`. See [Boundary corrections](@ref boundary_corrections) for the
fluid and wall contributions to the pressure acceleration.

### Shifting with summation density

Particles move with the transport velocity ``v+\delta v``. With summation density,
moving the particles changes the density directly; the continuity-equation terms of
[`ConsistentShiftingSun2019`](@ref) only apply to [`ContinuityDensity`](@ref). In the
Taylor–Green vortex, an aligned lattice produced a transient under strain; a relaxed
start reduced it. Even on the relaxed cloud, the WCSPH pressure response made the
physical velocity compensate the compressive part of the shift. The study also tests an
experimental projection that reduces the shift's contribution to the raw density rate.
The projection and the local strain and pair-separation speed comparisons are
validation controls for WCSPH summation density. The continuity-density cases below
use standard Sun shifting with the density transport correction. The reported errors
use the **physical** velocity for all methods.

## Taylor–Green and shear-wave results compared

The table gives time-RMS, mass-weighted relative velocity errors at ``192^2`` particles,
with Wendland C6, ``h/\Delta x=2.5``, ``c=10`` and ``\nu=0.01``. Rows use standard Sun
shifting unless otherwise specified; “none” means no density or gradient correction.
Both summation studies used relaxed particles. The reported Taylor–Green continuity
runs started on a lattice, whereas the shear-wave continuity runs started on a relaxed
cloud, so their differences cannot be attributed to the flow alone. The continuity
runs use the constant-preserving Sun (2019) shifting term; WCSPH with continuity
density also uses density diffusion.

| Formulation | Correction and shifting | Taylor–Green | Shear wave |
|:--|:--|--:|--:|
| EDAC, summation | None | 0.0812% | 0.00627% |
| EDAC, summation | Gradient | 0.0790% | 0.00575% |
| EDAC, continuity | Gradient | 0.0954% | 0.00515% |
| WCSPH, continuity | Gradient | 0.0930% | 0.00519% |
| WCSPH, summation | None | 0.933% | 0.369% |
| WCSPH, summation | Shepard + gradient | 0.668% | 0.279% |
| WCSPH, summation | Shepard + gradient, pair separation | 0.261% | 0.171% |
| WCSPH, summation | Shepard + gradient, projected Sun (2 iterations) | 0.191% | 0.123% |
| WCSPH, summation | Shepard + gradient, projected Sun (5 iterations) | 0.163% | 0.130% |

**EDAC convergence depends on the reference problem.** From ``128^2`` to ``192^2``,
uncorrected EDAC summation had observed velocity order 0.28 against the incompressible
Taylor–Green reference, but 2.07 against the finite-sound-speed shear wave. Similar
velocity errors can also hide a pressure improvement: on the ``192^2`` shear wave,
gradient correction reduced EDAC summation's pressure RMS from 0.00145 to 0.000074.
The shear-wave pressure error includes the mean because the exact pressure is zero;
the Taylor–Green pressure plots subtract the mean error.

**For WCSPH summation, smaller errors did not imply first-order convergence.** On the
``192^2`` shear wave, Shepard + gradient with standard Sun reproduced the shear amplitude
to 0.0026%, yet the spurious transverse velocity was 0.210% of the reference velocity
RMS. Pair separation (`strain_coefficient=:auto`) reduced the total velocity error on
both flows without a projection solve. Projected Sun gave the lowest WCSPH summation
velocity error among the tested shifts, but five iterations did better on Taylor–Green
and two did better on the shear wave. For example, with five iterations the finest-step
orders were 0.71 and 0.66, respectively. These periodic tests do not establish an
asymptotic rate or a recommendation for walls or free surfaces.

## Reproducing the periodic studies

### Periodic correction consistency

The manufactured-field study measures interpolation, density, gradient and pressure-force
errors on a periodic line, square or cube. It includes neighbors across the periodic
seams. Refining a symmetric lattice at fixed ``h/\Delta x=2`` tests the operators in
isolation. A corrected gradient can exhibit second-order scaling in this test without
giving second-order convergence of a time-dependent flow. From the repository root in
an environment with the validation dependencies, pass the dimension (1, 2 or 3; default 2):

```bash
julia --project=. validation/corrections/validation_corrections.jl 3
```

The moving-particle Taylor–Green study measures kinetic-energy decay, velocity and
pressure errors, and runtime for EDAC and WCSPH with both density calculators:

```bash
julia -t 4 --project validation/corrections/validation_tgv_decay.jl
julia --project validation/corrections/plot_tgv_decay.jl
```

### Periodic decaying shear wave

On the periodic unit square, ``v_x=e^{-4\pi^2\nu t}\sin(2\pi y)``, ``v_y=0``, ``\rho=1``
and ``p=0`` solve the viscous equations at finite sound speed. The validation checks
the shear amplitude, transverse motion, full physical velocity and absolute pressure
error over time. Run the four-method regression and plot its saved results with:

```bash
julia -t 4 --project validation/shear_wave_2d/validation_shear_wave_2d.jl
julia --project validation/shear_wave_2d/plot_shear_wave.jl
```

For the TGV-selected methods and uncorrected controls in all four formulations, run
`validation/shear_wave_2d/compare_tgv_methods.jl` instead; it uses the same plot script.

## Correction API

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("general", "corrections.jl")]
```
