@doc raw"""
    BoundaryModelDummyParticles(initial_density, hydrodynamic_mass,
                                density_calculator, smoothing_kernel,
                                smoothing_length; viscosity=nothing,
                                 state_equation=nothing, density_correction=nothing,
                                 gradient_correction=nothing, force_correction=nothing,
                                clip_negative_pressure=false,
                                reference_particle_spacing=0.0)

Boundary model for [`WallBoundarySystem`](@ref).

# Arguments
- `initial_density`: Vector holding the initial density of each boundary particle.
- `hydrodynamic_mass`: Vector holding the "hydrodynamic mass" of each boundary particle.
                       See [the docs](@ref boundary_models) for more information.
- `density_calculator`: Strategy to compute the hydrodynamic density of the boundary particles.
                        See [the docs](@ref boundary_models) for more information.
- `smoothing_kernel`: Smoothing kernel should be the same as for the adjacent fluid system.
                      For a [`TotalLagrangianSPHSystem`](@ref) or a [`RigidBodySystem`](@ref),
                      it must be the same as for all fluid systems in the simulation.
- `smoothing_length`: Smoothing length should be the same as for the adjacent fluid system.
                      For a [`TotalLagrangianSPHSystem`](@ref) or a [`RigidBodySystem`](@ref),
                      it must be the same as for all fluid systems in the simulation.

# Keywords
- `state_equation`:             This should be the same as for the adjacent fluid system
                                (see e.g. [`StateEquationCole`](@ref)).
- `density_correction`:         Density correction of the adjacent fluid system.
- `gradient_correction`:        Gradient correction of the adjacent fluid system.
                                It determines the kernel gradient at the boundary particles when the fluid
                                uses a correction with an asymmetric kernel gradient
                                (see [Corrections](@ref boundary_corrections)).
- `force_correction`:           Force correction of the adjacent fluid system.
- `viscosity`:                  Slip (default) or no-slip condition. See description below for further
                                information.
- `clip_negative_pressure=false`: Clip negative boundary pressures to avoid sticking
                                artifacts from attractive fluid-boundary forces at free
                                surfaces. Note that this is not a correct formulation
                                at interior boundaries (away from free surfaces).
                                Disable this option when simulating closed systems without
                                free surfaces to avoid artificially increased boundary
                                pressures that cause larger gaps between fluid and boundary
                                in areas of low pressure, against which the particle
                                shifting technique is fighting.
- `reference_particle_spacing`: The reference particle spacing used for weighting values at the boundary,
                                which is needed when using a surface-normal method.
# Examples
```jldoctest; output = false, setup = :(densities = [1.0, 2.0, 3.0]; masses = [0.1, 0.2, 0.3]; smoothing_kernel = SchoenbergCubicSplineKernel{2}(); smoothing_length = 0.1)
# Free-slip condition
boundary_model = BoundaryModelDummyParticles(densities, masses, AdamiPressureExtrapolation(),
                                             smoothing_kernel, smoothing_length)

# No-slip condition
boundary_model = BoundaryModelDummyParticles(densities, masses, AdamiPressureExtrapolation(),
                                             smoothing_kernel, smoothing_length,
                                             viscosity=ViscosityAdami(nu=1e-6))

# output
BoundaryModelDummyParticles(AdamiPressureExtrapolation, ViscosityAdami)
```
"""
struct BoundaryModelDummyParticles{DC, SE, CLIP, ELTYPE <: Real, VECTOR, K, V, COR, C}
    pressure           :: VECTOR # Vector{ELTYPE}
    hydrodynamic_mass  :: VECTOR # Vector{ELTYPE}
    state_equation     :: SE
    density_calculator :: DC
    smoothing_kernel   :: K
    smoothing_length   :: ELTYPE
    viscosity          :: V
    correction         :: COR
    cache              :: C
    # Store this both as field and type parameter to avoid annoying hand-written
    # `adapt_structure` functions.
    clip_negative_pressure::Bool

    function BoundaryModelDummyParticles(pressure, hydrodynamic_mass, state_equation,
                                         density_calculator, smoothing_kernel,
                                         smoothing_length, viscosity, correction,
                                         cache, clip_negative_pressure)
        return new{typeof(density_calculator), typeof(state_equation),
                   clip_negative_pressure, eltype(pressure), typeof(pressure),
                   typeof(smoothing_kernel), typeof(viscosity), typeof(correction),
                   typeof(cache)}(pressure, hydrodynamic_mass, state_equation,
                                  density_calculator, smoothing_kernel, smoothing_length,
                                  viscosity, correction, cache, clip_negative_pressure)
    end
end

@doc raw"""
    BoundaryModelDummyParticles(initial_condition;
                                fluid_system::AbstractFluidSystem,
                                initial_density=initial_condition.density,
                                hydrodynamic_mass=initial_condition.mass,
                                boundary_density_calculator=AdamiPressureExtrapolation(),
                                smoothing_kernel=system_smoothing_kernel(fluid_system),
                                smoothing_length=initial_smoothing_length(fluid_system),
                                viscosity=nothing,
                                state_equation=system_state_equation(fluid_system),
                                density_correction=correction_density(fluid_correction_configuration(fluid_system)),
                                gradient_correction=system_correction(fluid_system),
                                force_correction=correction_force(fluid_correction_configuration(fluid_system)),
                                clip_negative_pressure=false,
                                reference_particle_spacing=default_reference_particle_spacing(fluid_system))

High-level convenience constructor for dummy-particle wall models that infers the kernel,
smoothing length, corrections, and equation-of-state-related settings from the adjacent
`fluid_system`.
"""
function BoundaryModelDummyParticles(initial_condition;
                                     fluid_system::AbstractFluidSystem,
                                     initial_density=initial_condition.density,
                                     hydrodynamic_mass=initial_condition.mass,
                                     boundary_density_calculator=AdamiPressureExtrapolation(),
                                     smoothing_kernel=system_smoothing_kernel(fluid_system),
                                     smoothing_length=initial_smoothing_length(fluid_system),
                                     viscosity=nothing,
                                     state_equation=system_state_equation(fluid_system),
                                     density_correction=correction_density(fluid_correction_configuration(fluid_system)),
                                     gradient_correction=system_correction(fluid_system),
                                     force_correction=correction_force(fluid_correction_configuration(fluid_system)),
                                     clip_negative_pressure=false,
                                     reference_particle_spacing=default_reference_particle_spacing(fluid_system))
    return BoundaryModelDummyParticles(initial_density, hydrodynamic_mass,
                                       boundary_density_calculator, smoothing_kernel,
                                       smoothing_length;
                                       viscosity, state_equation, density_correction,
                                       gradient_correction, force_correction,
                                       clip_negative_pressure,
                                       reference_particle_spacing)
end

# The default constructor needs to be accessible for Adapt.jl to work with this struct.
# See the comments in general/gpu.jl for more details.
function BoundaryModelDummyParticles(initial_density, hydrodynamic_mass,
                                     density_calculator, smoothing_kernel,
                                     smoothing_length; viscosity=nothing,
                                     state_equation=nothing,
                                     density_correction=nothing,
                                     gradient_correction=nothing,
                                     force_correction=nothing,
                                     clip_negative_pressure=false,
                                     reference_particle_spacing=0.0)
    pressure = initial_boundary_pressure(initial_density, density_calculator,
                                         state_equation)
    NDIMS = ndims(smoothing_kernel)
    ELTYPE = eltype(smoothing_length)
    @assert length(initial_density) == length(hydrodynamic_mass)
    n_particles = length(initial_density)
    correction = resolve_correction_configuration(density_correction, gradient_correction,
                                                  force_correction)

    # The correction values use the same element type as the fluid's correction values,
    # so that the kernel gradients at the boundary particles don't change the precision.
    cache = (; create_cache_model(viscosity, n_particles, NDIMS)...,
             create_cache_model(initial_density, density_calculator, NDIMS)...,
             create_cache_correction(correction, initial_density, NDIMS, n_particles)...)

    # The pressure extrapolation already provides the sum of the kernel weights to interpolate
    # the fluid velocity for the no-slip condition. Other density calculators need it as well.
    # Use floating-point velocity storage even when the initial densities are integers.
    if !isnothing(viscosity) && !haskey(cache, :volume)
        cache = (; cache..., volume=similar(cache.wall_velocity, n_particles))
    end

    if state_equation !== nothing &&
       density_calculator isa
       Union{AdamiPressureExtrapolation, BernoulliPressureExtrapolation}
        all(density -> isfinite(density) && density > 0, initial_density) ||
            throw(ArgumentError("initial density of pressure-extrapolated boundary particles must be positive and finite"))
        cache = (; cache..., prediction_fallback_density=copy(initial_density))
    end

    # If the `reference_density_spacing` is set calculate the `ideal_neighbor_count`
    if reference_particle_spacing > 0
        # `reference_particle_spacing` has to be set for surface normals to be determined
        # Existing cache fields
        cache = (; cache..., reference_particle_spacing,
                 initial_colorfield=zeros(ELTYPE, n_particles),
                 colorfield=zeros(ELTYPE, n_particles),
                 neighbor_count=zeros(ELTYPE, n_particles))
    end

    return BoundaryModelDummyParticles(pressure, hydrodynamic_mass, state_equation,
                                       density_calculator, smoothing_kernel,
                                       smoothing_length, viscosity, correction, cache,
                                       clip_negative_pressure)
end

@inline function fluid_correction_configuration(fluid_system)
    # Fluids without correction support (such as IISPH) have no `correction` field.
    return hasproperty(fluid_system, :correction) ? fluid_system.correction : nothing
end

@inline function default_reference_particle_spacing(fluid_system)
    if hasproperty(fluid_system, :cache) &&
       hasproperty(fluid_system.cache, :reference_particle_spacing)
        return fluid_system.cache.reference_particle_spacing
    end

    return zero(eltype(fluid_system))
end

@inline function Base.ndims(boundary_model::BoundaryModelDummyParticles)
    return ndims(boundary_model.smoothing_kernel)
end

# The fluid-structure interaction calls `smoothing_kernel_grad(boundary_model, ...)` to
# compute the kernel gradient at the boundary particles of a structure, e.g., in the
# asymmetric pressure acceleration of a fluid with a corrected kernel gradient and in the
# continuity equation of the boundary particles. Like for a system, `smoothing_kernel_grad`
# and `smoothing_kernel_grad_unsafe` then use the smoothing kernel, smoothing length and
# correction of the boundary model together with the correction values below.
# A `TotalLagrangianSPHSystem` has its own kernel and correction matrix for solid mechanics.
@inline system_correction(model::BoundaryModelDummyParticles) = correction_gradient(model.correction)

@propagate_inbounds function kernel_correction_coefficient(model::BoundaryModelDummyParticles,
                                                           particle)
    return model.cache.kernel_correction_coefficient[particle]
end

@propagate_inbounds function dw_gamma(model::BoundaryModelDummyParticles, particle)
    return extract_svector(model.cache.dw_gamma, Val(ndims(model)), particle)
end

@propagate_inbounds function correction_matrix(model::BoundaryModelDummyParticles, particle)
    return extract_smatrix(model.cache.correction_matrix, Val(ndims(model)), particle)
end

@inline function clip_negative_pressure(::BoundaryModelDummyParticles{<:Any, <:Any, CLIP}) where {CLIP}
    return CLIP
end

@doc raw"""
    AdamiPressureExtrapolation(; pressure_offset=0, anti_sticking_threshold=0,
                                allow_loop_flipping=true, reconstruction_order=0)

`density_calculator` for `BoundaryModelDummyParticles`.

# Keywords
- `reconstruction_order=0`: Use the Adami weighted average (0), or a local affine
                            fit (1) of the acceleration-adjusted pressure samples.
                            The fit falls back to the average for rank-deficient or
                            poorly supported extrapolations.
- `pressure_offset=0`: Sometimes it is necessary to artificially increase the boundary pressure
                        to prevent penetration, which is possible by increasing this value.
- `anti_sticking_threshold=0`: Prevent sticking artifacts from isolated fluid particles
                        sticking to a boundary. These particles usually have a strongly
                        negative pressure, which pulls them onto the surface, where
                        they stick and slide around. This happens even with
                        `clip_negative_pressure=true`, because clipping only removes the
                        negative *boundary* pressure, not the negative *fluid* pressure.
                        To avoid this, the boundary pressure is raised to cancel the
                        attractive pressure force on boundary particles that are barely
                        covered by fluid. The measure of coverage is the fraction of
                        the kernel support of the boundary particle that is filled with
                        fluid. The suppression is full below `anti_sticking_threshold`
                        and ramps linearly to zero at twice that value.
                        Note that the coverage fraction is only about `0.25` for a particle
                        in the first layer of a fully wetted flat wall. A reasonable value
                        is therefore `0.1`, where the suppression vanishes at `0.2`.
                        The default `0` disables this entirely.
                        Disable this option when simulating closed systems without
                        free surfaces to avoid artificially increased boundary
                        pressures that cause larger gaps between fluid and boundary
                        in areas of low pressure, against which the particle
                        shifting technique is fighting.
- `allow_loop_flipping=true`: Allow to flip the loop order for the pressure extrapolation.
                        Disable to prevent error variations between simulations with
                        different numbers of threads.
                        Usually, the first (multithreaded) loop is over the boundary
                        particles and the second loop over the fluid neighbors.
                        When the number of boundary particles is larger than
                        `ceil(0.5 * nthreads())` times the number of fluid particles,
                        it is usually more efficient to flip the loop order and loop
                        over the fluid particles first.
                        The factor depends on the number of threads, as the flipped
                        loop is not thread parallelizable.
                        This can cause error variations between simulations with
                        different numbers of threads.
"""
struct AdamiPressureExtrapolation{ELTYPE, ANTI_STICKING, ORDER}
    pressure_offset         :: ELTYPE
    anti_sticking_threshold :: ELTYPE
    allow_loop_flipping     :: Bool

    function AdamiPressureExtrapolation(; pressure_offset=0, anti_sticking_threshold=0,
                                        allow_loop_flipping=true,
                                        reconstruction_order::Integer=0)
        reconstruction_order in (0, 1) ||
            throw(ArgumentError("pressure reconstruction order must be 0 or 1"))
        pressure_offset_,
        anti_sticking_threshold_ = promote(pressure_offset,
                                           anti_sticking_threshold)

        return new{typeof(pressure_offset_),
                   !iszero(anti_sticking_threshold_), Int(reconstruction_order)}(pressure_offset_,
                                                                                 anti_sticking_threshold_,
                                                                                 allow_loop_flipping)
    end
end

@inline affine_pressure(model) = false
@inline affine_pressure(::AdamiPressureExtrapolation{<:Any, <:Any, 1}) = true

@inline function anti_sticking(::AdamiPressureExtrapolation{<:Any, ANTI_STICKING}) where {ANTI_STICKING}
    return ANTI_STICKING
end

@doc raw"""
    BernoulliPressureExtrapolation(; pressure_offset=0, factor=1)

`density_calculator` for `BoundaryModelDummyParticles`.

# Keywords
- `pressure_offset=0`:   Sometimes it is necessary to artificially increase the boundary pressure
                         to prevent penetration, which is possible by increasing this value.
- `factor=1`         :   Setting `factor` allows to just increase the strength of the dynamic
                         pressure part.
- `allow_loop_flipping=true`: Allow to flip the loop order for the pressure extrapolation.
                              Disable to prevent error variations between simulations with
                              different numbers of threads.
                              Usually, the first (multithreaded) loop is over the boundary
                              particles and the second loop over the fluid neighbors.
                              When the number of boundary particles is larger than
                              `ceil(0.5 * nthreads())` times the number of fluid particles,
                              it is usually more efficient to flip the loop order and loop
                              over the fluid particles first.
                              The factor depends on the number of threads, as the flipped
                              loop is not thread parallelizable.
                              This can cause error variations between simulations with
                              different numbers of threads.

"""
struct BernoulliPressureExtrapolation{ELTYPE}
    pressure_offset     :: ELTYPE
    factor              :: ELTYPE
    allow_loop_flipping :: Bool

    function BernoulliPressureExtrapolation(; pressure_offset=0, factor=1,
                                            allow_loop_flipping=true)
        return new{eltype(pressure_offset)}(pressure_offset, factor, allow_loop_flipping)
    end
end

@doc raw"""
    PressureMirroring()

`density_calculator` for `BoundaryModelDummyParticles`.

!!! note
    This boundary model requires high viscosity for stability with WCSPH.
    It also produces significantly worse results than [`AdamiPressureExtrapolation`](@ref)
    and is not more efficient because smaller time steps are required due to more noise
    in the pressure.
    We added this model only for research purposes and for comparison with
    [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH).
"""
struct PressureMirroring end

@doc raw"""
    PressureZeroing()

`density_calculator` for `BoundaryModelDummyParticles`.

!!! note
    This boundary model produces significantly worse results than all other models and
    is only included for research purposes.
"""
struct PressureZeroing end

@doc raw"""
    PressureBoundaries(; time_step, omega=0.4)

`density_calculator` for `BoundaryModelDummyParticles`.

# Keywords
- `time_step`: Time step size used for the simulation (has to be the same as for the IISPH fluid system)
- `omega`: Relaxation parameter for the relaxed Jacobi scheme (has to be the same as for the IISPH fluid system)

!!! note
    This boundary model can only be used in combination with the [`ImplicitIncompressibleSPHSystem`](@ref).
"""
struct PressureBoundaries{ELTYPE}
    time_step::ELTYPE
    omega::ELTYPE

    function PressureBoundaries(; time_step, omega=0.4)
        return new{eltype(time_step)}(time_step, omega)
    end
end
function create_cache_model(initial_density::AbstractVector,
                            ::Union{SummationDensity, PressureMirroring, PressureZeroing},
                            NDIMS)
    density = copy(initial_density)

    return (; density)
end

function create_cache_model(initial_density::AbstractVector,
                            density_calculator::PressureBoundaries, NDIMS)
    ELTYPE = eltype(initial_density)
    n_particles = size(initial_density, 1)

    reference_density = first(initial_density)
    @assert all(rho -> isapprox(rho, reference_density), initial_density)
    density = copy(initial_density)

    a_ii = zeros(ELTYPE, n_particles)
    predicted_density = zeros(ELTYPE, n_particles)
    sum_d_ij_pj = zeros(ELTYPE, NDIMS, n_particles)
    sum_term = zeros(ELTYPE, n_particles)

    omega = density_calculator.omega
    time_step = density_calculator.time_step
    density_error = zeros(ELTYPE, n_particles)

    return (; reference_density, density, a_ii, predicted_density, sum_d_ij_pj, sum_term,
            omega, time_step, density_error)
end

function create_cache_model(initial_density::AbstractVector, ::ContinuityDensity, NDIMS)
    return (; initial_density)
end

function create_cache_model(initial_density::AbstractVector,
                            density_calculator::Union{AdamiPressureExtrapolation,
                                                      BernoulliPressureExtrapolation},
                            NDIMS)
    density = copy(initial_density)
    volume = similar(initial_density)

    cache = (; density, volume)
    affine_pressure(density_calculator) || return cache
    T = eltype(initial_density)
    n = length(initial_density)
    return (; cache..., pressure_mean_offset=zeros(T, NDIMS, n),
            pressure_offset_moment=zeros(T, NDIMS, NDIMS, n),
            pressure_cross_moment=zeros(T, NDIMS, n), pressure_affine_used=fill(false, n))
end

@inline create_cache_model(viscosity::Nothing, n_particles, n_dims) = (;)

function create_cache_model(viscosity, n_particles, n_dims)
    ELTYPE = eltype(viscosity.epsilon)

    wall_velocity = zeros(ELTYPE, n_dims, n_particles)

    return (; wall_velocity)
end

@inline function reset_pressure_moments!(cache)
    haskey(cache, :pressure_mean_offset) || return nothing
    set_zero!(cache.pressure_mean_offset)
    set_zero!(cache.pressure_offset_moment)
    set_zero!(cache.pressure_cross_moment)
    return nothing
end

@inline function reset_cache!(cache, viscosity::Nothing)
    set_zero!(cache.volume)
    reset_pressure_moments!(cache)
end

function reset_cache!(cache, viscosity)
    (; volume, wall_velocity) = cache

    set_zero!(volume)
    reset_pressure_moments!(cache)
    # Reset the accumulated fluid velocity interpolation used in `interpolate_fluid_velocity!`
    set_zero!(wall_velocity)

    return cache
end

function Base.show(io::IO, model::BoundaryModelDummyParticles)
    @nospecialize model # reduce precompilation time

    print(io, "BoundaryModelDummyParticles(")
    print(io, model.density_calculator |> typeof |> nameof)
    print(io, ", ")
    print(io, model.viscosity |> typeof |> nameof)
    print(io, ")")
end

@inline function density_calculator(model::BoundaryModelDummyParticles)
    return model.density_calculator
end

# Set the initial pressure to zero for visualization
function initial_boundary_pressure(initial_density, density_calculator, _)
    return zero(initial_density)
end

# For pressure zeroing, set the pressure to the reference pressure (zero with free surfaces)
function initial_boundary_pressure(initial_density, ::PressureZeroing, state_equation)
    return state_equation.(initial_density)
end

# With EDAC, just use zero pressure
function initial_boundary_pressure(initial_density, ::PressureZeroing, ::Nothing)
    return zero(initial_density)
end

@inline function current_density(v, model::BoundaryModelDummyParticles, system)
    return current_density(v, model.density_calculator, model)
end

@inline function current_density(v,
                                 ::Union{SummationDensity, AdamiPressureExtrapolation,
                                         PressureMirroring, PressureZeroing,
                                         BernoulliPressureExtrapolation,
                                         PressureBoundaries},
                                 model::BoundaryModelDummyParticles)
    # When using `SummationDensity`, the density is stored in the cache
    return model.cache.density
end

@inline function current_density(v, ::ContinuityDensity,
                                 model::BoundaryModelDummyParticles)
    # When using `ContinuityDensity`, the density is stored in the last row of `v`
    return view(v, size(v, 1), :)
end

@inline function current_pressure(v, model::BoundaryModelDummyParticles, system)
    return model.pressure
end

@inline function has_pressure_extrapolated_density(model::BoundaryModelDummyParticles{<:Union{AdamiPressureExtrapolation,
                                                                                              BernoulliPressureExtrapolation}})
    return !isnothing(model.state_equation)
end

@inline function update_density!(boundary_model::BoundaryModelDummyParticles,
                                 system, v, u, v_ode, u_ode, semi)
    (; density_calculator) = boundary_model

    compute_density!(boundary_model, density_calculator, system, v, u, v_ode, u_ode, semi)

    return boundary_model
end

function compute_density!(boundary_model,
                          ::Union{ContinuityDensity, AdamiPressureExtrapolation,
                                  BernoulliPressureExtrapolation,
                                  PressureMirroring, PressureZeroing},
                          system, v, u, v_ode, u_ode, semi)
    # No density update for `ContinuityDensity`, `PressureMirroring` and `PressureZeroing`.
    # For `AdamiPressureExtrapolation` and `BernoulliPressureExtrapolation`, the density is updated in `compute_pressure!`.
    # Only `SummationDensity` performs a density update.
    return boundary_model
end

@inline function update_pressure!(boundary_model::BoundaryModelDummyParticles,
                                  system, v, u, v_ode, u_ode, semi)
    (; density_calculator) = boundary_model

    compute_pressure!(boundary_model, density_calculator, system, v, u, v_ode, u_ode, semi)

    return boundary_model
end

@inline function update_density_correction_values!(boundary_model::BoundaryModelDummyParticles,
                                                   system, v, u, v_ode, u_ode, semi)
    (; correction) = boundary_model
    density_correction = correction_density(correction)

    compute_boundary_correction_values!(boundary_model, system, density_correction, u,
                                        v_ode, u_ode, semi)

    return boundary_model
end

@inline function update_density_correction!(boundary_model::BoundaryModelDummyParticles,
                                            system, v, u, v_ode, u_ode, semi)
    (; correction, density_calculator) = boundary_model
    density_correction = correction_density(correction)

    kernel_correct_density!(boundary_model, v, u, v_ode, u_ode, semi,
                            density_correction,
                            density_calculator)

    return boundary_model
end

@inline function update_gradient_correction!(boundary_model::BoundaryModelDummyParticles,
                                             system, v, u, v_ode, u_ode, semi)
    gradient_correction = correction_gradient(boundary_model.correction)

    compute_boundary_correction_values!(boundary_model, system, gradient_correction, u,
                                        v_ode, u_ode, semi)
    compute_gradient_correction_matrix!(gradient_correction, boundary_model, system, u,
                                        v_ode, u_ode, semi)

    return boundary_model
end

@inline function compute_boundary_correction_values!(boundary_model, system, correction, u,
                                                     v_ode, u_ode, semi)
    return boundary_model
end

function compute_boundary_correction_values!(boundary_model, system,
                                             ::ShepardKernelCorrection, u,
                                             v_ode, u_ode, semi)
    return compute_shepard_coeff!(system, current_coordinates(u, system), v_ode, u_ode,
                                  semi,
                                  boundary_model.cache.kernel_correction_coefficient;
                                  kernel_data=boundary_model)
end

function compute_boundary_correction_values!(boundary_model, system,
                                             correction::KernelCorrection,
                                             u, v_ode, u_ode, semi)
    return compute_correction_values!(system, correction, current_coordinates(u, system),
                                      v_ode, u_ode, semi,
                                      boundary_model.cache.kernel_correction_coefficient,
                                      boundary_model.cache.dw_gamma;
                                      kernel_data=boundary_model)
end

function kernel_correct_density!(boundary_model, v, u, v_ode, u_ode, semi,
                                 correction, density_calculator)
    return boundary_model
end

function kernel_correct_density!(boundary_model, v, u, v_ode, u_ode, semi,
                                 corr::ShepardKernelCorrection, ::SummationDensity)
    boundary_model.cache.density ./= boundary_model.cache.kernel_correction_coefficient
end

function compute_gradient_correction_matrix!(correction, boundary_model, system, u,
                                             v_ode, u_ode, semi)
    return system
end

function compute_gradient_correction_matrix!(corr::Union{GradientCorrection,
                                                         BlendedGradientCorrection,
                                                         MixedKernelGradientCorrection},
                                             boundary_model,
                                             system, u, v_ode, u_ode, semi)
    (; cache) = boundary_model
    (; correction_matrix) = cache

    system_coords = current_coordinates(u, system)

    compute_gradient_correction_matrix!(correction_matrix, system, system_coords,
                                        v_ode, u_ode, semi, corr;
                                        kernel_data=boundary_model)
end

function compute_density!(boundary_model, ::SummationDensity, system, v, u, v_ode, u_ode,
                          semi)
    (; cache) = boundary_model
    (; density) = cache # Density is in the cache for SummationDensity

    # Use the kernel and smoothing length of the boundary model. For structures, this also
    # selects the hydrodynamic neighborhood (see `has_hydrodynamic_neighborhood`).
    summation_density!(system, semi, u, u_ode, density; particles=eachparticle(system),
                       kernel_data=boundary_model)
end

function compute_density!(boundary_model, ::PressureBoundaries, system, v, u, v_ode, u_ode,
                          semi)
    (; density) = boundary_model.cache

    summation_density!(system, semi, u, u_ode, density; particles=eachparticle(system))
end

function compute_pressure!(boundary_model, ::Union{SummationDensity, ContinuityDensity},
                           system, v, u, v_ode, u_ode, semi)
    @threaded semi for particle in eachparticle(system)
        @inbounds apply_state_equation!(boundary_model,
                                        current_density(v, system, particle), particle)
    end

    return boundary_model
end

@propagate_inbounds function apply_state_equation!(boundary_model, density, particle)
    pressure = boundary_model.state_equation(density)

    # This is determined statically and has therefore no overhead.
    if clip_negative_pressure(boundary_model)
        # Clip pressure to avoid sticking artifacts from negative pressures at free surfaces.
        pressure = max(pressure, 0)
    end

    boundary_model.pressure[particle] = pressure
end

@propagate_inbounds function apply_state_equation!(boundary_model::BoundaryModelDummyParticles{<:Any,
                                                                                               Nothing},
                                                   density, particle)
    # Contact-only wall setups can reuse dummy particles for rigid contact without
    # configuring a hydrodynamic state equation. In that case, keep the auxiliary wall
    # pressure at zero because it is only meaningful for fluid-coupled updates.
    boundary_model.pressure[particle] = 0
end

function compute_pressure!(boundary_model,
                           ::Union{AdamiPressureExtrapolation,
                                   BernoulliPressureExtrapolation},
                           system, v, u, v_ode, u_ode, semi)
    extrapolate_boundary_pressure!(boundary_model, system, v, u, v_ode, u_ode, semi,
                                   boundary_model.viscosity)

    @trixi_timeit timer() "inverse state equation" @threaded semi for particle in
                                                                      eachparticle(system)
        compute_adami_density!(boundary_model, system, v, particle)
    end
end

function predict_pressure_extrapolated_density!(boundary_model, system, v, u, v_ode, u_ode,
                                                semi)
    # The provisional pass only supplies volumes for Shepard normalization. Skip the
    # no-slip velocity interpolation; the final extrapolation computes it once.
    extrapolate_boundary_pressure!(boundary_model, system, v, u, v_ode, u_ode, semi,
                                   nothing)

    @threaded semi for particle in eachparticle(system)
        predict_adami_density!(boundary_model, particle)
    end

    return boundary_model
end

function extrapolate_boundary_pressure!(boundary_model, system, v, u, v_ode, u_ode, semi,
                                        viscosity)
    (; pressure, cache) = boundary_model
    (; allow_loop_flipping) = boundary_model.density_calculator

    set_zero!(pressure)

    # Set `volume` to zero. When using a viscosity model, the `wall_velocity` is also set to zero.
    reset_cache!(cache, viscosity)

    system_coords = current_coordinates(u, system)

    # Use enabled neighbor systems for the pressure extrapolation. This lets phase-specific
    # walls isolate their auxiliary pressure state with the same ordered interaction matrix
    # used for pairwise RHS dispatch.
    @trixi_timeit timer() "compute boundary pressure" begin
        foreach_system(semi) do neighbor_system
            has_system_interaction(system, neighbor_system, semi) || return

            v_neighbor_system = wrap_v(v_ode, neighbor_system, semi)
            u_neighbor_system = wrap_u(u_ode, neighbor_system, semi)

            neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

            # This is an optimization for simulations with large and complex boundaries.
            # Especially in 3D simulations with large and/or complex structures outside
            # of areas with permanent flow.
            # Note: The version iterating neighbors first is not thread-parallelizable
            #       and thus not GPU-compatible.
            # The factor is based on the achievable speed-up of the thread parallelizable version.
            # Use the parallel version if the number of boundary particles is not much larger
            # than the number of fluid particles.
            n_boundary_particles = nparticles(system)
            n_fluid_particles = nparticles(neighbor_system)
            speedup = ceil(Int, Threads.nthreads() / 2)
            is_gpu = system_coords isa AbstractGPUArray
            condition_boundary = n_boundary_particles < speedup * n_fluid_particles
            parallelize = is_gpu || condition_boundary || !allow_loop_flipping

            # Loop over boundary particles and then the neighboring fluid particles
            # to extrapolate fluid pressure to the boundaries.
            boundary_pressure_extrapolation!(Val(parallelize), boundary_model, system,
                                             neighbor_system, system_coords,
                                             neighbor_coords, v, v_neighbor_system, semi;
                                             viscosity)
        end
    end

    return boundary_model
end

# Use this function to avoid passing closures to Polyester.jl with `@batch` (`@threaded`).
# Otherwise, `@threaded` does not work here with Julia ARM on macOS.
# See https://github.com/JuliaSIMD/Polyester.jl/issues/88.
function compute_adami_density!(boundary_model, system, v, particle)
    (; pressure, state_equation, cache, viscosity) = boundary_model

    @inbounds pressure[particle] = normalized_boundary_pressure(boundary_model, particle)

    update_extrapolated_wall_velocity!(cache, viscosity, system, v, particle)

    # Apply inverse state equation to compute density (not used with EDAC)
    inverse_state_equation!(cache.density, state_equation, pressure, particle)
end

@inline function update_extrapolated_wall_velocity!(cache, viscosity, system, v, particle)
    if @inbounds cache.volume[particle] > eps()
        compute_wall_velocity!(viscosity, system, v, particle)
    end
    return nothing
end

@inline function update_extrapolated_wall_velocity!(cache, ::Nothing, system, v, particle)
    return nothing
end

@inline function predict_adami_density!(boundary_model, particle)
    (; state_equation, cache) = boundary_model
    p = normalized_boundary_pressure(boundary_model, particle)
    # A raw kernel sum can underestimate fluid density near incomplete support. If the
    # resulting pressure has no admissible inverse, use the initial hydrodynamic density.
    fallback = @inbounds cache.prediction_fallback_density[particle]
    @inbounds cache.density[particle] = predict_density_from_pressure(state_equation, p,
                                                                      fallback)
end

@inline function normalized_boundary_pressure(boundary_model, particle)
    p = @inbounds boundary_model.pressure[particle]
    volume = @inbounds boundary_model.cache.volume[particle]
    if volume > eps()
        p /= volume
    end

    if affine_pressure(boundary_model.density_calculator)
        p = affine_boundary_pressure(boundary_model, particle, p, volume)
    end

    # Clip pressure to avoid sticking artifacts at free surfaces when requested.
    if clip_negative_pressure(boundary_model)
        p = max(p, 0)
    end

    return p
end

# Compute the intercept at the wall particle in centered, dimensionless coordinates.
# For the weighted covariance C, 1 + μᵀ C⁻¹ μ is the squared amplification of
# sample perturbations in the intercept. Reject excessive extrapolation, even if
# the covariance is technically full rank (e.g. at the outermost dummy layer).
@inline function affine_boundary_pressure(model, a, average, weight)
    (; cache, state_equation) = model
    @inbounds cache.pressure_affine_used[a] = false
    p = average
    if weight > eps() && isfinite(weight)
        dims = Val(ndims(model))
        mu = extract_svector(cache.pressure_mean_offset, dims, a) / weight
        C = extract_smatrix(cache.pressure_offset_moment, dims, a) / weight -
            mu * permutedims(mu)
        cross = extract_svector(cache.pressure_cross_moment, dims, a) / weight -
                average * mu
        scale = norm(C)
        if isfinite(scale) && scale > 0
            B = C / scale
            if det(B) > sqrt(eps(eltype(C)))
                # Bound norm of the equivalent extrapolation weights.
                l = (inv(B) * mu) / scale
                amplification = one(scale) + dot(mu, l)
                intercept = average - dot(l, cross)
                if 1 <= amplification <= 64 &&
                   valid_affine_pressure(state_equation, intercept)
                    @inbounds cache.pressure_affine_used[a] = true
                    p = intercept
                end
            end
        end
    end
    if !valid_affine_pressure(state_equation, p) &&
       haskey(cache, :prediction_fallback_density)
        # If both the fit and the average leave the inverse-EOS domain, use the
        # initial value instead of carrying state forward from an earlier stage.
        return state_equation(@inbounds cache.prediction_fallback_density[a])
    end
    return isfinite(p) ? p : zero(p)
end

@inline valid_affine_pressure(state_equation, p) = isfinite(p)
@inline function valid_affine_pressure(state_equation::Union{StateEquationCole,
                                                             StateEquationAdaptiveCole,
                                                             StateEquationIdealGas}, p)
    return predict_density_from_pressure(state_equation, p, zero(p)) > 0
end

function compute_pressure!(boundary_model,
                           ::Union{PressureMirroring, PressureZeroing, PressureBoundaries},
                           system, v, u, v_ode, u_ode, semi)
    # No pressure update needed with `PressureMirroring` and `PressureZeroing`.
    # Pressure update for `PressureBoundaries` is be done by the PPE solver in IISPH
    return boundary_model
end

@inline function interpolate_wall_velocity!(boundary_model, system, v, u, v_ode, u_ode,
                                            semi)
    return boundary_model
end

function interpolate_wall_velocity!(boundary_model::BoundaryModelDummyParticles{<:Union{AdamiPressureExtrapolation,
                                                                                        BernoulliPressureExtrapolation,
                                                                                        SummationDensity,
                                                                                        ContinuityDensity,
                                                                                        PressureMirroring,
                                                                                        PressureZeroing,
                                                                                        PressureBoundaries}},
                                    system, v, u, v_ode, u_ode, semi)
    (; cache, viscosity) = boundary_model

    # Without a viscosity model, the wall velocity is not used.
    isnothing(viscosity) && return boundary_model

    # Explicit fluids interpolate this velocity together with the extrapolated pressure.
    # IISPH needs it before prediction, when the pressure cannot yet be extrapolated.
    if boundary_model.density_calculator isa Union{AdamiPressureExtrapolation,
             BernoulliPressureExtrapolation} &&
       !any(neighbor -> neighbor isa ImplicitIncompressibleSPHSystem, semi.systems)
        return boundary_model
    end

    # For the no-slip condition, interpolate the fluid velocity like the pressure extrapolation
    # of `AdamiPressureExtrapolation`. Calculators that don't extrapolate the pressure only
    # interpolate the fluid velocity. With IISPH, the extrapolated pressure of
    # `AdamiPressureExtrapolation` and `BernoulliPressureExtrapolation` is overwritten
    # in `compute_pressure!`, since the pressure of the fluid is not available yet.
    # Set `volume` and `wall_velocity` to zero.
    reset_cache!(cache, viscosity)

    system_coords = current_coordinates(u, system)

    foreach_system(semi) do neighbor_system
        has_system_interaction(system, neighbor_system, semi) || return

        v_neighbor_system = wrap_v(v_ode, neighbor_system, semi)
        u_neighbor_system = wrap_u(u_ode, neighbor_system, semi)
        neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

        boundary_pressure_extrapolation!(Val(true), boundary_model, system,
                                         neighbor_system, system_coords, neighbor_coords,
                                         v, v_neighbor_system, semi)
    end

    @threaded semi for particle in eachparticle(system)
        # The volume stays zero for boundary particles without fluid neighbors,
        # whose wall velocity is not used.
        if cache.volume[particle] > eps()
            compute_wall_velocity!(viscosity, system, v, particle)
        end
    end

    return boundary_model
end

@inline function boundary_pressure_extrapolation!(parallel, boundary_model, system,
                                                  neighbor_system, system_coords,
                                                  neighbor_coords, v, v_neighbor_system,
                                                  semi; viscosity=boundary_model.viscosity)
    return boundary_model
end

# Fraction of the kernel support of a boundary particle that is covered by fluid particles.
# Note that this is not normalized to one for a fully submerged particle, since the fluid
# particles are at least one particle spacing away. With a smoothing length of 1.5 times the
# particle spacing, a particle in the first layer of a fully wetted flat wall yields about
# 0.25. The value approaches zero when only a thin film of fluid is left on the surface.
@propagate_inbounds function wetted_fraction(boundary_model, particle)
    (; cache, hydrodynamic_mass) = boundary_model

    # `cache.volume` is the sum of the kernel weights of all fluid neighbors, so multiplying
    # by the particle volume yields the (normalized) covered fraction of the support.
    return cache.volume[particle] * hydrodynamic_mass[particle] / cache.density[particle]
end

# Suppress attraction of fluid particles to barely wetted boundary particles.
@propagate_inbounds function neighbor_pressure(v_neighbor_system, neighbor_system,
                                               boundary_model::BoundaryModelDummyParticles{<:AdamiPressureExtrapolation},
                                               neighbor, p_a)
    (; anti_sticking_threshold) = boundary_model.density_calculator

    p_b = current_pressure(v_neighbor_system, neighbor_system, neighbor)

    # This is determined statically and has therefore no overhead when disabled.
    anti_sticking(boundary_model.density_calculator) || return p_b

    wetted = wetted_fraction(boundary_model, neighbor)
    wetted > 2 * anti_sticking_threshold && return p_b

    # The boundary particle is barely covered by fluid. The extrapolated boundary pressure
    # is meaningless here, but the fluid particles in the thin film usually have a strongly
    # negative pressure, which pulls them onto the boundary surface, where they stick.
    # Raise the boundary pressure to `-p_a` to cancel the attractive part of the
    # pressure force. To avoid a discontinuity in the force, this suppression is full below
    # `anti_sticking_threshold` and ramps linearly to zero at twice the threshold.
    # Note that this only ever removes attraction. Where the fluid pressure is positive,
    # `-p_a * ...` is negative and the `max` below returns the extrapolated pressure.
    return max(p_b, -p_a * min(2 - wetted / anti_sticking_threshold, 1))
end

@inline function boundary_pressure_extrapolation!(parallel::Val{true}, boundary_model,
                                                  system,
                                                  neighbor_system::Union{AbstractFluidSystem,
                                                                         OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                                                  system_coords, neighbor_coords, v,
                                                  v_neighbor_system, semi;
                                                  viscosity=boundary_model.viscosity)
    (; pressure, cache, density_calculator) = boundary_model

    @boundscheck checkbounds(pressure, eachparticle(system))

    # Loop over all pairs of particles and neighbors within the kernel cutoff
    foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords, semi;
                           points=eachparticle(system)) do particle, neighbor,
                                                           pos_diff, distance
        @inbounds boundary_pressure_inner!(boundary_model, density_calculator, system,
                                           neighbor_system, v, v_neighbor_system,
                                           particle, neighbor, pos_diff, distance,
                                           viscosity, cache, pressure)
    end
end

# Loop over fluid particles and then the neighboring boundary particles
# to extrapolate fluid pressure to the boundaries.
# Note that this needs to be serial, as we are writing into the same
# pressure entry from different loop iterations.
@inline function boundary_pressure_extrapolation!(parallel::Val{false}, boundary_model,
                                                  system,
                                                  neighbor_system::Union{AbstractFluidSystem,
                                                                         OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                                                  system_coords, neighbor_coords,
                                                  v, v_neighbor_system, semi;
                                                  viscosity=boundary_model.viscosity)
    (; pressure, cache, density_calculator) = boundary_model

    @boundscheck checkbounds(pressure, eachparticle(system))

    # This needs to be serial to avoid race conditions when writing into `system`
    foreach_point_neighbor(neighbor_system, system, neighbor_coords, system_coords, semi;
                           points=each_integrated_particle(neighbor_system),
                           parallelization_backend=SerialBackend()) do neighbor, particle,
                                                                       pos_diff, distance
        # Since neighbor and particle are switched
        pos_diff = -pos_diff
        @inbounds boundary_pressure_inner!(boundary_model, density_calculator, system,
                                           neighbor_system, v, v_neighbor_system,
                                           particle, neighbor, pos_diff, distance,
                                           viscosity, cache, pressure)
    end
end

@propagate_inbounds function boundary_pressure_inner!(boundary_model,
                                                      boundary_density_calculator, system,
                                                      neighbor_system::Union{AbstractFluidSystem,
                                                                             OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                                                      v, v_neighbor_system, particle,
                                                      neighbor, pos_diff, distance,
                                                      viscosity, cache, pressure)
    (; pressure_offset) = boundary_density_calculator

    density_neighbor = current_density(v_neighbor_system, neighbor_system, neighbor)

    # Fluid pressure term
    fluid_pressure = current_pressure(v_neighbor_system, neighbor_system, neighbor)

    # Hydrostatic pressure term from fluid and boundary acceleration
    # TODO: rename acceleration and add a function `system_external_acceleration`
    resulting_acceleration = acceleration_source(neighbor_system) -
                             current_acceleration(system, particle)
    hydrostatic_pressure = dot(resulting_acceleration, density_neighbor * pos_diff)
    centrifugal = centrifugal_pressure(system, neighbor_system, v_neighbor_system,
                                       particle, neighbor, pos_diff, density_neighbor)

    # Additional dynamic pressure term (only with `BernoulliPressureExtrapolation`)
    dynamic_pressure_ = dynamic_pressure(boundary_density_calculator,
                                         v, v_neighbor_system, system, neighbor_system,
                                         particle, neighbor, pos_diff, distance,
                                         density_neighbor)

    sum_pressures = pressure_offset + fluid_pressure + dynamic_pressure_ +
                    hydrostatic_pressure + centrifugal

    kernel_weight = smoothing_kernel(boundary_model, distance, particle)

    pressure[particle] += sum_pressures * kernel_weight
    cache.volume[particle] += kernel_weight

    if affine_pressure(boundary_density_calculator)
        offset = -pos_diff / smoothing_length(boundary_model, particle)
        for i in eachindex(offset)
            cache.pressure_mean_offset[i, particle] += kernel_weight * offset[i]
            cache.pressure_cross_moment[i,
                                        particle] += kernel_weight * sum_pressures *
                                                     offset[i]
            for j in eachindex(offset)
                cache.pressure_offset_moment[i, j,
                                             particle] += kernel_weight * offset[i] *
                                                          offset[j]
            end
        end
    end

    interpolate_fluid_velocity!(cache, viscosity, neighbor_system, v_neighbor_system,
                                kernel_weight, particle, neighbor)
end

# Only `AdamiPressureExtrapolation` and `BernoulliPressureExtrapolation` extrapolate the
# pressure. With `PressureMirroring`, the fluid pressure is used directly in the pair
# interaction. For all density calculators, the fluid velocity is interpolated to the
# boundary particles for the no-slip condition.
@propagate_inbounds function boundary_pressure_inner!(boundary_model,
                                                      ::Union{SummationDensity,
                                                              ContinuityDensity,
                                                              PressureMirroring,
                                                              PressureZeroing,
                                                              PressureBoundaries},
                                                      system,
                                                      neighbor_system::Union{AbstractFluidSystem,
                                                                             OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                                                      v, v_neighbor_system, particle,
                                                      neighbor, pos_diff, distance,
                                                      viscosity, cache, pressure)
    kernel_weight = smoothing_kernel(boundary_model, distance, particle)

    cache.volume[particle] += kernel_weight
    interpolate_fluid_velocity!(cache, viscosity, neighbor_system, v_neighbor_system,
                                kernel_weight, particle, neighbor)
end

@inline function dynamic_pressure(boundary_density_calculator, v,
                                  v_neighbor_system, system, neighbor_system, particle,
                                  neighbor, pos_diff, distance, density_neighbor)
    return zero(density_neighbor)
end

@propagate_inbounds function dynamic_pressure(boundary_density_calculator::BernoulliPressureExtrapolation,
                                              v, v_neighbor_system,
                                              system::AbstractBoundarySystem,
                                              neighbor_system, particle, neighbor,
                                              pos_diff, distance, density_neighbor)
    if system.ismoving[]
        relative_velocity = current_velocity(v, system, particle) .-
                            current_velocity(v_neighbor_system, neighbor_system, neighbor)
        normal_velocity = dot(relative_velocity, pos_diff) / distance

        return boundary_density_calculator.factor * density_neighbor *
               normal_velocity^2 / 2
    end
    return zero(density_neighbor)
end

@propagate_inbounds function dynamic_pressure(boundary_density_calculator::BernoulliPressureExtrapolation,
                                              v, v_neighbor_system,
                                              system::AbstractStructureSystem,
                                              neighbor_system, particle, neighbor,
                                              pos_diff, distance, density_neighbor)
    relative_velocity = current_velocity(v, system, particle) .-
                        current_velocity(v_neighbor_system, neighbor_system, neighbor)
    normal_velocity = dot(relative_velocity, pos_diff) / distance

    return boundary_density_calculator.factor * density_neighbor *
           dot(normal_velocity, normal_velocity) / 2
end

# No-op when no viscosity model is set
@inline function interpolate_fluid_velocity!(cache, viscosity::Nothing, neighbor_system,
                                             v_neighbor_system, kernel_weight,
                                             particle, neighbor)
    return cache
end

# For any viscosity model, interpolate the fluid velocity to the boundary particle location.
# This is used later in `compute_wall_velocity!` to impose a no-slip boundary condition
# by computing the wall velocity as v_w = 2 * v_boundary - ṽ_fluid, where ṽ_fluid is the
# kernel-weighted interpolation of the surrounding fluid velocities:
#   ṽ_fluid = (Σ_b v_b W_ab) / (Σ_b W_ab)
# The denominator Σ_b W_ab is stored as `volume` and accumulated in `compute_wall_velocity!`.
@propagate_inbounds function interpolate_fluid_velocity!(cache, viscosity,
                                                         neighbor_system, v_neighbor_system,
                                                         kernel_weight, particle, neighbor)
    v_b = current_velocity(v_neighbor_system, neighbor_system, neighbor)

    for dim in eachindex(v_b)
        cache.wall_velocity[dim, particle] += kernel_weight * v_b[dim]
    end

    return cache
end

@inline function compute_wall_velocity!(viscosity::Nothing, system, system_coords, particle)
    return viscosity
end

@inline function compute_wall_velocity!(viscosity, system, v, particle)
    (; boundary_model) = system
    (; cache) = boundary_model
    (; volume, wall_velocity) = cache

    # Prescribed velocity of the boundary particle.
    # This velocity is zero when not using moving boundaries or TLSPH.
    # If not using TLSPH with velocity averaging, this function simply
    # forwards to `current_velocity`.
    v_boundary = velocity_for_viscosity(v, system, particle)

    for dim in eachindex(v_boundary)
        # Compute the no-slip wall velocity using the formula v_w = 2 * v_a - ṽ_fluid,
        # where ṽ_fluid = wall_velocity / volume is the kernel-weighted fluid velocity
        # interpolated to the boundary particle location by `interpolate_fluid_velocity!`.
        new_velocity = @inbounds 2 * v_boundary[dim] -
                                 wall_velocity[dim, particle] / volume[particle]
        @inbounds wall_velocity[dim, particle] = new_velocity
    end
    return viscosity
end

@inline function inverse_state_equation!(density, state_equation, pressure, particle)
    @inbounds density[particle] = inverse_state_equation(state_equation, pressure[particle])
    return density
end

@inline function inverse_state_equation!(density, state_equation::Nothing, pressure,
                                         particle)
    # The density is constant when using EDAC
    return density
end

@inline function correction_matrix(system::AbstractBoundarySystem, particle)
    extract_smatrix(system.boundary_model.cache.correction_matrix, system, particle)
end
