@doc raw"""
    EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                smoothing_length, sound_speed,
                                pressure_acceleration=inter_particle_averaged_pressure,
                                density_calculator=SummationDensity(),
                                shifting_technique=nothing,
                                alpha=0.5, viscosity=nothing,
                                acceleration=ntuple(_ -> 0.0, NDIMS), surface_tension=nothing,
                                surface_normal_method=nothing, buffer_size=nothing,
                                particle_refinement=nothing,
                                reference_particle_spacing=0.0, color_value=1,
                                source_terms=nothing)

System for particles of a fluid.
As opposed to the [weakly compressible SPH scheme](@ref wcsph), which uses an equation of state,
this scheme uses a pressure evolution equation to calculate the pressure.
See [Entropically Damped Artificial Compressibility for SPH](@ref edac) for more details on the method.

# Arguments
- `initial_condition`:  Initial condition representing the system's particles.

# Keywords
- `sound_speed`:                Speed of sound.
- `smoothing_kernel`:           Smoothing kernel to be used for this system.
                                See [Smoothing Kernels](@ref smoothing_kernel).
- `smoothing_length`:           Smoothing length to be used for this system.
                                See [Smoothing Kernels](@ref smoothing_kernel).
- `viscosity`:                  Viscosity model for this system (default: no viscosity).
                                Recommended: [`ViscosityAdami`](@ref).
- `acceleration`:               Acceleration vector for the system. (default: zero vector)
- `pressure_acceleration`:      Pressure acceleration formulation (default: inter-particle averaged pressure,
                                or `pressure_acceleration_summation_density` with particle refinement).
                                When set to `nothing`, the pressure acceleration formulation for the
                                corresponding [density calculator](@ref density_calculator) is chosen
                                (with particle refinement always `pressure_acceleration_summation_density`).
                                With particle refinement, the formulation must provide a version with
                                the arguments `m_a, m_b, rho_a, rho_b, p_a, p_b, W_a, W_b`.
                                It also selects the pressure evolution equation in this case:
                                `inter_particle_averaged_pressure` uses `EDACEquation` of the code of
                                Haftu et al., all other formulations use Eq. 6 in Haftu et al.
- `density_calculator`:         [Density calculator](@ref density_calculator) (default: [`SummationDensity`](@ref))
- `shifting_technique`:         [Shifting technique](@ref shifting) or [transport velocity
                                formulation](@ref transport_velocity_formulation) to use
                                with this system. Default is no shifting.
- `average_pressure_reduction`: Whether to subtract the average pressure of neighboring particles
                                from the local pressure (default: `true` when using shifting, `false` otherwise).
- `buffer_size`:                Number of buffer particles.
                                This is needed when simulating with [`OpenBoundarySystem`](@ref)
                                or with particle refinement.
- `particle_refinement`:        [`ParticleRefinement`](@ref) for adaptive particle refinement
                                (default: no refinement). This requires a `buffer_size` and the
                                [`ParticleRefinementCallback`](@ref).
                                See [Particle Refinement](@ref particle_refinement).
- `correction`:                 Correction method used for this system. (default: no correction, see [Corrections](@ref corrections))
- `source_terms`:               Additional source terms for this system. Has to be either `nothing`
                                (by default), or a function of `(coords, velocity, density, pressure, t)`
                                (which are the quantities of a single particle), returning a `Tuple`
                                or `SVector` that is to be added to the acceleration of that particle.
                                See, for example, [`SourceTermDamping`](@ref).
                                Note that these source terms will not be used in the calculation of the
                                boundary pressure when using a boundary with
                                [`BoundaryModelDummyParticles`](@ref) and [`AdamiPressureExtrapolation`](@ref).
                                The keyword argument `acceleration` should be used instead for
                                gravity-like source terms.
- `surface_tension`:            Surface tension model used for this SPH system. (default: no surface tension)
- `surface_normal_method`:      The surface normal method to be used for this SPH system.
                                (default: no surface normal method or `ColorfieldSurfaceNormal()` if a surface_tension model is used)
- `reference_particle_spacing`: The reference particle spacing used for weighting values at the boundary,
                                which currently is only needed when using surface tension.
- `color_value`:                Integer label used for calculation of surface normals.
                                Currently this is only used together with [`BoundaryModelDummyParticles`](@ref) and
                                [`ColorfieldSurfaceNormal`](@ref): fluid-boundary normal evaluation
                                reads the resulting boundary colorfield to detect wall contact.

"""
struct EntropicallyDampedSPHSystem{NDIMS, ELTYPE <: Real, IC, M, DC, K, V, COR, PF, TV,
                                   AVGP, ST, SRFT, SRFN, B, PR,
                                   C, SL} <: AbstractFluidSystem{NDIMS}
    initial_condition                 :: IC
    mass                              :: M # Vector{ELTYPE}: [particle]
    density_calculator                :: DC
    smoothing_kernel                  :: K
    sound_speed                       :: ELTYPE
    viscosity                         :: V
    nu_edac                           :: ELTYPE
    acceleration                      :: SVector{NDIMS, ELTYPE}
    correction                        :: COR
    pressure_acceleration_formulation :: PF
    shifting_technique                :: TV
    average_pressure_reduction        :: AVGP
    source_terms                      :: ST
    surface_tension                   :: SRFT
    surface_normal_method             :: SRFN
    buffer                            :: B
    particle_refinement               :: PR
    cache                             :: C
    smoothing_length                  :: SL # Scalar or `Vector` with refinement
end

# The default constructor needs to be accessible for Adapt.jl to work with this struct.
# See the comments in general/gpu.jl for more details.
function EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel, smoothing_length,
                                     sound_speed, density_calculator=SummationDensity(),
                                     particle_refinement=nothing,
                                     pressure_acceleration=edac_default_pressure_acceleration(particle_refinement),
                                     shifting_technique=nothing,
                                     average_pressure_reduction=(!isnothing(shifting_technique)),
                                     alpha=0.5, viscosity=nothing,
                                     acceleration=ntuple(_ -> 0.0,
                                                         ndims(smoothing_kernel)),
                                     correction=nothing,
                                     source_terms=nothing, surface_tension=nothing,
                                     surface_normal_method=nothing, buffer_size=nothing,
                                     reference_particle_spacing=0.0, color_value=1)
    buffer = isnothing(buffer_size) ? nothing :
             SystemBuffer(nparticles(initial_condition), buffer_size)

    initial_condition = allocate_buffer(initial_condition, buffer)

    NDIMS = ndims(initial_condition)
    ELTYPE = eltype(initial_condition)

    mass = copy(initial_condition.mass)
    n_particles = length(initial_condition.mass)

    particle_refinement = convert_refinement_eltype(particle_refinement, ELTYPE)

    if ndims(smoothing_kernel) != NDIMS
        throw(ArgumentError("smoothing kernel dimensionality must be $NDIMS for a $(NDIMS)D problem"))
    end

    acceleration_ = SVector(acceleration...)
    if length(acceleration_) != NDIMS
        throw(ArgumentError("`acceleration` must be of length $NDIMS for a $(NDIMS)D problem"))
    end

    if surface_tension !== nothing && surface_normal_method === nothing
        surface_normal_method = ColorfieldSurfaceNormal()
    end

    if surface_normal_method !== nothing && reference_particle_spacing < eps()
        throw(ArgumentError("`reference_particle_spacing` must be set to a positive value when using `ColorfieldSurfaceNormal` or a surface tension model"))
    end

    if correction isa ShepardKernelCorrection &&
       density_calculator isa ContinuityDensity
        throw(ArgumentError("`ShepardKernelCorrection` cannot be used with `ContinuityDensity`"))
    end

    # EDAC never calls `compute_correction_values!` or `compute_gradient_correction_matrix!`,
    # so the caches of these corrections would stay uninitialized.
    if correction isa Union{KernelCorrection, GradientCorrection,
             BlendedGradientCorrection, MixedKernelGradientCorrection}
        throw(ArgumentError("`$(nameof(typeof(correction)))` is not supported by " *
                            "`EntropicallyDampedSPHSystem`"))
    end

    pressure_acceleration = choose_pressure_acceleration_formulation(edac_refinement_pressure_acceleration(pressure_acceleration,
                                                                                                           particle_refinement),
                                                                     density_calculator,
                                                                     NDIMS, ELTYPE,
                                                                     correction)

    check_pressure_acceleration_variable_h(pressure_acceleration, particle_refinement,
                                           NDIMS, ELTYPE)

    avg_pressure_reduction = Val(average_pressure_reduction)

    nu_edac = (alpha * smoothing_length * sound_speed) / 8

    cache = (; create_cache_density(initial_condition, density_calculator)...,
             create_cache_shifting(initial_condition, shifting_technique)...,
             create_cache_refinement(initial_condition, particle_refinement)...,
             create_cache_beta(initial_condition, particle_refinement)...,
             create_cache_avg_pressure_reduction(initial_condition,
                                                 avg_pressure_reduction)...,
             create_cache_surface_normal(surface_normal_method, ELTYPE, NDIMS,
                                         n_particles)...,
             create_cache_surface_tension(surface_tension, ELTYPE, NDIMS,
                                          n_particles)...,
             create_cache_correction(correction, initial_condition.density, NDIMS,
                                     n_particles)...,
             # Per-system color tag for colorfield surface-normal logic and VTK output.
             color=Int(color_value))

    # If the `reference_density_spacing` is set calculate the `ideal_neighbor_count`
    if reference_particle_spacing > 0
        # `reference_particle_spacing` has to be set for surface normals to be determined
        # Existing cache fields
        cache = (; cache..., reference_particle_spacing)
    end

    smoothing_length_ = create_smoothing_length(smoothing_length, particle_refinement,
                                                initial_condition, n_particles, ELTYPE)

    SystemType = EntropicallyDampedSPHSystem{NDIMS, ELTYPE, typeof(initial_condition),
                                             typeof(mass), typeof(density_calculator),
                                             typeof(smoothing_kernel), typeof(viscosity),
                                             typeof(correction),
                                             typeof(pressure_acceleration),
                                             typeof(shifting_technique),
                                             typeof(avg_pressure_reduction),
                                             typeof(source_terms), typeof(surface_tension),
                                             typeof(surface_normal_method), typeof(buffer),
                                             typeof(particle_refinement), typeof(cache),
                                             typeof(smoothing_length_)}

    return SystemType(initial_condition, mass, density_calculator, smoothing_kernel,
                      sound_speed, viscosity, nu_edac, acceleration_, correction,
                      pressure_acceleration, shifting_technique, avg_pressure_reduction,
                      source_terms, surface_tension, surface_normal_method, buffer,
                      particle_refinement, cache, smoothing_length_)
end

edac_default_pressure_acceleration(::Nothing) = inter_particle_averaged_pressure

# Eq. 8 in Haftu et al.
edac_default_pressure_acceleration(refinement) = pressure_acceleration_summation_density

# With particle refinement, the continuity equation of EDAC is the summation form
# `m_b v_ab ⋅ ∇W_a` (see `edac_continuity_equation`), which is paired with
# `pressure_acceleration_summation_density`, independent of the density calculator.
function edac_refinement_pressure_acceleration(pressure_acceleration, ::Nothing)
    pressure_acceleration
end

function edac_refinement_pressure_acceleration(pressure_acceleration, particle_refinement)
    return isnothing(pressure_acceleration) ? pressure_acceleration_summation_density :
           pressure_acceleration
end

create_cache_beta(initial_condition, ::Nothing) = (;)

function create_cache_beta(initial_condition, refinement)
    beta = ones(eltype(initial_condition), nparticles(initial_condition))

    return (; beta)
end

resize_cache_beta!(cache, ::Nothing, n) = cache

function resize_cache_beta!(cache, refinement, n)
    resize_and_fill!(cache.beta, n, one(eltype(cache.beta)))

    return cache
end

create_cache_avg_pressure_reduction(initial_condition, ::Val{false}) = (;)

function create_cache_avg_pressure_reduction(initial_condition, ::Val{true})
    pressure_average = copy(initial_condition.pressure)
    neighbor_counter = Vector{Int}(undef, nparticles(initial_condition))

    return (; pressure_average, neighbor_counter)
end

resize_cache_avg_pressure_reduction!(cache, ::Val{false}, n) = cache

function resize_cache_avg_pressure_reduction!(cache, ::Val{true}, n)
    resize_and_fill!(cache.pressure_average, n, zero(eltype(cache.pressure_average)))
    resize_and_fill!(cache.neighbor_counter, n, 0)

    return cache
end

# Resize the data that only EDAC stores per particle (see `resize_system!`)
function resize_scheme_data!(system::EntropicallyDampedSPHSystem, n)
    (; cache, particle_refinement, average_pressure_reduction) = system

    resize_cache_beta!(cache, particle_refinement, n)
    resize_cache_avg_pressure_reduction!(cache, average_pressure_reduction, n)

    return system
end

function Base.show(io::IO, system::EntropicallyDampedSPHSystem)
    @nospecialize system # reduce precompilation time

    print(io, "EntropicallyDampedSPHSystem{", ndims(system), "}(")
    print(io, system.density_calculator)
    print(io, ", ", system.correction)
    print(io, ", ", system.viscosity)
    print(io, ", ", system.smoothing_kernel)
    print(io, ", ", system.acceleration)
    print(io, ", ", system.surface_tension)
    print(io, ", ", system.surface_normal_method)
    print(io, ") with ", nparticles(system), " particles")
end

function Base.show(io::IO, ::MIME"text/plain", system::EntropicallyDampedSPHSystem)
    @nospecialize system # reduce precompilation time

    if get(io, :compact, false)
        show(io, system)
    else
        summary_header(io, "EntropicallyDampedSPHSystem{$(ndims(system))}")
        if system.buffer isa SystemBuffer
            summary_line(io, "#particles", nparticles(system))
            # `initial_condition` includes the initial buffer particles
            n_added = nparticles(system) - nparticles(system.initial_condition)
            summary_line(io, "#buffer_particles", system.buffer.buffer_size + n_added)
        else
            summary_line(io, "#particles", nparticles(system))
        end
        summary_line(io, "density calculator",
                     system.density_calculator |> typeof |> nameof)
        summary_line(io, "correction method",
                     system.correction |> typeof |> nameof)
        summary_line(io, "viscosity", system.viscosity |> typeof |> nameof)
        summary_line(io, "ν₍EDAC₎", "≈ $(round(system.nu_edac; digits=3))")
        summary_line(io, "smoothing kernel", system.smoothing_kernel |> typeof |> nameof)
        summary_line(io, "shifting technique", system.shifting_technique)
        summary_line(io, "average pressure reduction",
                     typeof(system.average_pressure_reduction).parameters[1] ? "yes" : "no")
        summary_line(io, "acceleration", system.acceleration)
        summary_line(io, "surface tension", system.surface_tension)
        summary_line(io, "surface normal method", system.surface_normal_method)
        if !isnothing(system.particle_refinement)
            (; min_spacing, max_spacing) = system.particle_refinement
            summary_line(io, "particle refinement",
                         "spacing $min_spacing to $max_spacing")
        end
        summary_footer(io)
    end
end

@inline function Base.eltype(::EntropicallyDampedSPHSystem{<:Any, ELTYPE}) where {ELTYPE}
    return ELTYPE
end

@inline function v_nvariables(system::EntropicallyDampedSPHSystem)
    return v_nvariables(system, system.density_calculator)
end

@inline function v_nvariables(system::EntropicallyDampedSPHSystem, ::SummationDensity)
    return ndims(system) + 1
end

@inline function v_nvariables(system::EntropicallyDampedSPHSystem, ::ContinuityDensity)
    return ndims(system) + 2
end

@inline buffer(system::EntropicallyDampedSPHSystem) = system.buffer

system_correction(system::EntropicallyDampedSPHSystem) = system.correction

@inline function current_velocity(v, system::EntropicallyDampedSPHSystem)
    return view(v, 1:ndims(system), :)
end

@inline system_state_equation(system::EntropicallyDampedSPHSystem) = nothing

@inline system_sound_speed(system::EntropicallyDampedSPHSystem) = system.sound_speed

@inline shifting_technique(system::EntropicallyDampedSPHSystem) = system.shifting_technique

@propagate_inbounds function average_pressure(system::EntropicallyDampedSPHSystem, particle)
    average_pressure(system, system.average_pressure_reduction, particle)
end

@propagate_inbounds function average_pressure(system, ::Val{true}, particle)
    return system.cache.pressure_average[particle]
end

@inline average_pressure(system, ::Val{false}, particle) = zero(eltype(system))

@inline function current_density(v, system::EntropicallyDampedSPHSystem)
    return current_density(v, system.density_calculator, system)
end

@inline function current_density(v, ::SummationDensity,
                                 system::EntropicallyDampedSPHSystem)
    # When using `SummationDensity`, the density is stored in the cache
    return system.cache.density
end

@inline function current_density(v, ::ContinuityDensity,
                                 system::EntropicallyDampedSPHSystem)
    # When using `ContinuityDensity`, the density is stored in the last row of `v`
    return view(v, size(v, 1), :)
end

@inline function current_pressure(v, system::EntropicallyDampedSPHSystem)
    return view(v, ndims(system) + 1, :)
end

function update_quantities!(system::EntropicallyDampedSPHSystem, v, u,
                            v_ode, u_ode, semi, t)
    compute_density!(system, u, u_ode, semi, system.density_calculator)
end

function update_pressure!(system::EntropicallyDampedSPHSystem, v, u, v_ode, u_ode, semi, t)
    compute_surface_normal!(system, system.surface_normal_method, v, u, v_ode, u_ode, semi,
                            t)
    compute_surface_delta_function!(system, system.surface_tension, semi)
end

function update_final!(system::EntropicallyDampedSPHSystem, v, u, v_ode, u_ode, semi, t;
                       kwargs...)
    (; surface_tension) = system

    # Surface normal of neighbor and boundary needs to have been calculated already
    compute_curvature!(system, surface_tension, v, u, v_ode, u_ode, semi, t)
    compute_stress_tensors!(system, surface_tension, v, u, v_ode, u_ode, semi, t)
    update_average_pressure!(system, system.average_pressure_reduction, v_ode, u_ode, semi)
    update_beta!(system, get_refinement(system), v, u, v_ode, u_ode, semi)
    update_shifting!(system, shifting_technique(system), v, u, v_ode, u_ode, semi)
end

update_beta!(system, ::Nothing, v, u, v_ode, u_ode, semi) = system

# Correction term of the variable smoothing length formulation (Eq. 7 in Haftu et al.)
function update_beta!(system, refinement, v, u, v_ode, u_ode, semi)
    (; smoothing_kernel, cache) = system
    (; beta) = cache

    set_zero!(beta)

    @trixi_timeit timer() "compute beta" begin
        foreach_system_wrapped(semi, v_ode,
                               u_ode) do neighbor_system, v_neighbor_system,
                                         u_neighbor_system
            if !has_system_interaction(system, neighbor_system, semi)
                # No interaction between these systems.
                return
            end

            system_coords = current_coordinates(u, system)
            neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

            # Loop over all pairs of particles and neighbors within the kernel cutoff.
            # The neighborhood search can return neighbors outside of the compact support
            # of `particle`, but the safe kernel derivative is zero for these neighbors.
            foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords,
                                   semi;
                                   points=each_integrated_particle(system)) do particle,
                                                                               neighbor,
                                                                               pos_diff,
                                                                               distance
                # `foreach_point_neighbor` makes sure that `particle` and `neighbor` are
                # in bounds of the respective system
                m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
                h_a = @inbounds smoothing_length(system, particle)

                @inbounds beta[particle] += m_b * distance *
                                            kernel_deriv(smoothing_kernel, distance, h_a)
            end
        end

        @threaded semi for particle in each_integrated_particle(system)
            rho_a = @inbounds current_density(v, system, particle)
            beta_particle = -(@inbounds beta[particle]) / (rho_a * ndims(system))

            # `beta` is dimensionless and about one with full kernel support. It is close
            # to zero only when all neighbors are near the edge of the support.
            # As in the code of Haftu et al. (`ComputeBeta.post_loop`), only a value that
            # is numerically zero (no neighbors) is replaced, and `beta` has no lower bound.
            #
            # A small `beta` does not make the momentum and EOS terms blow up:
            # `1 / beta_a` multiplies `∇W(h_a)` of the same neighbors whose `r ∂W/∂r`
            # make up `beta_a`, so these terms stay bounded (per unit pressure at most
            # `d ρ_a / r_min`) and go to zero with `∇W(h_a)` when the last neighbor leaves.
            # The exception is the damping term with a coarser fluid neighbor:
            # it divides the averaged gradient by `beta_a`, so the `∇W(h_b)` half
            # can grow (as in `EDACEquation2`).
            @inbounds beta[particle] = ifelse(beta_particle > eps(beta_particle),
                                              beta_particle, one(beta_particle))
        end
    end

    return system
end

@inline get_beta(system, particle) = one(eltype(system))

@propagate_inbounds function get_beta(system::EntropicallyDampedSPHSystem, particle)
    return get_beta(system, get_refinement(system), particle)
end

@inline get_beta(system, ::Nothing, particle) = one(eltype(system))
@propagate_inbounds get_beta(system, refinement, particle) = system.cache.beta[particle]

# No average pressure reduction is used
function update_average_pressure!(system, ::Val{false}, v_ode, u_ode, semi)
    return system
end

# This technique by Basa et al. 2017 (10.1002/fld.1927) aims to reduce numerical errors
# due to large pressures by subtracting the average pressure of neighboring particles.
# It results in significant improvement for EDAC, especially with TVF,
# but not for WCSPH, according to Ramachandran & Puri (2019), Section 3.2.
# See eq. 16 and 17 in Ramachandran & Puri (2019) for an explanation of the technique.
function update_average_pressure!(system, ::Val{true}, v_ode, u_ode, semi)
    (; cache) = system
    (; pressure_average, neighbor_counter) = cache

    set_zero!(pressure_average)
    set_zero!(neighbor_counter)

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    # Use enabled neighbor systems for the average pressure.
    @trixi_timeit timer() "compute average pressure" begin
        foreach_system_wrapped(semi, v_ode,
                               u_ode) do neighbor_system, v_neighbor_system,
                                         u_neighbor_system
            if !has_system_interaction(system, neighbor_system, semi)
                # No interaction between these systems.
                return
            end

            system_coords = current_coordinates(u, system)
            neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

            # Loop over all pairs of particles and neighbors within the kernel cutoff.
            # With variable smoothing lengths, `foreach_point_neighbor` restricts pairs
            # to the larger of both compact supports, rather than all pairs within the
            # search radius (which is the compact support of the largest smoothing length).
            foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords,
                                   semi;
                                   points=each_integrated_particle(system)) do particle,
                                                                               neighbor,
                                                                               pos_diff,
                                                                               distance
                p_a = current_pressure(v, system, particle)
                pressure_average[particle] += neighbor_pressure(v_neighbor_system,
                                                                neighbor_system, neighbor,
                                                                p_a)
                neighbor_counter[particle] += 1
            end
        end
    end

    # We do not need to check for zero division here, as `neighbor_counter = 1`
    # for zero neighbors. That is, the `particle` itself is also taken into account.
    pressure_average ./= neighbor_counter

    return system
end

function write_v0!(v0, system::EntropicallyDampedSPHSystem, ::SummationDensity)
    # Note that `.=` is very slightly faster, but not GPU-compatible
    v0[ndims(system) + 1, :] = system.initial_condition.pressure

    return v0
end

function write_v0!(v0, system::EntropicallyDampedSPHSystem, ::ContinuityDensity)
    # Note that `.=` is very slightly faster, but not GPU-compatible
    v0[end, :] = system.initial_condition.density
    v0[ndims(system) + 1, :] = system.initial_condition.pressure

    return v0
end

function restart_with!(system::EntropicallyDampedSPHSystem, v, u)
    for particle in each_integrated_particle(system)
        system.initial_condition.coordinates[:, particle] .= u[:, particle]
        system.initial_condition.velocity[:, particle] .= v[1:ndims(system), particle]
        system.initial_condition.pressure[particle] = v[ndims(system) + 1, particle]
    end
end
