# WARNING!
# These functions are intended to be used internally to set the density
# of newly activated particles in a callback.
# DO NOT use outside a callback. OrdinaryDiffEq does not allow changing `v` and `u`
# outside of callbacks.
@inline function set_particle_density!(v, system::AbstractFluidSystem, particle, density)
    current_density(v, system)[particle] = density

    return v
end

# WARNING!
# These functions are intended to be used internally to set the pressure
# of newly activated particles in a callback.
# DO NOT use outside a callback. OrdinaryDiffEq does not allow changing `v` and `u`
# outside of callbacks.
@inline function set_particle_pressure!(v, system::AbstractFluidSystem, particle, pressure)
    current_pressure(v, system)[particle] = pressure

    return v
end

# Setters for particles that a callback activates or creates (e.g. particle refinement).
# They are only defined for fluid systems and have no general fallback for other systems
# (calling them with another system type throws a `MethodError`).
# The only exception is `set_particle_mass!`, which is also defined for `OpenBoundarySystem`.
# WARNING!
# Only use them inside a callback. OrdinaryDiffEq does not allow changing `v` and `u`
# outside of callbacks.
@propagate_inbounds function set_particle_velocity!(v, system::AbstractFluidSystem,
                                                    particle, particle_velocity)
    # Use `current_velocity` instead of indexing `v` directly, since `v` can contain
    # additional rows (e.g., the density with `ContinuityDensity`).
    velocity = current_velocity(v, system)

    for dim in 1:ndims(system)
        velocity[dim, particle] = particle_velocity[dim]
    end

    return v
end

@propagate_inbounds function set_particle_position!(u, system::AbstractFluidSystem,
                                                    particle, position)
    coordinates = current_coordinates(u, system)

    for dim in 1:ndims(system)
        coordinates[dim, particle] = position[dim]
    end

    return u
end

# Unlike the setters above, this changes the system and not `v` or `u`.
# Like them, it should only be used inside a callback and is defined for fluid systems only.
@propagate_inbounds function set_particle_mass!(system::AbstractFluidSystem, particle, mass)
    system.mass[particle] = mass

    return system
end

function create_cache_density(initial_condition, ::SummationDensity)
    density = similar(initial_condition.density)

    return (; density)
end

function create_cache_density(ic, ::ContinuityDensity)
    # Density in this case is added to the end of `v` and allocated by modifying `v_nvariables`.
    return (;)
end

function resize_cache_density!(cache, ::SummationDensity, n, density)
    resize_and_fill!(cache.density, n, density)

    return cache
end

# The density is stored in `v` and resized together with `v`
resize_cache_density!(cache, ::ContinuityDensity, n, density) = cache

@propagate_inbounds function hydrodynamic_mass(system::AbstractFluidSystem, particle)
    return system.mass[particle]
end

@inline get_refinement(system::AbstractFluidSystem) = system.particle_refinement

@inline function has_variable_smoothing_length(system::AbstractFluidSystem)
    return !isnothing(get_refinement(system))
end

@inline function spacing_to_smoothing_length(system::AbstractFluidSystem, particle_spacing)
    return spacing_to_smoothing_length(get_refinement(system), particle_spacing)
end

# Kernel gradient shared by both particles of a pair.
# Callers must skip pairs with (almost) zero distance (see `skip_zero_distance`).
@propagate_inbounds function symmetric_kernel_grad(particle_system, neighbor_system,
                                                   pos_diff, distance, particle, neighbor)
    return symmetric_kernel_grad(Val(has_variable_smoothing_length(particle_system,
                                                                   neighbor_system)),
                                 particle_system, neighbor_system,
                                 pos_diff, distance, particle, neighbor)
end

@propagate_inbounds function symmetric_kernel_grad(::Val{false}, particle_system,
                                                   neighbor_system, pos_diff, distance,
                                                   particle, neighbor)
    # Callers skip zero distances, so we can use the unsafe version of the kernel gradient
    # to avoid redundant zero checks.
    return smoothing_kernel_grad_unsafe(particle_system, pos_diff, distance, particle)
end

# With variable smoothing lengths, the average of the gradients of both particles keeps
# the pair interaction antisymmetric.
@propagate_inbounds function symmetric_kernel_grad(::Val{true}, particle_system,
                                                   neighbor_system, pos_diff, distance,
                                                   particle, neighbor)
    grad_kernel_a,
    grad_kernel_b = pair_kernel_grads(particle_system, neighbor_system,
                                      pos_diff, distance, particle, neighbor)

    return (grad_kernel_a + grad_kernel_b) / 2
end

# `symmetric_kernel_grad`, but also returns the kernel gradients of both particles if they
# are computed anyway (`nothing` without variable smoothing lengths). Callers pass them on
# (see `kernel_grads_of_pair`), so that each kernel gradient is only computed once per pair.
@propagate_inbounds function symmetric_kernel_grad_and_pair_grads(particle_system,
                                                                  neighbor_system,
                                                                  pos_diff, distance,
                                                                  particle,
                                                                  neighbor)
    return symmetric_kernel_grad_and_pair_grads(Val(has_variable_smoothing_length(particle_system,
                                                                                  neighbor_system)),
                                                particle_system, neighbor_system,
                                                pos_diff, distance, particle, neighbor)
end

@propagate_inbounds function symmetric_kernel_grad_and_pair_grads(::Val{false},
                                                                  particle_system,
                                                                  neighbor_system, pos_diff,
                                                                  distance,
                                                                  particle, neighbor)
    return symmetric_kernel_grad(Val(false), particle_system, neighbor_system,
                                 pos_diff, distance, particle, neighbor), nothing
end

@propagate_inbounds function symmetric_kernel_grad_and_pair_grads(::Val{true},
                                                                  particle_system,
                                                                  neighbor_system, pos_diff,
                                                                  distance,
                                                                  particle, neighbor)
    kernel_grads = pair_kernel_grads(particle_system, neighbor_system,
                                     pos_diff, distance, particle, neighbor)

    return (kernel_grads[1] + kernel_grads[2]) / 2, kernel_grads
end

# Use the kernel gradients of the pair if the caller has computed them already (a tuple
# passed as `grad_kernel_neighbor`), and compute them otherwise.
@propagate_inbounds kernel_grads_of_pair(kernel_grads::Tuple, particle_system,
                                         neighbor_system,
                                         pos_diff, distance, particle,
                                         neighbor) = kernel_grads

@propagate_inbounds function kernel_grads_of_pair(grad_kernel_neighbor, particle_system,
                                                  neighbor_system, pos_diff, distance,
                                                  particle,
                                                  neighbor)
    return pair_kernel_grads(particle_system, neighbor_system,
                             pos_diff, distance, particle, neighbor)
end

# The kernel gradients with the smoothing lengths of both particles of a pair.
# The neighborhood search can return pairs outside of the compact support of either
# particle, so we need the safe version, which is zero there.
@propagate_inbounds function pair_kernel_grads(particle_system, neighbor_system,
                                               pos_diff, distance, particle, neighbor)
    kernel = system_smoothing_kernel(particle_system)
    h_a, h_b = pair_smoothing_lengths(particle_system, neighbor_system, particle, neighbor)

    return kernel_grad(kernel, pos_diff, distance, h_a),
           kernel_grad(kernel, pos_diff, distance, h_b)
end

# Pressure acceleration of `particle` due to `neighbor`. With variable smoothing lengths,
# each pressure is divided by the `beta` of its own particle and multiplied by the kernel
# gradient of its own particle, `p_a / β_a ∇W(h_a) + p_b / β_b ∇W(h_b)` (Eq. 8 in Haftu et
# al.), instead of using `grad_kernel`. `β` is one for systems without `beta`
# (see `get_beta`), so this also holds for a WCSPH particle next to a refined EDAC
# neighbor, which keeps the pair force opposite.
@propagate_inbounds function pressure_acceleration_variable_h(particle_system,
                                                              neighbor_system,
                                                              particle, neighbor,
                                                              m_a, m_b, p_a, p_b,
                                                              rho_a, rho_b, pos_diff,
                                                              distance, grad_kernel,
                                                              correction,
                                                              grad_kernel_neighbor=nothing)
    return pressure_acceleration_variable_h(Val(has_variable_smoothing_length(particle_system,
                                                                              neighbor_system)),
                                            particle_system, neighbor_system,
                                            particle, neighbor, m_a, m_b, p_a, p_b,
                                            rho_a, rho_b, pos_diff, distance,
                                            grad_kernel, correction, grad_kernel_neighbor)
end

@propagate_inbounds function pressure_acceleration_variable_h(::Val{false},
                                                              particle_system,
                                                              neighbor_system,
                                                              particle, neighbor,
                                                              m_a, m_b, p_a, p_b,
                                                              rho_a, rho_b, pos_diff,
                                                              distance, grad_kernel,
                                                              correction,
                                                              grad_kernel_neighbor)
    return pressure_acceleration(particle_system, neighbor_system, particle, neighbor,
                                 m_a, m_b, p_a, p_b, rho_a, rho_b, pos_diff, distance,
                                 grad_kernel, correction, grad_kernel_neighbor)
end

# Corrections are rejected with variable smoothing lengths (see `check_configuration`),
# so `correction` is not needed here, and `grad_kernel_neighbor` is only used to pass on the
# kernel gradients of both particles (see `kernel_grads_of_pair`). The asymmetric version
# of the formulation expects `W_b` to be evaluated at `-pos_diff`.
@propagate_inbounds function pressure_acceleration_variable_h(::Val{true},
                                                              particle_system,
                                                              neighbor_system,
                                                              particle, neighbor,
                                                              m_a, m_b, p_a, p_b,
                                                              rho_a, rho_b, pos_diff,
                                                              distance, grad_kernel,
                                                              correction,
                                                              grad_kernel_neighbor)
    grad_kernel_a,
    grad_kernel_b = kernel_grads_of_pair(grad_kernel_neighbor, particle_system,
                                         neighbor_system, pos_diff, distance,
                                         particle, neighbor)

    beta_a = get_beta(particle_system, particle)
    beta_b = get_beta(neighbor_system, neighbor)

    return pressure_acceleration_formulation(particle_system)(m_a, m_b, rho_a, rho_b,
                                                              p_a / beta_a, p_b / beta_b,
                                                              grad_kernel_a,
                                                              -grad_kernel_b)
end

function write_u0!(u0, system::AbstractFluidSystem)
    (; initial_condition) = system

    # This is as fast as a loop with `@inbounds`, but it's GPU-compatible
    indices = CartesianIndices(initial_condition.coordinates)
    copyto!(u0, indices, initial_condition.coordinates, indices)

    return u0
end

function write_v0!(v0, system::AbstractFluidSystem)
    # This is as fast as a loop with `@inbounds`, but it's GPU-compatible
    indices = CartesianIndices(system.initial_condition.velocity)
    copyto!(v0, indices, system.initial_condition.velocity, indices)

    write_v0!(v0, system, system.density_calculator)

    return v0
end

write_v0!(v0, system::AbstractFluidSystem, _) = v0

# To account for boundary effects in the viscosity term of the RHS, use the viscosity model
# of the neighboring particle systems.

@inline function viscosity_model(system::AbstractFluidSystem,
                                 neighbor_system::AbstractFluidSystem)
    return neighbor_system.viscosity
end

@inline function viscosity_model(system::AbstractFluidSystem,
                                 neighbor_system::AbstractBoundarySystem)
    return neighbor_system.boundary_model.viscosity
end

@inline system_state_equation(system::AbstractFluidSystem) = system.state_equation

@inline acceleration_source(system::AbstractFluidSystem) = system.acceleration

function update_positions!(system::AbstractFluidSystem, v, u, v_ode, u_ode, semi, t)
    nhs = get_neighborhood_search(system, semi)

    # `GridNeighborhoodSearch` with a `FullGridCellList` requires a bounding box.
    # This function deactivates particles that move outside the bounding box to prevent
    # simulation crashes.
    # Note that deactivating particles is only possible in combination with a 'SystemBuffer'.
    deactivate_out_of_bounds_particles!(system, buffer(system), nhs, v_ode, u_ode, semi)
end

function compute_density!(system, u, u_ode, semi, ::ContinuityDensity)
    # No density update with `ContinuityDensity`
    return system
end

function compute_density!(system, u, u_ode, semi, ::SummationDensity)
    (; cache) = system
    (; density) = cache # Density is in the cache for SummationDensity

    summation_density!(system, semi, u, u_ode, density)
end

# With 'SummationDensity', density is calculated in wcsph/system.jl:compute_density!
@inline function add_continuity_equation(drho_particle, ::SummationDensity,
                                         particle_system, neighbor_system,
                                         particle, neighbor, pos_diff, distance,
                                         m_b, rho_a, rho_b, v_a, v_b, grad_kernel)
    return drho_particle
end

# This formulation was chosen to be consistent with the used pressure_acceleration formulations
@propagate_inbounds function add_continuity_equation(drho_particle,
                                                     ::ContinuityDensity,
                                                     particle_system::AbstractFluidSystem,
                                                     neighbor_system,
                                                     particle, neighbor, pos_diff,
                                                     distance, m_b, rho_a, rho_b, v_a, v_b,
                                                     grad_kernel)
    add_continuity_equation(drho_particle, particle_system, neighbor_system,
                            particle, neighbor, pos_diff, distance,
                            m_b, rho_a, rho_b, v_a, v_b, grad_kernel)
end

@propagate_inbounds function add_continuity_equation(drho_particle,
                                                     particle_system, neighbor_system,
                                                     particle, neighbor, pos_diff,
                                                     distance, m_b, rho_a, rho_b, v_a, v_b,
                                                     grad_kernel)
    v_diff = v_a - v_b

    v_diff = continuity_equation_shifting_term(v_diff,
                                               shifting_technique(particle_system),
                                               particle_system, neighbor_system,
                                               particle, neighbor, rho_a, rho_b)

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    drho_particle += div_fast(rho_a, rho_b) * m_b * dot(v_diff, grad_kernel)

    # Artificial density diffusion should only be applied to systems representing a fluid
    # with the same physical properties i.e. density and viscosity.
    # TODO: shouldn't be applied to particles on the interface (depends on PR #539)
    if particle_system === neighbor_system
        drho_particle = add_density_diffusion(drho_particle,
                                              density_diffusion(particle_system),
                                              particle_system, particle, neighbor,
                                              pos_diff, distance, m_b, rho_a, rho_b,
                                              grad_kernel)
    end

    return drho_particle
end

@inline function write_drho_particle!(dv, density_calculator, drho_particle, particle)
    return dv
end

@propagate_inbounds function write_drho_particle!(dv, ::ContinuityDensity,
                                                  drho_particle, particle)
    dv[end, particle] += drho_particle

    return dv
end

function calculate_dt(v_ode, u_ode, cfl_number, system::AbstractFluidSystem, semi)
    (; viscosity, acceleration, surface_tension) = system

    # TODO variable smoothing length
    smoothing_length_ = initial_smoothing_length(system)

    dt_viscosity = Inf
    if !isnothing(system.viscosity)
        dt_viscosity = 0.125 * smoothing_length_^2 /
                       kinematic_viscosity(system, viscosity, smoothing_length_,
                                           system_sound_speed(system))
    end

    # TODO Adami et al. (2012) just use the gravity here, but Antuono et al. (2012)
    # are using a per-particle acceleration. Is that supposed to be the previous RHS?
    # Morris (2000) also uses the acceleration and cites Monaghan (1992)
    dt_acceleration = 0.25 * sqrt(smoothing_length_ / norm(acceleration))

    # TODO Everyone seems to be doing this differently.
    # Morris (2000) uses the additional condition CFL < 0.25.
    # Sun et al. (2017) only use h / c (because c depends on v_max as c >= 10 v_max).
    # Adami et al. (2012) use h / (c + v_max) with a fixed CFL of 0.25.
    # Antuono et al. (2012) use h / (c + v_max + h * pi_max), where pi is the viscosity coefficient.
    # Antuono et al. (2015) use h / (c + h * pi_max).
    #
    # See docstring of the callback for the references.
    dt_sound_speed = cfl_number * smoothing_length_ / system_sound_speed(system)

    # Eq. 28 in Morris (2000)
    dt = min(dt_viscosity, dt_acceleration, dt_sound_speed)

    if surface_tension isa SurfaceTensionMorris ||
       surface_tension isa SurfaceTensionMomentumMorris
        v = wrap_v(v_ode, system, semi)
        dt_surface_tension = sqrt(current_density(v, system, 1) * smoothing_length_^3 /
                                  (2 * pi * surface_tension.surface_tension_coefficient))
        dt = min(dt, dt_surface_tension)
    end

    return dt
end

@inline function calculate_interface_dt(v_ode, u_ode, cfl_number,
                                        system::AbstractFluidSystem,
                                        neighbor_system::AbstractFluidSystem,
                                        semi)
    return calculate_interface_dt(v_ode, u_ode, cfl_number, system, neighbor_system, semi,
                                  surface_tension_model(system),
                                  surface_tension_model(neighbor_system))
end

@inline function calculate_interface_dt(v_ode, u_ode, cfl_number, system, neighbor_system,
                                        semi, surface_tension, neighbor_surface_tension)
    return Inf
end

@inline function surface_tension_model(system::AbstractFluidSystem)
    return system.surface_tension
end

@inline function surface_tension_model(system)
    return nothing
end

@inline function surface_normal_method(system::AbstractFluidSystem)
    return system.surface_normal_method
end

@inline function surface_normal_method(system)
    return nothing
end

function restart_u(system::AbstractFluidSystem, data)
    inactive_coords = convert(coordinates_eltype(system), 1e16)
    coords_total = fill(inactive_coords, u_nvariables(system),
                        n_integrated_particles(system))

    coords_active = data.coordinates

    for particle in axes(coords_active, 2)
        for dim in 1:ndims(system)
            coords_total[dim, particle] = coords_active[dim, particle]
        end
    end

    buf = buffer(system)
    if !isnothing(buf)
        buf.active_particle .= false
        buf.active_particle[1:size(coords_active, 2)] .= true
        update_system_buffer!(buf)
    end

    return coords_total
end

function restart_v(system::AbstractFluidSystem, data)
    velocity_total = zeros(eltype(system), v_nvariables(system),
                           n_integrated_particles(system))
    velocity_active = zeros(eltype(system), v_nvariables(system), size(data.velocity, 2))

    velocity_active[1:ndims(system), :] = data.velocity

    write_density_and_pressure!(velocity_active, system, density_calculator(system),
                                data.pressure, data.density)

    for particle in axes(velocity_active, 2)
        for i in axes(velocity_active, 1)
            velocity_total[i, particle] = velocity_active[i, particle]
        end
    end

    return velocity_total
end

function check_configuration(fluid_system::AbstractFluidSystem, systems, nhs)
    if !isnothing(get_refinement(fluid_system))
        foreach_system(systems) do system
            if !isnothing(system_correction(system))
                throw(ArgumentError("corrections are not supported with particle " *
                                    "refinement, but the system " *
                                    "`$(nameof(typeof(system)))` uses " *
                                    "`$(nameof(typeof(system_correction(system))))`"))
            end
        end

        # The transport velocity formulation has no variable smoothing length formulation
        foreach_system(systems) do system
            if shifting_technique(system) isa TransportVelocityAdami
                throw(ArgumentError("`TransportVelocityAdami` is not supported with " *
                                    "particle refinement, but the system " *
                                    "`$(nameof(typeof(system)))` uses it. " *
                                    "Use `ParticleShiftingTechnique` or " *
                                    "`ConsistentShiftingSun2019` instead."))
            end
        end

        check_boundary_spacing(systems)
        check_spatial_boundary_spacing(get_refinement(fluid_system), systems)
        check_splitting_pattern(fluid_system, get_refinement(fluid_system))
        check_refinement_shifting(fluid_system, get_refinement(fluid_system))
        check_refinement_criteria(fluid_system, get_refinement(fluid_system))
    end

    if !(fluid_system isa ParticlePackingSystem) && !isnothing(fluid_system.surface_tension)
        foreach_system(systems) do neighbor
            if neighbor isa AbstractFluidSystem &&
               isnothing(fluid_system.surface_tension) &&
               isnothing(fluid_system.surface_normal_method)
                throw(ArgumentError("either none or all fluid systems in a simulation need " *
                                    "to use a surface tension model or a surface normal method."))
            end
        end
    end
end

function system_data(system::AbstractFluidSystem, dv_ode, du_ode, v_ode, u_ode, semi)
    (; mass) = system

    dv = wrap_v(dv_ode, system, semi)
    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    coordinates = current_coordinates(u, system)
    velocity = current_velocity(v, system)
    acceleration = current_velocity(dv, system)
    density = current_density(v, system)
    pressure = current_pressure(v, system)

    return (; coordinates, velocity, mass, density, pressure, acceleration)
end

function available_data(::AbstractFluidSystem)
    return (:coordinates, :velocity, :mass, :density, :pressure, :acceleration)
end

include("pressure_acceleration.jl")
include("viscosity.jl")
include("shifting_techniques.jl")
include("surface_tension.jl")
include("surface_normal_sph.jl")
include("weakly_compressible_sph/weakly_compressible_sph.jl")
include("entropically_damped_sph/entropically_damped_sph.jl")
