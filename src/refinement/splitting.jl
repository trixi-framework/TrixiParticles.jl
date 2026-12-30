# Split all particles of fluid systems with particle refinement whose mass is larger than
# `max_mass_factor` times the mass that corresponds to their target spacing
# (Alg. 2 in Haftu et al. [Haftu2022](@cite)). The new particles are activated in free slots
# of the `SystemBuffer`, which is resized when it is almost full.
# Note that this can change the length of `v_ode` and `u_ode` (see `resize_systems!`).
function split_particles!(semi, v_ode, u_ode)
    n_new_particles = zeros(Int, length(semi.systems))

    foreach_system(semi) do system
        n_new_particles[system_indices(system, semi)] = collect_split_candidates!(system,
                                                                                  u_ode,
                                                                                  semi)
    end

    sum(n_new_particles) == 0 && return semi

    capacities = zeros(Int, length(semi.systems))
    foreach_system(semi) do system
        i = system_indices(system, semi)
        capacities[i] = capacity_after_split(system, n_new_particles[i])
    end
    resize_systems!(v_ode, u_ode, semi, capacities)

    foreach_system(semi) do system
        n_new_particles[system_indices(system, semi)] > 0 || return

        apply_splitting!(system, v_ode, u_ode, semi)
    end

    # The neighborhood searches have to find the new particles
    update_nhs!(semi, u_ode)

    return semi
end

# Return the number of new particles
@inline collect_split_candidates!(system, u_ode, semi) = 0

@inline function collect_split_candidates!(system::AbstractFluidSystem, u_ode, semi)
    return collect_split_candidates!(system, get_refinement(system), u_ode, semi)
end

@inline collect_split_candidates!(system, ::Nothing, u_ode, semi) = 0

function collect_split_candidates!(system, refinement, u_ode, semi)
    (; split_candidate) = system.cache
    (; max_mass_factor, splitting_pattern) = refinement

    set_zero!(split_candidate)

    @threaded semi for particle in each_integrated_particle(system)
        # `each_integrated_particle` only returns particles that are in bounds
        mass = @inbounds hydrodynamic_mass(system, particle)
        m_ref = @inbounds reference_mass(system, particle)
        @inbounds split_candidate[particle] = mass > max_mass_factor * m_ref
    end

    # Without candidates, there is nothing to split. This also avoids the splitting pattern,
    # which is not implemented in all dimensions.
    any(split_candidate) || return 0

    foreach_system(semi) do neighbor_system
        skip_splitting_near_boundary!(system, neighbor_system, u_ode, semi)
    end

    n_new_per_particle = n_split_particles(splitting_pattern, Val(ndims(system))) - 1

    return count(split_candidate) * n_new_per_particle
end

@inline skip_splitting_near_boundary!(system, neighbor_system, u_ode, semi) = system

# Do not split a particle if one of the new particles would be closer to a boundary particle
# than half of the boundary particle spacing. With dummy particles, the boundary surface is
# half a particle spacing in front of the boundary particles, so this prevents new particles
# on or behind the boundary surface.
# The boundary spacing is `particle_spacing(neighbor_system, neighbor)`, which also covers
# the override of a `RigidBodySystem`.
# TODO: This rule is not safe. It measures the distance to the boundary particles,
# not to the boundary surface. Inside the boundary, a point between two neighboring
# boundary particles is `Δs_b / 2` away from both, and a point in the center of a grid cell
# of boundary particles is `Δs_b / √2` away from all corners. Both pass this check.
# The new particles are placed `epsilon * h` away from the particle, which can be much
# larger than `Δs_b` for coarse particles, so they can end up at exactly these positions.
# A safer rule would be a boundary fraction `φ(x) = Σ_b V_b W(x - x_b)` with `V_b = Δs_b^d`,
# which is about 0.5 at a flat boundary surface and about 1 inside the boundary.
# TODO: The factor `1 / 2` assumes dummy particles. With Monaghan-Kajtar boundary particles,
# a new particle can end up behind a boundary of a single layer. The examples use
# dummy particles.
function skip_splitting_near_boundary!(system,
                                       neighbor_system::Union{WallBoundarySystem,
                                                              TotalLagrangianSPHSystem,
                                                              RigidBodySystem},
                                       u_ode, semi)
    (; split_candidate) = system.cache
    (; splitting_pattern) = get_refinement(system)
    (; epsilon) = splitting_pattern

    directions = split_directions(splitting_pattern, Val(ndims(system)))
    ELTYPE = eltype(system)

    u = wrap_u(u_ode, system, semi)
    u_neighbor = wrap_u(u_ode, neighbor_system, semi)
    system_coords = current_coordinates(u, system)
    neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

    # Note that each thread only writes to its own `particle`.
    # With variable smoothing lengths, `foreach_point_neighbor` filters pairs to the
    # larger of both compact supports, which always covers `epsilon * h + min_distance`.
    foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords, semi;
                           points=each_integrated_particle(system)) do particle, neighbor,
                                                                       pos_diff, _
        # The neighborhood search makes sure that `particle` and `neighbor` are in bounds
        (@inbounds split_candidate[particle]) || return

        min_distance = convert(ELTYPE,
                               (@inbounds particle_spacing(neighbor_system, neighbor)) / 2)

        # `pos_diff` is the position of `particle` relative to the boundary particle
        offset = epsilon * @inbounds smoothing_length(system, particle)
        if any(direction -> norm(pos_diff + offset * direction) < min_distance,
               directions)
            @inbounds split_candidate[particle] = false
        end
    end

    return system
end

# Do not split a particle if one of the new particles would be placed in an open boundary
# zone, where it would immediately be converted to an open boundary particle.
function skip_splitting_near_boundary!(system, neighbor_system::OpenBoundarySystem,
                                       u_ode, semi)
    # Only the fluid system of the open boundary converts particles
    neighbor_system.fluid_system_index[] == system_indices(system, semi) || return system

    (; split_candidate) = system.cache
    (; splitting_pattern) = get_refinement(system)
    (; epsilon) = splitting_pattern
    (; boundary_zones) = neighbor_system

    directions = split_directions(splitting_pattern, Val(ndims(system)))
    u = wrap_u(u_ode, system, semi)

    @threaded semi for particle in each_integrated_particle(system)
        # `each_integrated_particle` only returns particles that are in bounds
        (@inbounds split_candidate[particle]) || return

        position = @inbounds current_coords(u, system, particle)
        offset = epsilon * @inbounds smoothing_length(system, particle)

        for direction in directions
            new_position = position + offset * direction

            foreach_noalloc(boundary_zones) do boundary_zone
                if is_in_boundary_zone(boundary_zone, new_position)
                    @inbounds split_candidate[particle] = false
                end
            end
        end
    end

    return system
end

# Shared by splitting and merging, which both activate or deactivate particles
function require_system_buffer(system, action)
    if !(system.buffer isa SystemBuffer)
        throw(ArgumentError("$action requires a `SystemBuffer`. " *
                            "Pass `buffer_size` to the fluid system."))
    end

    return system
end

# Grow the buffer when the new particles would fill more than this fraction of it,
# by this factor (or more, see below)
const SPLIT_BUFFER_FILL_LIMIT = 0.95
const SPLIT_BUFFER_GROWTH_FACTOR = 1.25

@inline capacity_after_split(system, n_new_particles) = nparticles(system)

function capacity_after_split(system::AbstractFluidSystem, n_new_particles)
    n_new_particles == 0 && return nparticles(system)

    # `check_refinement_buffers` checks this before the simulation starts. The fluid
    # system constructors don't, so that systems with particle refinement can be built
    # without a buffer when they are never split (e.g. in unit tests).
    require_system_buffer(system, "splitting particles")
    (; buffer) = system

    capacity = nparticles(system)
    n_required = buffer.active_particle_count[] + n_new_particles

    n_required > SPLIT_BUFFER_FILL_LIMIT * capacity || return capacity

    # Keep a margin of `buffer.buffer_size` free slots after the new particles
    return max(round(Int, SPLIT_BUFFER_GROWTH_FACTOR * capacity),
               n_required + buffer.buffer_size)
end

function apply_splitting!(system, v_ode, u_ode, semi)
    (; splitting_pattern) = get_refinement(system)
    (; epsilon, alpha) = splitting_pattern
    (; split_candidate, target_spacing) = system.cache
    (; active_particle) = system.buffer

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    directions = split_directions(splitting_pattern, Val(ndims(system)))
    n_new_per_particle = length(directions)
    n_particles_after_split = n_new_per_particle + 1

    # The new particles of the `i`-th candidate are activated in the free slots
    # `(i - 1) * n_new_per_particle + 1` to `i * n_new_per_particle`
    candidates = findall(split_candidate)
    free_slots = findall(!, active_particle)
    @assert length(free_slots) >= length(candidates) * n_new_per_particle

    # The candidates and free slots are valid particle indices, and the assertion above
    # makes sure that there are enough free slots, so all accesses below are in bounds.
    @threaded semi for i in eachindex(candidates)
        particle = @inbounds candidates[i]

        h = @inbounds smoothing_length(system, particle)
        mass = @inbounds hydrodynamic_mass(system, particle) / n_particles_after_split
        position = @inbounds current_coords(u, system, particle)
        velocity = @inbounds current_velocity(v, system, particle)
        # TODO: The density of EDAC with `SummationDensity` is the one of the last
        # right-hand side evaluation. Check if this causes problems.
        density = @inbounds current_density(v, system, particle)
        pressure = @inbounds current_pressure(v, system, particle)
        spacing = @inbounds target_spacing[particle]

        # The particle itself stays in the center (Vacondio et al. 2016)
        @inbounds set_particle_mass!(system, particle, mass)
        @inbounds set_particle_smoothing_length!(system, particle, alpha * h)

        # As in the code of Haftu et al., the new particles copy the properties
        # of the particle.
        for j in 1:n_new_per_particle
            new_particle = @inbounds free_slots[(i - 1) * n_new_per_particle + j]
            new_position = position + epsilon * h * directions[j]

            @inbounds set_particle_position!(u, system, new_particle, new_position)
            @inbounds set_particle_velocity!(v, system, new_particle, velocity)
            @inbounds set_particle_density!(v, system, new_particle, density)
            @inbounds set_particle_pressure!(v, system, new_particle, pressure)
            @inbounds set_particle_mass!(system, new_particle, mass)
            @inbounds set_particle_smoothing_length!(system, new_particle, alpha * h)
            @inbounds target_spacing[new_particle] = spacing

            @inbounds active_particle[new_particle] = true
        end
    end

    update_system_buffer!(system.buffer)
    set_zero!(split_candidate)

    return system
end
