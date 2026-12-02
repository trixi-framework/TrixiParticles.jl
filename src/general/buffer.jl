struct SystemBuffer{AP, APC, EP}
    active_particle       :: AP # Vector{Bool}
    active_particle_count :: APC
    eachparticle          :: EP # Vector{Int}
    buffer_size           :: Int
end

function SystemBuffer(active_size, buffer_size::Integer)
    # Using a `BitVector` is not an option as writing to it is not thread-safe.
    active_particle = vcat(fill(true, active_size), fill(false, buffer_size))
    eachparticle = collect(eachindex(active_particle))

    return SystemBuffer(active_particle, Ref(active_size), eachparticle, buffer_size)
end

allocate_buffer(initial_condition, ::Nothing) = initial_condition

function allocate_buffer(initial_condition, buffer::SystemBuffer)
    (; buffer_size) = buffer

    # Initialize particles far away from simulation domain
    coordinates = fill(eltype(initial_condition)(1e16), ndims(initial_condition),
                       buffer_size)

    if all(rho -> isapprox(rho, first(initial_condition.density), atol=eps(), rtol=eps()),
           initial_condition.density)
        density = first(initial_condition.density)
    else
        throw(ArgumentError("`initial_condition.density` needs to be constant when using `SystemBuffer`"))
    end

    particle_spacing = initial_condition.particle_spacing

    buffer_ic = InitialCondition(; coordinates, density, particle_spacing)

    return union(initial_condition, buffer_ic)
end

# By default, there is no buffer.
# Dispatch by system type to handle systems that provide a buffer.
@inline buffer(system) = nothing

@inline update_system_buffer!(buffer::Nothing) = buffer

# TODO `resize` allocates. Find a non-allocating version
@inline function update_system_buffer!(buffer::SystemBuffer)
    (; active_particle) = buffer

    # TODO: Parallelize (see https://github.com/trixi-framework/TrixiParticles.jl/issues/810)
    # Update the number of active particles and the active particle indices
    buffer.active_particle_count[] = count(active_particle)
    buffer.eachparticle[1:buffer.active_particle_count[]] .= findall(active_particle)

    return buffer
end

@inline each_integrated_particle(system, buffer) = each_active_particle(system, buffer)

@inline function active_coordinates(u, system, buffer)
    return view(u, :, each_active_particle(system, buffer))
end

@inline function each_active_particle(system, buffer)
    return view(buffer.eachparticle, 1:buffer.active_particle_count[])
end

# Deactivate a particle: mark it as inactive and apply the state of inactive particles
# to `v` and `u` (see `apply_inactive_state!`).
@inline function deactivate_particle!(system, particle, v, u)
    apply_inactive_state!(system, particle, v, u)
    mark_inactive!(system, particle)

    return system
end

# Only mark a particle as inactive without modifying the integration arrays.
# This is used before the update of the neighborhood searches, where `v` and `u` must not
# be modified (see `deactivate_out_of_bounds_particles!`). The state of inactive particles
# is then applied in `update_systems_and_nhs`.
@inline function mark_inactive!(system, particle)
    (; active_particle) = system.buffer

    # `mark_inactive!` and `active_particle[particle] = true`
    # are never called on the same buffer inside a kernel,
    # so we don't have any race conditions on this `active_particle` vector.
    active_particle[particle] = false

    return system
end

# Apply the state of an inactive particle in the integration arrays.
@inline function apply_inactive_state!(system, particle, v, u)
    # Set particle far away from simulation domain
    for dim in 1:ndims(system)
        # Inf or NaN causes instability outcome.
        u[dim, particle] = eltype(system)(1e16)
    end

    # To ensure that the velocity of an inactive particle does not dominate the time step
    # in adaptive time integrators, set this velocity to zero.
    # Additionally, this enables map-reduce operations for `v_max` computation
    # without having to distinguish inactive particles.
    for dim in 1:ndims(system)
        v[dim, particle] = 0
    end

    return system
end

# Apply the state of inactive particles (see `apply_inactive_state!`) to all inactive
# particles of all systems with a buffer.
function apply_inactive_states!(v_ode, u_ode, semi)
    foreach_system_wrapped(semi, v_ode, u_ode) do system, v, u
        apply_inactive_states!(system, buffer(system), v, u, semi)
    end

    return v_ode, u_ode
end

apply_inactive_states!(system, ::Nothing, v, u, semi) = system

function apply_inactive_states!(system, buffer::SystemBuffer, v, u, semi)
    (; active_particle) = buffer

    @threaded semi for particle in eachindex(active_particle)
        if !active_particle[particle]
            apply_inactive_state!(system, particle, v, u)
        end
    end

    return system
end

function sort_system!(system, v, u, perm, buffer::SystemBuffer)
    (; active_particle) = buffer

    # Note that the following contain also inactive particles
    system_coords = current_coordinates(u, system)
    system_velocity = current_velocity(v, system)
    system_density = current_density(v, system)
    system_pressure = current_pressure(v, system)

    # First permutation: sort by desired `perm`
    active_particle_sorted = active_particle[perm]

    # Second permutation: move inactive particles to the end (true first, false last)
    perm2 = sortperm(transfer2cpu(active_particle_sorted), rev=true)

    # Combined permutation
    combined_perm = perm[perm2]

    # Apply to all data
    active_particle .= active_particle_sorted[perm2]
    system_coords .= system_coords[:, combined_perm]
    system_velocity .= system_velocity[:, combined_perm]
    system_pressure .= system_pressure[combined_perm]
    system_density .= system_density[combined_perm]

    # Update buffer
    buffer.active_particle_count[] = count(active_particle)
    buffer.eachparticle[1:buffer.active_particle_count[]] .= 1:buffer.active_particle_count[]

    return buffer
end
