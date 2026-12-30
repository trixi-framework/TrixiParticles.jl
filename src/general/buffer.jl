struct SystemBuffer{AP, APC, EP}
    active_particle       :: AP # Vector{Bool}
    active_particle_count :: APC
    eachparticle          :: EP # Vector{Int}
    buffer_size           :: Int # initial number of buffer particles, not updated by resizing
end

function SystemBuffer(active_size, buffer_size::Integer)
    # Using a `BitVector` is not an option as writing to it is not thread-safe.
    active_particle = vcat(fill(true, active_size), fill(false, buffer_size))
    eachparticle = collect(eachindex(active_particle))

    return SystemBuffer(active_particle, Ref(active_size), eachparticle, Int(buffer_size))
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

# Add inactive particles to the end of the buffer until it has `n` particles
function resize_buffer!(buffer::SystemBuffer, n)
    (; active_particle, eachparticle) = buffer

    resize_and_fill!(active_particle, n, false)

    n_old = length(eachparticle)
    resize!(eachparticle, n)
    eachparticle[(n_old + 1):n] .= (n_old + 1):n

    return buffer
end

@inline each_integrated_particle(system, buffer) = each_active_particle(system, buffer)

@inline function active_coordinates(u, system, buffer)
    return view(u, :, each_active_particle(system, buffer))
end

@inline function each_active_particle(system, buffer)
    return view(buffer.eachparticle, 1:buffer.active_particle_count[])
end

@inline function deactivate_particle!(system, particle, v, u)
    (; active_particle) = system.buffer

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

    # `deactivate_particle!` and `active_particle[particle] = true`
    # are never called on the same buffer inside a kernel,
    # so we don't have any race conditions on this `active_particle` vector.
    active_particle[particle] = false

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
    system_coords .= indexable(system_coords)[:, combined_perm]
    system_velocity .= indexable(system_velocity)[:, combined_perm]
    system_pressure .= indexable(system_pressure)[combined_perm]
    system_density .= indexable(system_density)[combined_perm]
    sort_mass_and_smoothing_length!(system, combined_perm)
    sort_target_spacing!(system, combined_perm)
    sort_cache_shifting!(system.cache, shifting_technique(system), ndims(system),
                         combined_perm)

    # Update buffer
    buffer.active_particle_count[] = count(active_particle)
    buffer.eachparticle[1:buffer.active_particle_count[]] .= 1:buffer.active_particle_count[]

    return buffer
end
