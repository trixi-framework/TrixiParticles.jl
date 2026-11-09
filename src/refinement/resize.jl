# Resizing of systems with particle refinement.
#
# Splitting particles needs more particles than a system was created with. Systems with
# particle refinement and a `SystemBuffer` can therefore grow: the new particles are added
# as inactive buffer particles at the end of the system. Systems can only grow, since
# deleting particles only deactivates them.

# Resize the systems of `semi` to `n_particles[i]` particles for the `i`-th system and
# resize `v_ode` and `u_ode` accordingly. The new particles are inactive buffer particles,
# so `n_particles[i]` is the new total number of particles of the system.
#
# Only fluid systems with particle refinement and a `SystemBuffer` can be resized, and only
# to a larger number of particles. All other systems must keep their number of particles.
#
# The data of all systems in `v_ode` and `u_ode` is kept, and the neighborhood searches
# of the resized systems are recreated with the new number of particles.
#
# This changes the length of `v_ode` and `u_ode`. The integrator holds copies of these
# vectors, so a callback that calls this function has to resize the integrator as well.
# Note that `resize!(integrator, n)` does not work here: `u` and `v` are an `ArrayPartition`
# whose parts have different lengths, and the integrator caches (`uprev`, `k`, `fsal`, ...)
# have to be resized too. The callback that does both follows in #1389.
function resize_systems!(v_ode, u_ode, semi, n_particles)
    (; systems) = semi

    if length(n_particles) != length(systems)
        throw(ArgumentError("`n_particles` must have one entry per system"))
    end

    resized = [n_particles[i] != nparticles(systems[i]) for i in eachindex(systems)]
    any(resized) || return semi

    # Check all systems before changing anything
    for i in eachindex(systems)
        resized[i] && check_resize(systems[i], n_particles[i], i, semi)
    end

    # Copy all of `v_ode` and `u_ode`. Resizing is rare (splitting grows the buffer only
    # when it is almost full, see #1386), and moving the data of the systems behind a
    # resized one in place would copy as well, since broadcasting unaliases the overlapping
    # views.
    v_old = copy(v_ode)
    u_old = copy(u_ode)
    ranges_v_old = copy(semi.ranges_v)
    ranges_u_old = copy(semi.ranges_u)
    n_particles_old = [nparticles(system) for system in systems]

    for i in eachindex(systems)
        resized[i] && resize_system!(systems[i], n_particles[i])
    end

    # The particles of each system are stored in a contiguous range with the particle
    # as the last dimension, so the old data is the beginning of the new range.
    ranges_u, ranges_v = ranges_uv(systems)
    resize!(v_ode, sum(length, ranges_v))
    resize!(u_ode, sum(length, ranges_u))

    for i in eachindex(systems)
        n_v = length(ranges_v_old[i])
        n_u = length(ranges_u_old[i])
        range_v_new = first(ranges_v[i]):(first(ranges_v[i]) + n_v - 1)
        range_u_new = first(ranges_u[i]):(first(ranges_u[i]) + n_u - 1)

        view(v_ode, range_v_new) .= view(v_old, ranges_v_old[i])
        view(u_ode, range_u_new) .= view(u_old, ranges_u_old[i])
    end

    copyto!(semi.ranges_v, ranges_v)
    copyto!(semi.ranges_u, ranges_u)

    # Initialize the new particles as inactive particles
    foreach_system(semi) do system
        system_index = system_indices(system, semi)
        resized[system_index] || return

        v = wrap_v(v_ode, system, semi)
        u = wrap_u(u_ode, system, semi)

        new_particles = (n_particles_old[system_index] + 1):nparticles(system)

        # This is a kernel on GPUs, where `v`, `u` and the system data cannot be
        # accessed from the CPU. All new particles are in bounds after resizing.
        @threaded semi for particle in new_particles
            @inbounds initialize_inactive_particle!(system, v, u, particle)
        end
    end

    resize_neighborhood_searches!(semi.neighborhood_search_handler, semi, resized)
    initialize_resized_neighborhood_searches!(semi, u_ode, resized)

    return semi
end

function check_resize(system, n, system_index, semi)
    if !(system isa AbstractFluidSystem) || isnothing(get_refinement(system))
        throw(ArgumentError("only fluid systems with particle refinement can be resized, " *
                            "but a different number of particles was requested for the " *
                            "system `$(nameof(typeof(system)))`"))
    end

    if !(buffer(system) isa SystemBuffer)
        throw(ArgumentError("resizing a system requires a `SystemBuffer`. " *
                            "Pass `buffer_size` to the fluid system."))
    end

    if n < nparticles(system)
        throw(ArgumentError("systems can only grow, but the number of particles of " *
                            "the system `$(nameof(typeof(system)))` would change from " *
                            "$(nparticles(system)) to $n"))
    end

    # TODO: The shifting caches (e.g. the shifting velocity) are matrices, which cannot
    # be resized. Resizing them is added together with the shifting changes in #1388.
    if !isnothing(shifting_technique(system))
        throw(ArgumentError("resizing a system with a shifting technique is not " *
                            "supported yet"))
    end

    if !isnothing(system.surface_normal_method) || !isnothing(system.surface_tension)
        throw(ArgumentError("resizing a system with surface normals or surface tension " *
                            "is not supported yet"))
    end

    # Corrections are not checked here: only systems with particle refinement can be
    # resized, and `check_configuration` rejects a correction for those. Per-particle
    # caches of a correction would not be resized.
    check_resize_scheme(system)

    # TODO: The open boundary stores data per fluid particle.
    # Resizing it is added together with the open boundary changes in #1390.
    # Until then, this check is not reached: `check_configuration` already rejects
    # particle refinement next to an open boundary.
    foreach_system(semi) do open_boundary
        open_boundary isa OpenBoundarySystem || return

        if open_boundary.fluid_system === system
            throw(ArgumentError("resizing a fluid system with an open boundary is not " *
                                "supported yet"))
        end
    end

    return system
end

check_resize_scheme(system) = system

function check_resize_scheme(system::WeaklyCompressibleSPHSystem)
    # TODO: This cache contains matrices, which cannot be resized
    if system.density_diffusion isa DensityDiffusionAntuono
        throw(ArgumentError("resizing a system with `DensityDiffusionAntuono` is not " *
                            "supported yet"))
    end

    return system
end

# Add `n - nparticles(system)` inactive particles to the end of `system`
function resize_system!(system::AbstractFluidSystem, n)
    (; mass, smoothing_length, cache, density_calculator, initial_condition) = system
    refinement = get_refinement(system)
    (; reference_density) = refinement

    # `initial_condition` keeps the initial particles and buffer particles. Restarting
    # from a resized system is not supported yet.
    #
    # The new particles are inactive placeholders. Their values are set when they are
    # activated.
    spacing_new = initial_condition.particle_spacing
    mass_new = reference_density * spacing_new^ndims(system)
    resize_and_fill!(mass, n, mass_new)
    resize_and_fill!(smoothing_length, n, initial_smoothing_length(system))

    resize_cache_refinement!(cache, refinement, n, spacing_new)
    resize_cache_density!(cache, density_calculator, n, reference_density)
    resize_scheme_data!(system, n)
    resize_buffer!(buffer(system), n)

    return system
end

@propagate_inbounds function initialize_inactive_particle!(system, v, u, particle)
    (; reference_density) = get_refinement(system)

    deactivate_particle!(system, particle, v, u)
    set_particle_density!(v, system, particle, reference_density)
    set_particle_pressure!(v, system, particle, zero(eltype(system)))

    return system
end

# Recreate all neighborhood searches whose neighbor system was resized, so that they can
# hold the new number of particles. The TLSPH self-interaction search is stored in the
# system and is never resized.
function resize_neighborhood_searches!(handler::PairsNHSHandler, semi, resized)
    (; neighborhood_searches) = handler
    (; systems, parallelization_backend) = semi

    for neighbor_index in eachindex(systems)
        resized[neighbor_index] || continue
        n_points = nparticles(systems[neighbor_index])

        for system_index in axes(neighborhood_searches, 1)
            nhs = neighborhood_searches[system_index, neighbor_index]
            nhs_new = copy_resized_neighborhood_search(nhs, n_points,
                                                       parallelization_backend)
            neighborhood_searches[system_index, neighbor_index] = nhs_new
        end
    end

    return handler
end

function resize_neighborhood_searches!(handler::SharedNHSHandler, semi, resized)
    (; neighborhood_searches) = handler
    (; systems, parallelization_backend) = semi

    for neighbor_index in eachindex(systems)
        resized[neighbor_index] || continue
        n_points = nparticles(systems[neighbor_index])
        searches = neighborhood_searches[neighbor_index]

        for radius_index in eachindex(searches)
            nhs = searches[radius_index]
            searches[radius_index] = copy_resized_neighborhood_search(nhs, n_points,
                                                                      parallelization_backend)
        end
    end

    return handler
end

function copy_resized_neighborhood_search(nhs, n_points, parallelization_backend)
    nhs_new = copy_neighborhood_search(nhs, PointNeighbors.search_radius(nhs), n_points)

    # `copy_neighborhood_search` creates the neighborhood search on the CPU,
    # so move it to the GPU as in `semidiscretize`
    return adapt_resized_neighborhood_search(nhs_new, parallelization_backend)
end

adapt_resized_neighborhood_search(nhs, parallelization_backend) = nhs

function adapt_resized_neighborhood_search(nhs,
                                           parallelization_backend::KernelAbstractions.GPU)
    return Adapt.adapt(parallelization_backend, nhs)
end

# Initialize the recreated neighborhood searches with the current coordinates.
# With a `SharedNHSHandler`, several pairs of systems use the same search, which is
# initialized only once.
function initialize_resized_neighborhood_searches!(semi, u_ode, resized)
    initialized = []

    foreach_system(semi) do system
        foreach_system(semi) do neighbor
            resized[system_indices(neighbor, semi)] || return

            nhs = get_neighborhood_search(system, neighbor, semi)
            any(nhs_initialized -> nhs_initialized === nhs, initialized) && return
            push!(initialized, nhs)

            u_system = wrap_u(u_ode, system, semi)
            u_neighbor = wrap_u(u_ode, neighbor, semi)

            PointNeighbors.initialize!(nhs,
                                       current_coordinates(u_system, system),
                                       current_coordinates(u_neighbor, neighbor),
                                       eachindex_y=each_active_particle(neighbor),
                                       parallelization_backend=semi.parallelization_backend)
        end
    end

    return semi
end
