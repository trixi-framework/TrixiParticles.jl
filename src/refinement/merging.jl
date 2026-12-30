# Merge pairs of particles of fluid systems with particle refinement
# (Alg. 3 in Haftu et al. [Haftu2022](@cite)).
# `merge_particles!(semi, v_ode, u_ode; before_splitting=false)` merges a particle with its
# nearest eligible neighbor if both particles choose each other, if their distance is
# smaller than `(h_a + h_b) / 2` and if the merged mass is smaller than `max_mass_factor`
# times the smaller reference mass of both particles.
#
# As in the code of Haftu et al., merging is done in two phases:
# - Before splitting (`before_splitting=true`), all particles below `max_mass_factor`
#   times their reference mass can merge. This is done in one round.
# - After splitting, only particles below `min_mass_factor` times their reference mass
#   can merge, so that the new particles of a split are only merged back if they are
#   too light for their target spacing. This is done in up to three rounds.
#
# The particle with the smaller index takes the merged properties, and the other particle
# is deactivated, so that its slot in the `SystemBuffer` can be reused.
function merge_particles!(semi, v_ode, u_ode; before_splitting=false)
    n_merged = zeros(Int, length(semi.systems))

    foreach_system(semi) do system
        n_merged[system_indices(system, semi)] = merge_particles!(system, v_ode, u_ode,
                                                                  semi; before_splitting)
    end

    # The neighborhood searches must not find the deactivated particles
    sum(n_merged) > 0 && update_nhs!(semi, u_ode)

    return semi
end

# Number of merge rounds before and after splitting. Each round merges the pairs that
# choose each other, so a particle that merged in one round can merge again in the next
# round. The code of Haftu et al. does the same, with a fixed number of rounds.
const MERGE_ROUNDS_BEFORE_SPLITTING = 1
const MERGE_ROUNDS_AFTER_SPLITTING = 3

# Return the number of merged pairs
@inline merge_particles!(system, v_ode, u_ode, semi; before_splitting) = 0

@inline function merge_particles!(system::AbstractFluidSystem, v_ode, u_ode, semi;
                                  before_splitting)
    return merge_particles!(system, get_refinement(system), v_ode, u_ode, semi;
                            before_splitting)
end

@inline merge_particles!(system, ::Nothing, v_ode, u_ode, semi; before_splitting) = 0

function merge_particles!(system, refinement, v_ode, u_ode, semi; before_splitting)
    (; max_mass_factor, min_mass_factor) = refinement

    if before_splitting
        mass_limit_factor = max_mass_factor
        n_rounds = MERGE_ROUNDS_BEFORE_SPLITTING
    else
        mass_limit_factor = min_mass_factor
        n_rounds = MERGE_ROUNDS_AFTER_SPLITTING
    end

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)
    neighborhood_search = get_neighborhood_search(system, semi)

    n_merged = 0
    for round in 1:n_rounds
        collect_merge_partners!(system, u, semi, mass_limit_factor)

        n_pairs = count_merge_pairs!(system, semi)
        # Without new pairs, the following rounds would find the same partners
        n_pairs == 0 && break

        # This is only checked when there is something to merge, so that systems without
        # a buffer can be used as long as no particles merge.
        require_system_buffer(system, "merging particles")

        apply_merging!(system, v, u, semi)
        n_merged += n_pairs

        # The next round must not find the deactivated particles.
        # After the last round, `merge_particles!(semi, ...)` updates all
        # neighborhood searches.
        update_system_buffer!(system.buffer)
        round < n_rounds && update_nhs!(neighborhood_search, system, system, u, u, semi)
    end

    return n_merged
end

# Find the merge partner of each particle. A particle without a partner gets the partner 0.
function collect_merge_partners!(system, u, semi, mass_limit_factor)
    (; merge_partner) = system.cache
    (; max_mass_factor) = get_refinement(system)
    ELTYPE = eltype(system)

    set_zero!(merge_partner)

    system_coords = current_coordinates(u, system)

    # Get these outside of the loop, since `semi` cannot be passed to a GPU kernel
    neighborhood_search = get_neighborhood_search(system, semi)
    backend = semi.parallelization_backend

    # The nearest neighbor and its distance.
    # With equal distances, take the smaller index to be independent of the loop order.
    init = (0, typemax(ELTYPE))
    nearest(a, b) = (a[2], a[1]) <= (b[2], b[1]) ? a : b

    @threaded semi for particle in each_integrated_particle(system)
        # `each_integrated_particle` only returns particles that are in bounds
        m_a = @inbounds hydrodynamic_mass(system, particle)
        m_ref_a = @inbounds reference_mass(system, particle)
        m_a < mass_limit_factor * m_ref_a || return

        h_a = @inbounds smoothing_length(system, particle)

        partner,
        _ = mapreduce_neighbor(nearest, system_coords, system_coords,
                               neighborhood_search, backend,
                               particle; init) do _, neighbor, _, distance
            neighbor == particle && return init

            # The neighborhood search makes sure that `neighbor` is in bounds
            h_b = @inbounds smoothing_length(system, neighbor)
            distance < (h_a + h_b) / 2 || return init

            m_b = @inbounds hydrodynamic_mass(system, neighbor)
            m_ref_b = @inbounds reference_mass(system, neighbor)
            m_b < mass_limit_factor * m_ref_b || return init

            # The merged particle must not be split again
            m_a + m_b < max_mass_factor * min(m_ref_a, m_ref_b) || return init

            return (neighbor, distance)
        end

        @inbounds merge_partner[particle] = partner
    end

    return system
end

# A pair is merged if both particles chose each other.
# Flag the particle with the smaller index of each pair, which merges the pair, and return
# the number of pairs. The flags are set in a threaded loop and counted afterwards, so that
# no device array is indexed in a closure on the host (which does not work on GPUs).
function count_merge_pairs!(system, semi)
    (; merge_partner, merge_pair) = system.cache

    set_zero!(merge_pair)

    @threaded semi for particle in each_integrated_particle(system)
        # `each_integrated_particle` only returns particles that are in bounds, and the
        # partners are particles of this system found by the neighborhood search
        partner = @inbounds merge_partner[particle]
        @inbounds merge_pair[particle] = partner > particle &&
                                         merge_partner[partner] == particle
    end

    return count(merge_pair)
end

function apply_merging!(system, v, u, semi)
    (; merge_partner, merge_pair) = system.cache
    (; smoothing_kernel) = system
    ELTYPE = eltype(system)

    periodic_box = get_neighborhood_search(system, semi).periodic_box
    kernel_0 = kernel(smoothing_kernel, zero(ELTYPE), one(ELTYPE))

    # Each pair is merged by the thread of the particle with the smaller index (see
    # `count_merge_pairs!`). This thread is the only one that reads or writes the data
    # of both particles.
    # `each_integrated_particle` only returns particles that are in bounds, and the
    # partners are particles of this system found by the neighborhood search.
    @threaded semi for particle in each_integrated_particle(system)
        (@inbounds merge_pair[particle]) || return

        partner = @inbounds merge_partner[particle]

        m_a = @inbounds hydrodynamic_mass(system, particle)
        m_b = @inbounds hydrodynamic_mass(system, partner)
        m_merged = m_a + m_b

        # The position of `particle` relative to `partner`, across periodic boundaries.
        # Otherwise, a pair on opposite sides of a periodic box would be merged
        # into the middle of the box.
        pos_a = @inbounds current_coords(u, system, particle)
        pos_b = @inbounds current_coords(u, system, partner)
        pos_diff = periodic_pos_diff(pos_a - pos_b, periodic_box)
        distance = norm(pos_diff)

        # The center of mass (Eq. 32). Keep coordinates unwrapped, consistent with
        # `apply_splitting!` and `apply_shift!`.
        position = pos_a - m_b / m_merged * pos_diff

        # Smoothing length such that the kernel of the merged particle at its center
        # matches the kernels of both particles there (Eq. 34)
        h_a = @inbounds smoothing_length(system, particle)
        h_b = @inbounds smoothing_length(system, partner)
        w_a = m_a * kernel(smoothing_kernel, m_b / m_merged * distance, h_a)
        w_b = m_b * kernel(smoothing_kernel, m_a / m_merged * distance, h_b)
        h_merged = root_ndims(m_merged * kernel_0 / (w_a + w_b), Val(ndims(system)))

        # Conserve the momentum (Eq. 33)
        v_a = @inbounds current_velocity(v, system, particle)
        v_b = @inbounds current_velocity(v, system, partner)
        velocity = (m_a * v_a + m_b * v_b) / m_merged

        # The pressure is averaged by mass, as in the code of Haftu et al.
        p_a = @inbounds current_pressure(v, system, particle)
        p_b = @inbounds current_pressure(v, system, partner)
        pressure = (m_a * p_a + m_b * p_b) / m_merged

        # The merged particle keeps the volume of both particles, so that its density
        # does not depend on which particle has the smaller index. The code of
        # Haftu et al. keeps the density of the particle with the smaller index, but
        # it computes the density by summation, which overwrites it in the next step.
        density_a = @inbounds current_density(v, system, particle)
        density_b = @inbounds current_density(v, system, partner)
        density = m_merged / (m_a / density_a + m_b / density_b)

        @inbounds set_particle_position!(u, system, particle, position)
        @inbounds set_particle_velocity!(v, system, particle, velocity)
        @inbounds set_particle_density!(v, system, particle, density)
        @inbounds set_particle_pressure!(v, system, particle, pressure)
        @inbounds set_particle_mass!(system, particle, m_merged)
        @inbounds set_particle_smoothing_length!(system, particle, h_merged)

        deactivate_particle!(system, partner, v, u)
    end

    return system
end

# The minimum image of `pos_diff` in a periodic box.
# PointNeighbors only has this inside of its neighbor loops (`compute_periodic_distance`,
# which only wraps a `pos_diff` that is beyond the search radius), so it is repeated here.
# TODO: Upstream a public minimum-image helper to PointNeighbors.jl.
@inline periodic_pos_diff(pos_diff, ::Nothing) = pos_diff

@inline function periodic_pos_diff(pos_diff, periodic_box)
    return pos_diff - periodic_box.size .* round.(pos_diff ./ periodic_box.size)
end
