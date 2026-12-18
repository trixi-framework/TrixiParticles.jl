# Interaction for open boundaries only with `BoundaryModelDynamicalPressureZhang`
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                   neighbor_system, semi)
    (; fluid_system, cache) = particle_system

    sound_speed = system_sound_speed(fluid_system)

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_system_coords = current_coordinates(u_neighbor_system, neighbor_system)

    h = initial_smoothing_length(particle_system)

    # Loop over all pairs of particles and neighbors within the kernel cutoff
    foreach_point_neighbor(particle_system, neighbor_system,
                           system_coords, neighbor_system_coords, semi;
                           points=each_integrated_particle(particle_system)) do particle,
                                                                                neighbor,
                                                                                pos_diff,
                                                                                distance
        # Skip neighbors with (almost) the same position because the kernel gradient
        # is zero, but computing it would divide by zero (see `almostzero`).
        # Note that `return` only exits the closure, i.e., skips the current neighbor.
        skip_zero_distance(particle_system) && distance < almostzero(h) && return

        # With variable smoothing lengths, the pair is weighted with the average
        # smoothing length. The neighborhood search uses the largest compact support,
        # so the pair can be outside of the compact support of the average.
        h_ab = @inbounds open_boundary_pair_smoothing_length(particle_system,
                                                             neighbor_system,
                                                             particle, neighbor)
        kernel_ = system_smoothing_kernel(particle_system)
        distance >= compact_support(kernel_, h_ab) && return

        # Now that we know that `distance` is not zero, we can safely call the unsafe
        # version of the kernel gradient to avoid redundant zero checks.
        grad_kernel = kernel_grad_unsafe(kernel_, pos_diff, distance, h_ab)

        # `foreach_point_neighbor` makes sure that `particle` and `neighbor` are
        # in bounds of the respective system. For performance reasons, we use `@inbounds`
        # in this hot loop to avoid bounds checking when extracting particle quantities.
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)
        rho_b = @inbounds current_density(v_neighbor_system, neighbor_system, neighbor)

        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        v_b = @inbounds current_velocity(v_neighbor_system, neighbor_system, neighbor)

        m_a = @inbounds hydrodynamic_mass(particle_system, particle)
        m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)

        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)
        # Equivalent to `current_pressure(v_neighbor_system, neighbor_system, neighbor)`,
        # but returns `p_a` for boundaries and structures using `PressureMirroring`.
        p_b = @inbounds neighbor_pressure(v_neighbor_system, neighbor_system,
                                          neighbor, p_a)

        dv_pressure = pressure_acceleration(particle_system, neighbor_system,
                                            particle, neighbor,
                                            m_a, m_b, p_a, p_b, rho_a, rho_b, pos_diff,
                                            distance, grad_kernel,
                                            system_correction(particle_system))

        # This term vanishes for particles with full kernel support
        p_boundary = cache.pressure_boundary[particle]
        dv_pressure_boundary = 2 * p_boundary * (m_b / (rho_a * rho_b)) * grad_kernel

        # Propagate `@inbounds` to the viscosity function, which accesses particle data
        dv_viscosity_ = @inbounds add_dv_viscosity(zero(pos_diff),
                                                   viscosity_model(fluid_system,
                                                                   neighbor_system),
                                                   particle_system, neighbor_system,
                                                   v_particle_system, v_neighbor_system,
                                                   particle, neighbor, pos_diff, distance,
                                                   sound_speed, m_a, m_b, rho_a, rho_b,
                                                   v_a, v_b, grad_kernel)

        dv_particle = dv_pressure + dv_viscosity_ + dv_pressure_boundary

        for i in 1:ndims(particle_system)
            @inbounds dv[i, particle] += dv_particle[i]
        end

        v_a = current_velocity(v_particle_system, particle_system, particle)
        v_b = current_velocity(v_neighbor_system, neighbor_system, neighbor)
        v_diff = v_a - v_b

        # Propagate `@inbounds` to the continuity equation, which accesses particle data
        drho_particle = @inbounds add_continuity_equation(zero(rho_a),
                                                          particle_system,
                                                          neighbor_system,
                                                          particle, neighbor, pos_diff,
                                                          distance, m_b, rho_a, rho_b,
                                                          v_a, v_b,
                                                          grad_kernel)
        dv[end, particle] += drho_particle

        # Open boundary pressure evolution matches the corresponding fluid system:
        # - EDAC: Compute pressure evolution like the fluid system
        # - WCSPH: No pressure evolution (pressure from EOS)
        pressure_evolution!(dv, particle_system, neighbor_system, v_diff, grad_kernel,
                            particle, neighbor, pos_diff, distance,
                            sound_speed, m_a, m_b, p_a, p_b, rho_a, rho_b, fluid_system)
    end

    # TODO: Enabling the following causes angular momentum conservation tests to fail.
    # Discarding this step should be acceptable since its impact is negligible.
    #
    # @threaded semi for particle in each_integrated_particle(particle_system)
    #     boundary_zone = current_boundary_zone(particle_system, particle)
    #
    #     This ensures that, even during stages, the velocity remains aligned with the boundary zone
    #     project_velocity_on_face_normal!(dv, particle_system, particle, boundary_zone,
    #                                       boundary_model)
    # end

    return dv
end

@propagate_inbounds function open_boundary_pair_smoothing_length(particle_system,
                                                                 neighbor_system,
                                                                 particle, neighbor)
    return open_boundary_pair_smoothing_length(Val(has_variable_smoothing_length(particle_system)),
                                               particle_system, neighbor_system,
                                               particle, neighbor)
end

@inline function open_boundary_pair_smoothing_length(::Val{false}, particle_system,
                                                     neighbor_system, particle, neighbor)
    return initial_smoothing_length(particle_system)
end

@propagate_inbounds function open_boundary_pair_smoothing_length(::Val{true},
                                                                 particle_system,
                                                                 neighbor_system,
                                                                 particle, neighbor)
    return pair_average_smoothing_length(particle_system, neighbor_system,
                                         particle, neighbor)
end

function pressure_evolution!(dv, particle_system, neighbor_system, v_diff, grad_kernel,
                             particle, neighbor, pos_diff, distance,
                             sound_speed, m_a, m_b, p_a, p_b, rho_a, rho_b,
                             fluid_system::WeaklyCompressibleSPHSystem)
    return dv
end

function pressure_evolution!(dv, particle_system, neighbor_system, v_diff, grad_kernel,
                             particle, neighbor, pos_diff, distance,
                             sound_speed, m_a, m_b, p_a, p_b, rho_a, rho_b,
                             fluid_system::EntropicallyDampedSPHSystem)
    # The open boundary has no refinement of its own. With a refined fluid, its particles
    # use the form for constant smoothing lengths with the kernel gradient of the average
    # smoothing length (see `open_boundary_pair_smoothing_length`) and `β = 1`.
    pressure_evolution!(Val(false), dv, particle_system, neighbor_system, v_diff,
                        grad_kernel, particle, neighbor, pos_diff, distance,
                        sound_speed, m_a, m_b, p_a, p_b, rho_a, rho_b, fluid_system.nu_edac,
                        nothing)
end
