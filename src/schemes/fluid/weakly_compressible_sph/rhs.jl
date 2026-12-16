# Computes the forces that particles in `particle_system` experience from particles
# in `neighbor_system` and updates `dv` accordingly.
# It takes into account pressure forces, viscosity, and for `ContinuityDensity` updates
# the density using the continuity equation.
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::WeaklyCompressibleSPHSystem, neighbor_system, semi;
                   eachparticle=each_integrated_particle(particle_system),
                   kwargs...)
    (; density_calculator, correction) = particle_system
    gradient_correction = correction_gradient(correction)

    sound_speed = system_sound_speed(particle_system)

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_system_coords = current_coordinates(u_neighbor_system, neighbor_system)
    neighborhood_search = get_neighborhood_search(particle_system, neighbor_system, semi)
    backend = semi.parallelization_backend

    h = initial_smoothing_length(particle_system)
    zero_distance_threshold = almostzero(h)
    zero_distance_mode = zero_distance_gradient_mode(particle_system, neighbor_system)
    wall_slip = planar_slip(semi)
    pair_viscosity = !uses_quadratic_viscosity(wall_slip)
    slip = scalar_stencil(wall_slip)
    image_search = reflected_search(slip, semi, neighborhood_search)

    @threaded semi for particle in eachparticle
        # We are looping over the particles of `particle_system`, so it is guaranteed
        # that `particle` is in bounds of `particle_system`.
        m_a = @inbounds hydrodynamic_mass(particle_system, particle)
        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)

        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)
        terms = reflected_terms(slip, system_coords, particle, particle_system)

        # Accumulate the RHS contributions over all neighbors before writing to `dv`,
        # to reduce the number of memory writes.
        @inline function dv_drho_sum(a, b)
            dv_a, drho_a = a
            dv_b, drho_b = b
            return dv_a + dv_b, drho_a + drho_b
        end
        init = (zero(v_a), zero(rho_a))

        # Loop over all neighbors within the kernel cutoff.
        # Make sure that the returned names `dv_particle_` and `drho_particle_`
        # are not used inside the closure to avoid allocations.
        (dv_particle_,
         drho_particle_) = @inbounds mapreduce_neighbor(dv_drho_sum, system_coords,
                                                        neighbor_system_coords,
                                                        neighborhood_search,
                                                        backend, particle;
                                                        init) do particle, neighbor,
                                                                 pos_diff, distance
            # Skip neighbors with the same position when both endpoint gradients are zero.
            # Note that `return` only exits the closure, i.e., skips the current neighbor.
            if skip_zero_distance(zero_distance_mode, distance, zero_distance_threshold)
                return init
            end

            grad_kernel,
            other_gradient = momentum_gradients(zero_distance_mode, particle_system,
                                                neighbor_system, pos_diff, distance,
                                                particle, neighbor, zero_distance_threshold)

            # `foreach_neighbor` makes sure that `neighbor` is in bounds of `neighbor_system`
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
            v_b = @inbounds current_velocity(v_neighbor_system, neighbor_system, neighbor)
            rho_b = @inbounds current_density(v_neighbor_system, neighbor_system, neighbor)

            # The following call is equivalent to
            #     `p_b = current_pressure(v_neighbor_system, neighbor_system, neighbor)`
            # For boundaries and structures using `PressureMirroring`, this returns
            # `p_b = p_a`, which is the pressure of the fluid particle.
            p_b = @inbounds neighbor_pressure(v_neighbor_system, neighbor_system,
                                              neighbor, p_a)

            # Propagate `@inbounds` to the momentum equation, which accesses particle data.
            dv_particle = @inbounds add_momentum_equation(zero(v_a), particle_system,
                                                          neighbor_system,
                                                          v_particle_system,
                                                          v_neighbor_system,
                                                          particle, neighbor,
                                                          pos_diff, distance, grad_kernel,
                                                          sound_speed, m_a, m_b, p_a, p_b,
                                                          rho_a, rho_b, v_a, v_b,
                                                          other_gradient; pair_viscosity)

            # Extra terms in the momentum equation when using a shifting technique.
            # These are not included in `add_momentum_equation` because they must not be
            # applied to structures (see `interact_structure_fluid!`).
            dv_particle = @inbounds add_dv_shifting(dv_particle,
                                                    shifting_technique(particle_system),
                                                    particle_system, neighbor_system,
                                                    v_particle_system, v_neighbor_system,
                                                    particle, neighbor, m_a, m_b, rho_a,
                                                    rho_b, v_a, v_b, pos_diff, distance,
                                                    grad_kernel, gradient_correction)

            # Zero only the physical difference for reflected compression. The
            # density transport along the shifted trajectory still uses this pair.
            continuity_velocity = terms.continuity ? v_a : v_b
            drho_particle = zero(rho_a)

            # TODO If variable smoothing_length is used, this should use the neighbor smoothing length
            # Propagate `@inbounds` to the continuity equation, which accesses particle data
            drho_particle = @inbounds add_continuity_equation(drho_particle,
                                                              density_calculator,
                                                              particle_system,
                                                              neighbor_system,
                                                              particle, neighbor,
                                                              pos_diff, distance,
                                                              m_b, rho_a, rho_b, v_a,
                                                              continuity_velocity,
                                                              grad_kernel;
                                                              apply_diffusion=(!terms.diffusion))

            return dv_particle, drho_particle
        end

        for i in eachindex(dv_particle_)
            @inbounds dv[i, particle] += dv_particle_[i]
        end
        @inbounds write_drho_particle!(dv, density_calculator, drho_particle_, particle)
        if terms.active && particle_system === neighbor_system
            add_planar_rates!(dv, v_particle_system, system_coords, particle_system,
                              image_search, backend, particle, slip)
        end
    end

    return add_reflected_viscosity!(dv, v_particle_system, u_particle_system,
                                    particle_system,
                                    neighbor_system, semi, eachparticle)
end

@propagate_inbounds function neighbor_pressure(v_neighbor_system, neighbor_system,
                                               neighbor, p_a)
    return neighbor_pressure(v_neighbor_system, neighbor_system,
                             system_boundary_model(neighbor_system), neighbor, p_a)
end

@propagate_inbounds function neighbor_pressure(v_neighbor_system, neighbor_system,
                                               boundary_model, neighbor, p_a)
    return current_pressure(v_neighbor_system, neighbor_system, neighbor)
end

@inline function neighbor_pressure(v_neighbor_system,
                                   neighbor_system::Union{WallBoundarySystem{<:BoundaryModelDummyParticles{PressureMirroring}},
                                                          TotalLagrangianSPHSystem{<:BoundaryModelDummyParticles{PressureMirroring}},
                                                          RigidBodySystem{<:BoundaryModelDummyParticles{PressureMirroring}}},
                                   neighbor, p_a)
    return p_a
end
