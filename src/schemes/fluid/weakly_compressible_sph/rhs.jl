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

    sound_speed = system_sound_speed(particle_system)

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_system_coords = current_coordinates(u_neighbor_system, neighbor_system)
    neighborhood_search = get_neighborhood_search(particle_system, neighbor_system, semi)
    backend = semi.parallelization_backend

    h = initial_smoothing_length(particle_system)

    @threaded semi for particle in eachparticle
        # We are looping over the particles of `particle_system`, so it is guaranteed
        # that `particle` is in bounds of `particle_system`.
        m_a = @inbounds hydrodynamic_mass(particle_system, particle)
        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)

        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)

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
         drho_particle_) = @inbounds mapreduce_symmetric_neighbor(dv_drho_sum,
                                                                  particle_system,
                                                                  neighbor_system,
                                                                  system_coords,
                                                                  neighbor_system_coords,
                                                                  neighborhood_search,
                                                                  backend, particle;
                                                                  init) do particle,
                                                                           neighbor,
                                                                           pos_diff,
                                                                           distance
            # Skip neighbors with (almost) the same position because the kernel gradient
            # is zero, but computing it would divide by zero (see `almostzero`).
            # Note that `return` only exits the closure, i.e., skips the current neighbor.
            if skip_zero_distance(particle_system) && distance < almostzero(h)
                return init
            end

            grad_kernel = symmetric_kernel_grad(particle_system, neighbor_system,
                                                pos_diff, distance, particle, neighbor)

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
                                                          rho_a, rho_b, v_a, v_b)

            # Extra terms in the momentum equation when using a shifting technique.
            # These are not included in `add_momentum_equation` because they must not be
            # applied to structures (see `interact_structure_fluid!`).
            dv_particle = @inbounds add_dv_shifting(dv_particle,
                                                    shifting_technique(particle_system),
                                                    particle_system, neighbor_system,
                                                    v_particle_system, v_neighbor_system,
                                                    particle, neighbor, m_a, m_b, rho_a,
                                                    rho_b, v_a, v_b, pos_diff, distance,
                                                    grad_kernel, correction)

            drho_particle = zero(rho_a)

            # Propagate `@inbounds` to the continuity equation, which accesses particle data
            drho_particle = @inbounds add_continuity_equation(drho_particle,
                                                              density_calculator,
                                                              particle_system,
                                                              neighbor_system,
                                                              particle, neighbor,
                                                              pos_diff, distance,
                                                              m_b, rho_a, rho_b, v_a, v_b,
                                                              grad_kernel)

            return dv_particle, drho_particle
        end

        for i in eachindex(dv_particle_)
            @inbounds dv[i, particle] += dv_particle_[i]
        end
        @inbounds write_drho_particle!(dv, density_calculator, drho_particle_, particle)
    end

    return dv
end

# Add the acceleration of `particle` due to `neighbor` to `dv_particle`.
# `particle` must be in `particle_system` and `neighbor` must be in `neighbor_system`.
# This includes pressure, viscosity, surface tension and adhesion, but not the extra terms
# from shifting techniques (see `interact_structure_fluid!`).
# Note that this function is also used for the structure-fluid interaction to compute
# the exact opposite pair force. When adding new terms here, make sure that they are
# also valid for structure neighbors.
# `grad_kernel_neighbor` is the kernel gradient of the neighbor for the asymmetric pressure
# acceleration if it has already been computed, or `nothing` (see `pressure_acceleration`).
@propagate_inbounds function add_momentum_equation(dv_particle,
                                                   particle_system::WeaklyCompressibleSPHSystem,
                                                   neighbor_system,
                                                   v_particle_system, v_neighbor_system,
                                                   particle, neighbor, pos_diff, distance,
                                                   grad_kernel, sound_speed, m_a, m_b,
                                                   p_a, p_b, rho_a, rho_b, v_a, v_b,
                                                   grad_kernel_neighbor=nothing)
    (; correction) = particle_system

    surface_tension_a = surface_tension_model(particle_system)
    surface_tension_b = surface_tension_model(neighbor_system)

    # Determine correction factors.
    # This can usually be ignored, as these are all 1 when no correction is used.
    (viscosity_correction, pressure_correction,
     surface_tension_correction) = free_surface_correction(correction, particle_system,
                                                           rho_a, rho_b)

    # For `ContinuityDensity` without correction, this is equivalent to
    # dv_pressure = -m_b * (p_a + p_b) / (rho_a * rho_b) * grad_kernel.
    dv_pressure = pressure_acceleration(particle_system, neighbor_system,
                                        particle, neighbor,
                                        m_a, m_b, p_a, p_b, rho_a, rho_b, pos_diff,
                                        distance, grad_kernel, correction,
                                        grad_kernel_neighbor)
    dv_particle += dv_pressure * pressure_correction

    dv_particle = add_dv_viscosity(dv_particle, particle_system, neighbor_system,
                                   v_particle_system, v_neighbor_system,
                                   particle, neighbor, pos_diff, distance,
                                   sound_speed, m_a, m_b, rho_a, rho_b,
                                   v_a, v_b, grad_kernel, viscosity_correction)

    dv_particle = add_dv_surface_tension(dv_particle, surface_tension_a, surface_tension_b,
                                         particle_system, neighbor_system,
                                         particle, neighbor, pos_diff, distance,
                                         rho_a, rho_b, grad_kernel,
                                         surface_tension_correction)

    dv_particle = add_dv_adhesion(dv_particle, surface_tension_a,
                                  particle_system, neighbor_system,
                                  particle, neighbor, pos_diff, distance)

    return dv_particle
end

@propagate_inbounds function neighbor_pressure(v_neighbor_system, neighbor_system,
                                               neighbor, p_a)
    return current_pressure(v_neighbor_system, neighbor_system, neighbor)
end

@inline function neighbor_pressure(v_neighbor_system,
                                   neighbor_system::Union{WallBoundarySystem{<:BoundaryModelDummyParticles{PressureMirroring}},
                                                          TotalLagrangianSPHSystem{<:BoundaryModelDummyParticles{PressureMirroring}},
                                                          RigidBodySystem{<:BoundaryModelDummyParticles{PressureMirroring}}},
                                   neighbor, p_a)
    return p_a
end
