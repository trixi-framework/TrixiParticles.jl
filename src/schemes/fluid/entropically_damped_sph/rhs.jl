# Fluid-fluid and fluid-boundary interaction
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::EntropicallyDampedSPHSystem,
                   neighbor_system, semi)
    (; sound_speed, density_calculator, correction, nu_edac) = particle_system
    gradient_correction = correction_gradient(correction)

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

    h = initial_smoothing_length(particle_system)
    zero_distance_threshold = almostzero(h)
    zero_distance_mode = zero_distance_gradient_mode(particle_system, neighbor_system)

    search = get_neighborhood_search(particle_system, neighbor_system, semi)
    backend = semi.parallelization_backend
    @threaded semi for particle in each_integrated_particle(particle_system)
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)
        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)
        m_a = @inbounds hydrodynamic_mass(particle_system, particle)

        # Reduce all three equations locally before adding them to the shared RHS.
        init = (zero(v_a), zero(p_a), zero(rho_a))
        acceleration, dp,
        drho = @inbounds mapreduce_neighbor((x, y) -> map(+, x, y), system_coords,
                                            neighbor_coords, search, backend,
                                            particle;
                                            init) do a, neighbor, pos_diff, distance
            skip_zero_distance(zero_distance_mode, distance, zero_distance_threshold) &&
                return init
            grad_kernel,
            other_gradient = momentum_gradients(zero_distance_mode, particle_system,
                                                neighbor_system, pos_diff, distance,
                                                a, neighbor, zero_distance_threshold)
            rho_b = @inbounds current_density(v_neighbor_system, neighbor_system, neighbor)
            v_b = @inbounds current_velocity(v_neighbor_system, neighbor_system, neighbor)
            p_b = @inbounds neighbor_pressure(v_neighbor_system, neighbor_system, neighbor,
                                              p_a)
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
            dv_particle = @inbounds add_momentum_equation(zero(v_a), particle_system,
                                                          neighbor_system,
                                                          v_particle_system,
                                                          v_neighbor_system,
                                                          a, neighbor,
                                                          pos_diff, distance, grad_kernel,
                                                          sound_speed, m_a, m_b, p_a, p_b,
                                                          rho_a, rho_b, v_a, v_b,
                                                          other_gradient)

            dv_particle = @inbounds add_dv_shifting(dv_particle,
                                                    shifting_technique(particle_system),
                                                    particle_system, neighbor_system,
                                                    v_particle_system, v_neighbor_system,
                                                    a, neighbor, m_a, m_b, rho_a, rho_b,
                                                    v_a, v_b,
                                                    pos_diff, distance, grad_kernel,
                                                    gradient_correction)

            dp_pair = @inbounds edac_pressure_rate(particle_system, neighbor_system,
                                                   v_a - v_b,
                                                   grad_kernel, a, neighbor, pos_diff,
                                                   distance,
                                                   sound_speed, m_a, m_b, p_a, p_b, rho_a,
                                                   rho_b, nu_edac)
            drho_pair = @inbounds add_continuity_equation(zero(rho_a), density_calculator,
                                                          particle_system, neighbor_system,
                                                          a, neighbor,
                                                          pos_diff, distance, m_b, rho_a,
                                                          rho_b, v_a, v_b, grad_kernel)
            return dv_particle, dp_pair, drho_pair
        end
        for i in eachindex(acceleration)
            @inbounds dv[i, particle] += acceleration[i]
        end
        @inbounds dv[ndims(particle_system) + 1, particle] += dp
        @inbounds write_drho_particle!(dv, density_calculator, drho, particle)
    end

    return dv
end

@inline function pressure_evolution!(dv, particle_system, neighbor_system, v_diff,
                                     grad_kernel, particle, neighbor,
                                     pos_diff, distance, sound_speed, m_a, m_b,
                                     p_a, p_b, rho_a, rho_b, nu_edac)
    dv[ndims(particle_system) + 1,
       particle] += edac_pressure_rate(particle_system, neighbor_system,
                                       v_diff, grad_kernel, particle, neighbor,
                                       pos_diff, distance, sound_speed, m_a, m_b,
                                       p_a, p_b, rho_a, rho_b, nu_edac)
    return dv
end

@inline function edac_pressure_rate(particle_system, neighbor_system, v_diff, grad_kernel,
                                    particle, neighbor, pos_diff, distance, sound_speed,
                                    m_a, m_b,
                                    p_a, p_b, rho_a, rho_b, nu_edac)
    volume_a = m_a / rho_a
    volume_b = m_b / rho_b
    volume_term = (volume_a^2 + volume_b^2) / m_a

    # EDAC pressure evolution
    pressure_diff = p_a - p_b

    # This is basically the continuity equation times `sound_speed^2`
    artificial_eos = rho_a * sound_speed^2 * volume_b * dot(v_diff, grad_kernel)

    # The two dynamic diffusivities share ν_EDAC. Factor it out of their harmonic
    # mean so that switching off pressure diffusion gives zero rather than 0/0.
    smoothing_length_average = (smoothing_length(particle_system, particle) +
                                smoothing_length(neighbor_system, neighbor)) / 2
    tmp = (2 * nu_edac * rho_a * rho_b) /
          ((rho_a + rho_b) * (distance^2 + smoothing_length_average^2 / 100))

    # This formulation was introduced by Hu and Adams (2006). https://doi.org/10.1016/j.jcp.2005.09.001
    # They argued that the formulation is more flexible because of the possibility to formulate
    # different inter-particle averages or to assume different inter-particle distributions.
    # Ramachandran (2019) and Adami (2012) use this formulation also for the pressure acceleration.
    #
    # TODO: Is there a better formulation to discretize the Laplace operator?
    # Because when using this formulation for the pressure acceleration, it is not
    # energy conserving.
    # See issue: https://github.com/trixi-framework/TrixiParticles.jl/issues/394
    #
    # This is similar to density diffusion in WCSPH
    damping_term = volume_term * tmp * pressure_diff * dot(grad_kernel, pos_diff)

    transport = edac_pressure_transport(shifting_technique(particle_system),
                                        particle_system,
                                        particle, pressure_diff, volume_b, grad_kernel)
    return artificial_eos + damping_term + transport
end

@inline edac_pressure_transport(shifting, system, particle, dp, volume_b, grad) = zero(dp)

# Along the integrated Sun trajectory, D_(v+δv)p = D_v p + δv⋅∇p.
# dp is p_a - p_b, hence the minus sign in the difference gradient.
@inline function edac_pressure_transport(shifting::ParticleShiftingTechnique{true}, system,
                                         particle, dp, volume_b, grad)
    return -volume_b * dp * dot(delta_v(system, shifting, particle), grad)
end
