# Fluid-fluid and fluid-boundary interaction
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::EntropicallyDampedSPHSystem,
                   neighbor_system, semi)
    (; sound_speed, density_calculator, correction, nu_edac) = particle_system

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

    h = initial_smoothing_length(particle_system)
    zero_distance_threshold = almostzero(h)

    search = get_neighborhood_search(particle_system, neighbor_system, semi)
    backend = semi.parallelization_backend
    @threaded semi for particle in each_integrated_particle(particle_system)
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)
        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)
        m_a = @inbounds hydrodynamic_mass(particle_system, particle)

        # The former pair loop added each neighbor's rates directly to dv. Summing them
        # locally avoids repeated writes to the same particle. The final writes still
        # use += because other neighbor systems may already have contributed to dv.
        init = (zero(v_a), zero(p_a), zero(rho_a))
        acceleration, dp,
        drho = @inbounds mapreduce_neighbor((x, y) -> map(+, x, y), system_coords,
                                            neighbor_coords, search, backend,
                                            particle;
                                            init) do a, neighbor, pos_diff, distance
            skip_zero_distance(particle_system) && distance < zero_distance_threshold &&
                return init
            grad_kernel = smoothing_kernel_grad_unsafe(particle_system, pos_diff, distance,
                                                       a)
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
                                                          rho_a, rho_b, v_a, v_b)

            dv_particle = @inbounds add_dv_shifting(dv_particle,
                                                    shifting_technique(particle_system),
                                                    particle_system, neighbor_system,
                                                    v_particle_system, v_neighbor_system,
                                                    a, neighbor, m_a, m_b, rho_a, rho_b,
                                                    v_a, v_b,
                                                    pos_diff, distance, grad_kernel,
                                                    correction)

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
                                                   particle_system::EntropicallyDampedSPHSystem,
                                                   neighbor_system,
                                                   v_particle_system, v_neighbor_system,
                                                   particle, neighbor, pos_diff, distance,
                                                   grad_kernel, sound_speed, m_a, m_b,
                                                   p_a, p_b, rho_a, rho_b, v_a, v_b,
                                                   grad_kernel_neighbor=nothing)
    (; correction) = particle_system

    surface_tension_a = surface_tension_model(particle_system)
    surface_tension_b = surface_tension_model(neighbor_system)

    # This technique by Basa et al. 2017 (10.1002/fld.1927) aims to reduce numerical
    # errors due to large pressures by subtracting the average pressure of neighboring
    # particles.
    # It results in significant improvement for EDAC, especially with TVF,
    # but not for WCSPH, according to Ramachandran & Puri (2019), Section 3.2.
    # Note that the return value is zero when not using average pressure reduction.
    p_avg = average_pressure(particle_system, particle)

    dv_particle += pressure_acceleration(particle_system, neighbor_system,
                                         particle, neighbor,
                                         m_a, m_b, p_a - p_avg, p_b - p_avg, rho_a,
                                         rho_b, pos_diff, distance, grad_kernel,
                                         correction, grad_kernel_neighbor)

    dv_particle = add_dv_viscosity(dv_particle, particle_system, neighbor_system,
                                   v_particle_system, v_neighbor_system,
                                   particle, neighbor, pos_diff, distance,
                                   sound_speed, m_a, m_b, rho_a, rho_b,
                                   v_a, v_b, grad_kernel)

    dv_particle = add_dv_surface_tension(dv_particle, surface_tension_a, surface_tension_b,
                                         particle_system, neighbor_system,
                                         particle, neighbor, pos_diff, distance,
                                         rho_a, rho_b, grad_kernel, 1)

    dv_particle = add_dv_adhesion(dv_particle, surface_tension_a,
                                  particle_system, neighbor_system,
                                  particle, neighbor, pos_diff, distance)

    return dv_particle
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
    # Ramachandran & Puri (2019), Eq. (7), use V_a = 1/Σ_b W_ab in the damping term.
    # Use m_a/ρ_a so its volume is consistent with the system's density calculator.
    # The two agree for equal masses and uncorrected summation density: ρ_a = m_a Σ_b W_ab.
    volume_a = m_a / rho_a
    volume_b = m_b / rho_b
    volume_term = (volume_a^2 + volume_b^2) / m_a

    pressure_diff = p_a - p_b

    # Standard EDAC (Ramachandran & Puri, Eqs. (2), (10)) evolves the material rate
    # D_v p = -ρ c² div(v) + ν_EDAC ∇²p. Keep v_diff = v_a - v_b here: using v + δv
    # for compression would introduce -ρ c² div(δv) even in a fluid at rest.
    artificial_eos = rho_a * sound_speed^2 * volume_b * dot(v_diff, grad_kernel)

    # The original harmonic mean is η̃ = 2η_aη_b/(η_a + η_b), η_i = ρ_i ν_EDAC (Eq. (9)).
    # Both sides of this pair use the same ν_EDAC, so η̃ = 2ν_EDAC ρ_aρ_b/(ρ_a + ρ_b).
    # For positive densities this has the same value when ν_EDAC > 0 and gives the
    # continuous limit zero at alpha=0, where evaluating the original mean gives 0/0.
    smoothing_length_average = (smoothing_length(particle_system, particle) +
                                smoothing_length(neighbor_system, neighbor)) / 2
    tmp = (2 * nu_edac * rho_a * rho_b) /
          ((rho_a + rho_b) * (distance^2 + smoothing_length_average^2 / 100))

    # Eq. (10) uses the Hu–Adams volume weighting (doi:10.1016/j.jcp.2005.09.001).
    # With a decreasing radial kernel, ∇_a W_ab ⋅ (r_a - r_b) ≤ 0, so a lower-pressure
    # neighbor reduces p_a. This sign check assumes an uncorrected radial gradient.
    # For the conservation properties of the related pressure force, see
    # https://github.com/trixi-framework/TrixiParticles.jl/issues/394.
    damping_term = volume_term * tmp * pressure_diff * dot(grad_kernel, pos_diff)

    transport = edac_pressure_transport(shifting_technique(particle_system),
                                        particle_system,
                                        particle, pressure_diff, volume_b, grad_kernel)
    return artificial_eos + damping_term + transport
end

# No shift, a position-only Sun callback, and Adami TVF retain the baseline pressure RHS.
@inline edac_pressure_transport(shifting, system, particle, dp, volume_b, grad) = zero(dp)

# The original pressure update was `artificial_eos + damping_term`, a rate along v.
# With integrated Sun shifting the sampled value is p(r_a(t), t), with dr_a/dt = v_a + δv_a.
# Thus D_(v+δv)p = D_v p + δv_a ⋅ ∇p (cf. Adepu & Ramachandran, Sec. 3.1).
# The difference gradient uses p_b - p_a, whereas dp is p_a - p_b. The minus sign makes
# the sampled pressure rise for a shift up the gradient; a constant pressure cancels pairwise.
@inline function edac_pressure_transport(shifting::ParticleShiftingTechnique{true}, system,
                                         particle, dp, volume_b, grad)
    return -volume_b * dp * dot(delta_v(system, shifting, particle), grad)
end
