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
    wall_slip = planar_slip(semi)
    pair_viscosity = !uses_quadratic_viscosity(wall_slip)
    slip = scalar_stencil(wall_slip)
    image_search = reflected_search(slip, semi, search)
    # Loop over all pairs of particles and neighbors within the kernel cutoff.
    # `each_integrated_particle` supplies valid target indices; `mapreduce_neighbor`
    # supplies valid neighbor indices. Both may be used with `@inbounds` below.
    @threaded semi for particle in each_integrated_particle(particle_system)
        rho_a = @inbounds current_density(v_particle_system, particle_system, particle)
        v_a = @inbounds current_velocity(v_particle_system, particle_system, particle)
        p_a = @inbounds current_pressure(v_particle_system, particle_system, particle)
        m_a = @inbounds hydrodynamic_mass(particle_system, particle)
        terms = reflected_terms(slip, system_coords, particle, particle_system)

        # The former pair loop added each neighbor's rates directly to dv. Summing them
        # locally avoids repeated writes to the same particle. The final writes still
        # use += because other neighbor systems may already have contributed to dv.
        init = (zero(v_a), zero(p_a), zero(rho_a))
        acceleration, dp,
        drho = @inbounds mapreduce_neighbor((x, y) -> map(+, x, y), system_coords,
                                            neighbor_coords, search, backend,
                                            particle;
                                            init) do a, neighbor, pos_diff, distance
            # Returning `init` skips this neighbor in all three sums.
            skip_zero_distance(zero_distance_mode, distance, zero_distance_threshold) &&
                return init
            grad_kernel,
            other_gradient = momentum_gradients(zero_distance_mode, particle_system,
                                                neighbor_system, pos_diff, distance,
                                                a, neighbor, zero_distance_threshold)
            rho_b = @inbounds current_density(v_neighbor_system, neighbor_system, neighbor)
            v_b = @inbounds current_velocity(v_neighbor_system, neighbor_system, neighbor)
            # PressureMirroring supplies p_a as the neighbor pressure, so this wall pair
            # contributes no pressure difference to EDAC diffusion or Sun pressure transport.
            p_b = @inbounds neighbor_pressure(v_neighbor_system, neighbor_system, neighbor,
                                              p_a)
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)

            # Propagate `@inbounds` to the momentum equation, which accesses particle data.
            dv_particle = @inbounds add_momentum_equation(zero(v_a), particle_system,
                                                          neighbor_system,
                                                          v_particle_system,
                                                          v_neighbor_system,
                                                          a, neighbor,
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
                                                    a, neighbor, m_a, m_b, rho_a, rho_b,
                                                    v_a, v_b,
                                                    pos_diff, distance, grad_kernel,
                                                    gradient_correction)

            # Suppress the selected physical terms on this stencil. Keep Sun
            # transport independent of the two compression switches.
            pressure_difference_velocity = terms.edac ? zero(v_a) : v_a - v_b
            pair_diffusivity = terms.diffusion ? zero(nu_edac) : nu_edac
            dp_pair = @inbounds edac_pressure_rate(particle_system, neighbor_system,
                                                   pressure_difference_velocity,
                                                   grad_kernel, a, neighbor, pos_diff,
                                                   distance,
                                                   sound_speed, m_a, m_b, p_a, p_b, rho_a,
                                                   rho_b, pair_diffusivity)
            # TODO: For variable smoothing lengths, use the neighbor's smoothing length
            # in the continuity gradient; `grad_kernel` here is evaluated for particle a.
            # Propagate `@inbounds` to the continuity equation, which accesses particle data.
            drho_pair = @inbounds add_continuity_equation(zero(rho_a), density_calculator,
                                                          particle_system, neighbor_system,
                                                          a, neighbor,
                                                          pos_diff, distance, m_b, rho_a,
                                                          rho_b, v_a,
                                                          terms.continuity ? v_a : v_b,
                                                          grad_kernel)
            return dv_particle, dp_pair, drho_pair
        end
        for i in eachindex(acceleration)
            @inbounds dv[i, particle] += acceleration[i]
        end
        # Pressure is stored in `v` right after the velocity.
        # Only `ContinuityDensity` has an additional density row to update.
        @inbounds dv[ndims(particle_system) + 1, particle] += dp
        @inbounds write_drho_particle!(dv, density_calculator, drho, particle)
        if terms.active && particle_system === neighbor_system
            add_planar_rates!(dv, v_particle_system, system_coords, particle_system,
                              image_search, backend, particle, slip)
        end
    end

    return add_reflected_viscosity!(dv, v_particle_system, u_particle_system,
                                    particle_system,
                                    neighbor_system, semi,
                                    each_integrated_particle(particle_system))
end

@inline function pressure_evolution!(dv, particle_system, neighbor_system, v_diff,
                                     grad_kernel, particle, neighbor,
                                     pos_diff, distance, sound_speed, m_a, m_b,
                                     p_a, p_b, rho_a, rho_b, nu_edac)
    # The dynamical-pressure boundary loop accumulates the same rate one pair at a time.
    dv[ndims(particle_system) + 1,
       particle] += edac_pressure_rate(particle_system, neighbor_system,
                                       v_diff, grad_kernel, particle, neighbor,
                                       pos_diff, distance, sound_speed, m_a, m_b,
                                       p_a, p_b, rho_a, rho_b, nu_edac)
    return dv
end

# EDAC pressure evolution: return one pair's contribution to dp_a/dt. The fluid loop
# reduces these rates per particle; `pressure_evolution!` adds one directly for a buffer.
@propagate_inbounds function edac_pressure_rate(particle_system, neighbor_system, v_diff,
                                                grad_kernel,
                                                particle, neighbor, pos_diff, distance,
                                                sound_speed,
                                                m_a, m_b,
                                                p_a, p_b, rho_a, rho_b, nu_edac)
    volume_b = m_b / rho_b
    pressure_diff = p_a - p_b

    # Standard EDAC (Ramachandran & Puri, 2019, Eqs. (2), (10)) evolves the material rate
    # D_v p = -ρ c² div(v) + ν_EDAC ∇²p. The acoustic term is the physical-velocity
    # continuity contribution times c². Keep v_diff = v_a - v_b here: using v + δv
    # for compression would introduce -ρ c² div(δv) even in a fluid at rest.
    # Scale the pair rate by c twice rather than forming ρ_a c², which can overflow.
    compression = (rho_a * volume_b) * dot(v_diff, grad_kernel)
    transport = edac_pressure_transport(shifting_technique(particle_system),
                                        particle_system, particle, pressure_diff,
                                        volume_b, grad_kernel)
    rate = sound_speed * (sound_speed * compression) + transport
    # At alpha=0 the original harmonic mean of η_a and η_b is 0/0. Its continuous
    # limit is zero: only diffusion is disabled, not compression or shift transport.
    iszero(nu_edac) && return rate

    h = (smoothing_length(particle_system, particle) +
         smoothing_length(neighbor_system, neighbor)) / 2
    diffusion = edac_diffusion_rate(h, nu_edac, m_a, volume_b, rho_a, rho_b,
                                    pressure_diff, pos_diff, distance, grad_kernel)
    return rate + diffusion
end

@inline function edac_diffusion_rate(smoothing_length_average, nu_edac, m_a, volume_b,
                                     rho_a, rho_b, pressure_diff, pos_diff, distance,
                                     grad_kernel)
    # The original harmonic mean is η̃ = 2η_aη_b/(η_a + η_b), η_i = ρ_i ν_EDAC (Eq. (9)).
    # Both sides use the target system's ν_EDAC, so η̃ = 2ν_EDAC ρ_aρ_b/(ρ_a + ρ_b).
    # Scale the mean before multiplying: neither ρ_a ρ_b nor ρ_a + ρ_b need fit.
    rho_min, rho_max = minmax(rho_a, rho_b)
    eta_tilde = nu_edac * (rho_min / ((1 + rho_min / rho_max) / 2))

    # Ramachandran & Puri (2019), Eq. (7), use V_a = 1/Σ_b W_ab in the damping term.
    # Use m_a/ρ_a so its volume is consistent with the system's density calculator.
    # The two agree for equal masses and uncorrected summation density: ρ_a = m_a Σ_b W_ab.
    volume_a = m_a / rho_a
    volume_term = (volume_a^2 + volume_b^2) / m_a
    # Eq. (10) uses the volume weighting introduced by Hu and Adams (2006):
    # https://doi.org/10.1016/j.jcp.2005.09.001
    # They argued that the formulation is more flexible because of the possibility to formulate
    # different inter-particle averages or to assume different inter-particle distributions.
    # Ramachandran & Puri (2019) and Adami et al. (2012) also use it for pressure acceleration.
    #
    # Keep Eq. (10) for scalar EDAC damping: the radial stencil smooths pressure extrema
    # in one neighbor pass. At equal mass and density, volume_term * eta_tilde = 2ν_EDAC V_b,
    # the prefactor of the regularized Brookshaw Laplacian. On irregular stencils this
    # does not guarantee exact curvature; see "EDAC pressure diffusion stencil" in the docs.
    # The related `inter_particle_averaged_pressure` force does not in general conserve
    # total energy. For the discussion of alternative Laplacians, see
    # https://github.com/trixi-framework/TrixiParticles.jl/issues/394
    diffusion_weight = (volume_term * eta_tilde) /
                       (distance^2 + smoothing_length_average^2 / 100)
    # This is similar to density diffusion in WCSPH. For an uncorrected, decreasing radial
    # kernel, ∇_a W_ab ⋅ (r_a - r_b) ≤ 0, so a lower-pressure neighbor damps p_a.
    # A corrected gradient need not have this sign.
    return diffusion_weight * pressure_diff * dot(grad_kernel, pos_diff)
end

# No shift, a position-only Sun callback, and Adami TVF retain the baseline pressure RHS.
@inline edac_pressure_transport(shifting, system, particle, pressure_diff,
                                volume_b, grad) = zero(pressure_diff)

@propagate_inbounds function edac_pressure_transport(shifting::ParticleShiftingTechnique{true},
                                                     system, particle,
                                                     pressure_diff, volume_b, grad)
    # With integrated Sun shifting the sampled value is p(r_a(t), t), with dr_a/dt = v_a + δv_a.
    # Thus D_(v+δv)p = D_v p + δv_a ⋅ ∇p (cf. Adepu & Ramachandran, Sec. 3.1).
    # The difference gradient uses p_b - p_a, whereas pressure_diff = p_a - p_b. The minus
    # sign makes the transport contribution positive for a shift up the discrete pressure
    # gradient. A constant pressure cancels pairwise.
    return -volume_b * pressure_diff * dot(delta_v(system, shifting, particle), grad)
end
