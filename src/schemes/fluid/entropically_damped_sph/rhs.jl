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
    # Loop over all pairs of particles and neighbors within the kernel cutoff.
    # `each_integrated_particle` supplies valid target indices; `mapreduce_neighbor`
    # supplies valid neighbor indices. Both may be used with `@inbounds` below.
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
            # The radial gradient is zero at coincidence. Treat distances below `almostzero(h)`
            # as zero to avoid dividing by r. KernelCorrection and MixedKernelGradientCorrection
            # can have a nonzero self-gradient, so they keep the pair and handle it internally.
            # Note that `return` only exits the closure, i.e., skips the current neighbor.
            # Returning `init` contributes zero to each of the three sums.
            skip_zero_distance(particle_system) && distance < zero_distance_threshold &&
                return init
            # The search and the guard above let us use the unsafe kernel gradient
            # without repeating the cutoff and zero-distance checks for each pair.
            grad_kernel = smoothing_kernel_grad_unsafe(particle_system, pos_diff, distance,
                                                       a)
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
                                                          rho_a, rho_b, v_a, v_b)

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
                                                    correction)

            dp_pair = @inbounds edac_pressure_rate(particle_system, neighbor_system,
                                                   v_a - v_b,
                                                   grad_kernel, a, neighbor, pos_diff,
                                                   distance,
                                                   sound_speed, m_a, m_b, p_a, p_b, rho_a,
                                                   rho_b, nu_edac)
            # TODO: For variable smoothing lengths, use the neighbor's smoothing length
            # in the continuity gradient; `grad_kernel` here is evaluated for particle a.
            # Propagate `@inbounds` to the continuity equation, which accesses particle data.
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
        # Pressure is stored in `v` right after the velocity.
        # Only `ContinuityDensity` has an additional density row to update.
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

    # Basa et al. (2009, doi:10.1002/fld.1927) subtract a local mean to reduce pressure
    # gradient errors at large pressures. In Eq. (17) of Ramachandran & Puri (2019),
    # both p_a and p_b use particle a's mean. This changes only the pressure force;
    # `edac_pressure_rate` still receives the original pressures.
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
    smoothing_length_average = (smoothing_length(particle_system, particle) +
                                smoothing_length(neighbor_system, neighbor)) / 2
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
    return rate + diffusion_weight * pressure_diff * dot(grad_kernel, pos_diff)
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
