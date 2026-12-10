# Add the acceleration of `particle` due to `neighbor` to `dv_particle`.
# `particle` must be in `particle_system` and `neighbor` must be in `neighbor_system`.
# This includes pressure, viscosity, surface tension and adhesion, but not the extra terms
# from shifting techniques (see `interact_structure_fluid!`).
# Note that this function is also used for the structure-fluid interaction to compute
# the exact opposite pair force. When adding new terms here, make sure that they are
# also valid for structure neighbors.
# `grad_kernel_neighbor` reuses the boundary gradient computed in structure-fluid pairs.
@propagate_inbounds function add_momentum_equation(dv_particle,
                                                   particle_system::Union{WeaklyCompressibleSPHSystem,
                                                                          EntropicallyDampedSPHSystem,
                                                                          ImplicitIncompressibleSPHSystem},
                                                   neighbor_system,
                                                   v_particle_system, v_neighbor_system,
                                                   particle, neighbor, pos_diff, distance,
                                                   grad_kernel, sound_speed, m_a, m_b,
                                                   p_a, p_b, rho_a, rho_b, v_a, v_b,
                                                   grad_kernel_neighbor=nothing)
    correction = system_correction(particle_system)
    surface_tension_a = surface_tension_model(particle_system)
    surface_tension_b = surface_tension_model(neighbor_system)

    # This technique by Basa et al. 2017 (10.1002/fld.1927) aims to reduce numerical
    # errors due to large pressures by subtracting the average pressure of neighboring
    # particles.
    # It results in significant improvement for EDAC, especially with TVF,
    # but not for WCSPH, according to Ramachandran & Puri (2019), Section 3.2.
    # Note that the return value is zero when not using average pressure reduction.
    p_avg = pair_pressure_offset(particle_system, neighbor_system, particle, neighbor)

    # WCSPH and EDAC use their force correction; IISPH keeps unit factors.
    viscosity_correction, pressure_correction,
    surface_tension_correction = interaction_force_correction(particle_system, rho_a, rho_b)

    # For `ContinuityDensity` without correction or average pressure reduction,
    # this is equivalent to -m_b * (p_a + p_b) / (rho_a * rho_b) * grad_kernel.
    dv_pressure = pressure_acceleration(particle_system, neighbor_system,
                                        particle, neighbor, m_a, m_b,
                                        p_a - p_avg, p_b - p_avg, rho_a, rho_b,
                                        pos_diff, distance, grad_kernel, correction,
                                        grad_kernel_neighbor)
    dv_particle += dv_pressure * pressure_correction

    dv_particle = add_dv_viscosity(dv_particle, particle_system, neighbor_system,
                                   v_particle_system, v_neighbor_system,
                                   particle, neighbor, pos_diff, distance, sound_speed,
                                   m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel,
                                   viscosity_correction)

    dv_particle = add_dv_surface_tension(dv_particle, surface_tension_a, surface_tension_b,
                                         particle_system, neighbor_system, particle,
                                         neighbor,
                                         pos_diff, distance, rho_a, rho_b, grad_kernel,
                                         surface_tension_correction)
    dv_particle = add_dv_adhesion(dv_particle, surface_tension_a,
                                  particle_system, neighbor_system, particle, neighbor,
                                  pos_diff, distance)

    return dv_particle
end

@inline function momentum_gradients(mode, system, neighbor_system, d, r, a, b, threshold)
    return local_smoothing_kernel_grad_unsafe(mode, system, d, r, a, threshold), nothing
end

@inline function momentum_gradients(mode, system::AbstractFluidSystem,
                                    neighbor_system::AbstractFluidSystem, d, r, a, b,
                                    threshold)
    corr = system_correction(system)
    h = smoothing_length(system, a)
    kernel = system_smoothing_kernel(system)
    if corr isa Union{GradientCorrection, MixedKernelGradientCorrection} &&
       typeof(corr) === typeof(system_correction(neighbor_system)) &&
       kernel === system_smoothing_kernel(neighbor_system) &&
       h == smoothing_length(neighbor_system, b) &&
       r < compact_support(kernel, h)
        # ∇_b W = -∇_a W for the shared *radial* kernel, not for the
        # corrected gradients. Apply each endpoint's own correction to it.
        g = r < almostzero(h) ? zero(d) : kernel_grad_unsafe(kernel, d, r, h)
        if corr isa MixedKernelGradientCorrection
            w = kernel_unsafe(kernel, r, h)
            ga = (g - w * dw_gamma(system, a)) / kernel_correction_coefficient(system, a)
            gb = (-g - w * dw_gamma(neighbor_system, b)) /
                 kernel_correction_coefficient(neighbor_system, b)
        else
            ga, gb = g, -g
        end
        return correction_matrix(system, a) * ga, correction_matrix(neighbor_system, b) *
                                                  gb
    end
    return local_smoothing_kernel_grad_unsafe(mode, system, d, r, a, threshold), nothing
end

@inline function average_pressure(system::Union{WeaklyCompressibleSPHSystem,
                                                ImplicitIncompressibleSPHSystem}, particle)
    return zero(eltype(system))
end

@inline function interaction_force_correction(system::ImplicitIncompressibleSPHSystem,
                                              rho_a, rho_b)
    return 1, 1, 1
end

@inline function interaction_force_correction(system::Union{WeaklyCompressibleSPHSystem,
                                                            EntropicallyDampedSPHSystem},
                                              rho_a, rho_b)
    return free_surface_correction(correction_force(system.correction), system, rho_a,
                                   rho_b)
end
