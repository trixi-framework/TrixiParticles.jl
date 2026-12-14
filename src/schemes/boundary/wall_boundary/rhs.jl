# Interaction of boundary with other systems
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::Union{AbstractBoundarySystem, OpenBoundarySystem},
                   neighbor_system, semi)
    # TODO Solids and moving boundaries should be considered in the continuity equation
    return dv
end

# For dummy particles with `ContinuityDensity`, solve the continuity equation
function interact!(dv, v_particle_system, u_particle_system,
                   v_neighbor_system, u_neighbor_system,
                   particle_system::WallBoundarySystem{<:BoundaryModelDummyParticles{ContinuityDensity}},
                   neighbor_system::Union{AbstractFluidSystem,
                                          OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                   semi)
    (; boundary_model) = particle_system

    system_coords = current_coordinates(u_particle_system, particle_system)
    neighbor_coords = current_coordinates(u_neighbor_system, neighbor_system)

    h = initial_smoothing_length(particle_system)

    # Loop over all pairs of particles and neighbors within the kernel cutoff.
    foreach_point_neighbor(particle_system, neighbor_system, system_coords, neighbor_coords,
                           semi) do particle, neighbor, pos_diff, distance
        # Skip neighbors with (almost) the same position because the kernel gradient
        # is zero, but computing it would divide by zero (see `almostzero`).
        # Note that `return` only exits the closure, i.e., skips the current neighbor.
        skip_zero_distance(particle_system) && distance < almostzero(h) && return

        # Now that we know that `distance` is not zero, we can safely call the unsafe
        # version of the kernel gradient to avoid redundant zero checks.
        grad_kernel = smoothing_kernel_grad_unsafe(particle_system, pos_diff,
                                                   distance, particle)

        m_b = hydrodynamic_mass(neighbor_system, neighbor)

        rho_a = current_density(v_particle_system, particle_system, particle)
        rho_b = current_density(v_neighbor_system, neighbor_system, neighbor)

        v_a = current_velocity(v_particle_system, particle_system, particle)
        v_b = current_velocity(v_neighbor_system, neighbor_system, neighbor)

        drho_particle = add_continuity_equation(zero(rho_a),
                                                density_calculator(neighbor_system),
                                                m_b, rho_a, rho_b, v_a, v_b,
                                                grad_kernel, particle)

        dv[end, particle] += drho_particle
    end

    return dv
end

# This is the derivative of the density summation, which is compatible with the
# `SummationDensity` pressure acceleration.
# Energy preservation tests will fail with the other formulation.
@propagate_inbounds function add_continuity_equation(drho_particle,
                                                     ::SummationDensity,
                                                     m_b, rho_a, rho_b, v_a, v_b,
                                                     grad_kernel, particle)
    return drho_particle + m_b * dot(v_a - v_b, grad_kernel)
end

# This is identical to the continuity equation of the fluid
@propagate_inbounds function add_continuity_equation(drho_particle,
                                                     ::ContinuityDensity,
                                                     m_b, rho_a, rho_b, v_a, v_b,
                                                     grad_kernel, particle)
    return drho_particle + rho_a / rho_b * m_b * dot(v_a - v_b, grad_kernel)
end

@propagate_inbounds function sun_velocity_difference(v,
                                                     wall::Union{WallBoundarySystem,
                                                                 TotalLagrangianSPHSystem,
                                                                 RigidBodySystem},
                                                     neighbor, v_a, v_b)
    model = wall.boundary_model
    # These dummy models extrapolate a no-slip ghost velocity from the fluid. A solid's
    # own velocity is not a sample of the fluid field, particularly at a free-slip wall.
    if model isa BoundaryModelDummyParticles && !isnothing(model.viscosity) &&
       model.density_calculator isa Union{PressureMirroring, AdamiPressureExtrapolation,
             BernoulliPressureExtrapolation} &&
       model.cache.volume[neighbor] > eps()
        return viscous_velocity(v, wall, neighbor, v_b) - v_a
    end
    return zero(v_a)
end
