module ProjectedSunStudy

# Validation control for experiments with the raw summation-density derivative.
# No projection is installed unless a runner explicitly selects this shifting type.
import TrixiParticles as TP
using LinearAlgebra: dot
using TrixiParticles: PointNeighbors, @threaded, @trixi_timeit, timer, set_zero!,
                      extract_svector,
                      current_coordinates, foreach_system_wrapped,
                      has_hydrodynamic_interaction,
                      foreach_point_neighbor, each_integrated_particle, smoothing_length,
                      almostzero, kernel_grad, system_smoothing_kernel, hydrodynamic_mass

struct ProjectedSun{S <: TP.ParticleShiftingTechnique{true, true}} <:
       TP.AbstractShiftingTechnique
    sun        :: S
    iterations :: Int
end

function projected_sun(sun::TP.ParticleShiftingTechnique{true, true}, iterations)
    iterations isa Integer && iterations >= 0 ||
        throw(ArgumentError("projection iterations must be a nonnegative integer"))
    return iszero(iterations) ? sun : ProjectedSun(sun, Int(iterations))
end

function TP.create_cache_shifting(ic, shifting::ProjectedSun)
    (; delta_v) = TP.create_cache_shifting(ic, shifting.sun)
    n = size(delta_v, 2)
    work() = similar(delta_v, n)
    shifting_projection = (; residual=work(), direction=work(), product=work(),
                           preconditioned=work(), diagonal=work(),
                           correction=similar(delta_v))
    return (; delta_v, shifting_projection)
end

function TP.update_shifting!(system, shifting::ProjectedSun, v, u, v_ode, u_ode, semi)
    TP.update_shifting!(system, shifting.sun, v, u, v_ode, u_ode, semi)
    if TP.density_calculator(system) isa TP.SummationDensity
        project!(system, shifting.iterations, u, v_ode, u_ode, semi)
    end
    return system
end

# The projected velocity advects the particles and enters the same Sun momentum,
# density and EDAC pressure terms as in the unprojected control.
Base.@propagate_inbounds function TP.add_dv_shifting(dv, shifting::ProjectedSun, system,
                                                     neighbor, v, vn, a, b, ma, mb, ra, rb,
                                                     va, vb, d, r, grad, correction)
    return TP.add_dv_shifting(dv, shifting.sun, system, neighbor, v, vn, a, b, ma, mb,
                              ra, rb, va, vb, d, r, grad, correction)
end

Base.@propagate_inbounds function TP.continuity_equation_shifting_term(vdiff,
                                                                       shifting::ProjectedSun,
                                                                       system, neighbor, a,
                                                                       b, ra, rb)
    return TP.continuity_equation_shifting_term(vdiff, shifting.sun, system, neighbor, a, b,
                                                ra, rb)
end

@inline function TP.edac_pressure_transport(shifting::ProjectedSun, system, a, dp, volume,
                                            grad)
    return TP.edac_pressure_transport(shifting.sun, system, a, dp, volume, grad)
end

# Remove the part of the Sun shift that changes the raw sum: delta_v -= M⁻¹ Rᵀ λ.
# The runner can also apply this to frozen states at a different iteration count.
function project!(system, iterations, u, v_ode, u_ode, semi)
    (; delta_v, shifting_projection) = system.cache
    (; residual, direction, product, preconditioned, diagonal,
     correction) = shifting_projection

    @trixi_timeit timer() "density-neutral shifting" begin
        # `residual` = R(δv) and the diagonal of R M⁻¹ Rᵀ in one neighbor loop
        summation_density_rate_and_diagonal!(residual, diagonal, correction, delta_v,
                                             system, u, v_ode, u_ode, semi)

        # Jacobi-preconditioned conjugate gradients for R M⁻¹ Rᵀ λ = R(δv).
        # The correction M⁻¹ Rᵀ λ is accumulated in δv, so λ itself is not needed.
        precondition!(preconditioned, residual, diagonal)
        copyto!(direction, preconditioned)
        rz = dot(residual, preconditioned)
        for _ in 1:iterations
            rz > 0 || break
            summation_density_rate_adjoint!(correction, direction, system, u, v_ode, u_ode,
                                            semi)
            summation_density_rate!(product, correction, system, u, v_ode, u_ode, semi)
            curvature = dot(direction, product)
            curvature > 0 || break
            alpha = rz / curvature
            delta_v .-= alpha .* correction
            residual .-= alpha .* product
            precondition!(preconditioned, residual, diagonal)
            rz_next = dot(residual, preconditioned)
            direction .= preconditioned .+ (rz_next / rz) .* direction
            rz = rz_next
        end
    end

    return system
end

function precondition!(preconditioned, residual, diagonal)
    preconditioned .= ifelse.(diagonal .> 0, residual ./ diagonal, zero(eltype(residual)))
    return preconditioned
end

# Loop over all pairs contributing to the summed density of `system` with the plain
# kernel gradient ∇_a W_ab. `f(a, b, same_system, m_b, grad)` must only write to index `a`.
@inline function foreach_summation_density_pair(f::F, system, u, v_ode, u_ode,
                                                semi) where {F}
    system_coords = current_coordinates(u, system)

    foreach_system_wrapped(semi, v_ode,
                           u_ode) do neighbor_system, v_neighbor, u_neighbor
        has_hydrodynamic_interaction(system, neighbor_system, semi) || return

        neighbor_coords = current_coordinates(u_neighbor, neighbor_system)
        same_system = neighbor_system === system

        foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords,
                               semi;
                               points=each_integrated_particle(system)) do particle,
                                                                           neighbor,
                                                                           pos_diff,
                                                                           distance
            h = smoothing_length(system, particle)
            distance < almostzero(h) && return

            grad = kernel_grad(system_smoothing_kernel(system), pos_diff, distance, h)
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
            f(particle, neighbor, same_system, m_b, grad)
        end
    end

    return nothing
end

# R(u)_a = Σ_b m_b (u_a - u_b) ⋅ ∇_a W_ab, with u_b = 0 for particles of other systems
function summation_density_rate!(rate, field, system, u, v_ode, u_ode, semi)
    set_zero!(rate)

    foreach_summation_density_pair(system, u, v_ode,
                                   u_ode,
                                   semi) do particle, neighbor, same_system, m_b,
                                            grad
        field_a = @inbounds extract_svector(field, system, particle)
        field_b = same_system ? (@inbounds extract_svector(field, system, neighbor)) :
                  zero(field_a)
        @inbounds rate[particle] += m_b * dot(field_a - field_b, grad)
    end

    return rate
end

# (M⁻¹ Rᵀ λ)_a = Σ_b (λ_a m_b / m_a + λ_b) ∇_a W_ab, with λ_b = 0 for other systems
function summation_density_rate_adjoint!(correction, lambda, system, u, v_ode, u_ode, semi)
    set_zero!(correction)

    foreach_summation_density_pair(system, u, v_ode,
                                   u_ode,
                                   semi) do particle, neighbor, same_system, m_b,
                                            grad
        m_a = @inbounds hydrodynamic_mass(system, particle)
        lambda_b = same_system ? (@inbounds lambda[neighbor]) : zero(eltype(lambda))
        weight = (@inbounds lambda[particle]) * m_b / m_a + lambda_b
        for i in eachindex(grad)
            @inbounds correction[i, particle] += weight * grad[i]
        end
    end

    return correction
end

# R(u) as above, and the diagonal of R M⁻¹ Rᵀ, |g_a|² / m_a + Σ_b m_b |∇_a W_ab|²
# with g_a = Σ_b m_b ∇_a W_ab (stored in `work`).
function summation_density_rate_and_diagonal!(rate, diagonal, work, field, system, u,
                                              v_ode, u_ode, semi)
    set_zero!(rate)
    set_zero!(diagonal)
    set_zero!(work)

    foreach_summation_density_pair(system, u, v_ode,
                                   u_ode,
                                   semi) do particle, neighbor, same_system, m_b,
                                            grad
        field_a = @inbounds extract_svector(field, system, particle)
        field_b = same_system ? (@inbounds extract_svector(field, system, neighbor)) :
                  zero(field_a)
        @inbounds rate[particle] += m_b * dot(field_a - field_b, grad)
        if same_system
            @inbounds diagonal[particle] += m_b * dot(grad, grad)
        end
        for i in eachindex(grad)
            @inbounds work[i, particle] += m_b * grad[i]
        end
    end

    @threaded semi for particle in each_integrated_particle(system)
        g = @inbounds extract_svector(work, system, particle)
        @inbounds diagonal[particle] += dot(g, g) / hydrodynamic_mass(system, particle)
    end

    return diagonal
end

end # module
