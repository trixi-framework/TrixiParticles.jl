@doc raw"""
    PenaltyForceGanzenmueller(; alpha=0.1)

Penalty force to ensure regular particle positions under large deformations.

# Keywords
- `alpha`: Coefficient to control the amplitude of hourglass correction.

"""
struct PenaltyForceGanzenmueller{ELTYPE}
    alpha::ELTYPE
    function PenaltyForceGanzenmueller(; alpha=0.1)
        new{typeof(alpha)}(alpha)
    end
end

@inline function add_penalty_force(dv_particle, penalty_force::Nothing,
                                   particle, neighbor, initial_pos_diff, initial_distance,
                                   current_pos_diff, current_distance,
                                   system, m_a, m_b, rho_a, rho_b, F_a, F_b)
    return dv_particle
end

@propagate_inbounds function add_penalty_force(dv_particle,
                                               penalty_force::PenaltyForceGanzenmueller,
                                               particle, neighbor, initial_pos_diff,
                                               initial_distance,
                                               current_pos_diff, current_distance,
                                               system, m_a, m_b, rho_a, rho_b, F_a, F_b)
    (; alpha) = penalty_force

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    volume_b = div_fast(m_b, rho_b)

    kernel_weight = smoothing_kernel(system, initial_distance, particle)

    E_a = young_modulus(system, particle)
    E_b = young_modulus(system, neighbor)

    # Note that this is actually ϵ^b_ab = -ϵ^b_ba in the paper, so we later compute
    # δ^b_ab instead of δ^b_ba, but δ^b_ab = δ^b_ba because of antisymmetry of x_ab and ϵ_ab.
    eps_a = F_a * initial_pos_diff - current_pos_diff
    eps_b = F_b * initial_pos_diff - current_pos_diff

    # This is `(E_a δ_a + E_b δ_b) * current_distance`.
    # Pulling the division by `current_distance` out allows us to do one division by
    # `current_distance^2` instead.
    delta_sum = E_a * dot(eps_a, current_pos_diff) + E_b * dot(eps_b, current_pos_diff)

    # With `X_ab = initial_pos_diff`, `x_ab = current_pos_diff`, `W_ab = W(|X_ab|)`
    # and `V = m / rho`, we compute the acceleration `dv_a = f_a / m_a` with the force
    #   f_a = alpha / 2 * V_a V_b W_ab / |X_ab|^2 * (E_a δ_a + E_b δ_b) * x_ab / |x_ab|
    #       = alpha / 2 * V_a V_b W_ab * delta_sum / (|X_ab|^2 |x_ab|^2) * x_ab
    #       = alpha / 2 * V_b W_ab * delta_sum / (rho_a |X_ab|^2 |x_ab|^2) * x_ab.
    # The last equality uses `V_a / m_a == 1 / rho_a`, so that the denominator doesn't
    # become subnormal for small particle spacings in single precision.
    # For the particle itself, both distances are exactly zero, and so is `x_ab`.
    # Replacing the zero product of distances by one avoids a branch.
    #
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    distances = initial_distance^2 * current_distance^2
    distances_ = ifelse(iszero(distances), one(distances), distances)

    dv_particle += div_fast((alpha / 2) * volume_b * kernel_weight * delta_sum,
                            rho_a * distances_) * current_pos_diff

    return dv_particle
end
