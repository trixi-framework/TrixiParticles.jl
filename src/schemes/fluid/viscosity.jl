@propagate_inbounds function viscous_velocity(v, system, particle, v_particle)
    # Regular particle velocity is used for the viscosity calculation by default
    return v_particle
end

# Unpack the neighboring systems viscosity to dispatch on the viscosity type.
# This function is only necessary to allow `nothing` as viscosity.
# Otherwise, we could just apply the viscosity as a function directly.
@propagate_inbounds function add_dv_viscosity(dv_particle,
                                              particle_system::AbstractSystem,
                                              neighbor_system,
                                              v_particle_system, v_neighbor_system,
                                              particle, neighbor, pos_diff, distance,
                                              sound_speed, m_a, m_b, rho_a, rho_b,
                                              v_a, v_b, grad_kernel, viscosity_correction=1)
    viscosity = viscosity_model(particle_system, neighbor_system)

    return add_dv_viscosity(dv_particle, viscosity,
                            particle_system, neighbor_system,
                            v_particle_system, v_neighbor_system,
                            particle, neighbor, pos_diff, distance,
                            sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel,
                            viscosity_correction)
end

@propagate_inbounds function add_dv_viscosity(dv_particle,
                                              viscosity, particle_system, neighbor_system,
                                              v_particle_system, v_neighbor_system,
                                              particle, neighbor, pos_diff, distance,
                                              sound_speed, m_a, m_b, rho_a, rho_b,
                                              v_a, v_b, grad_kernel, viscosity_correction=1)
    return viscosity(dv_particle, particle_system, neighbor_system,
                     v_particle_system, v_neighbor_system,
                     particle, neighbor, pos_diff, distance,
                     sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel,
                     viscosity_correction)
end

@inline function add_dv_viscosity(dv_particle,
                                  viscosity::Nothing,
                                  particle_system, neighbor_system,
                                  v_particle_system, v_neighbor_system,
                                  particle, neighbor, pos_diff, distance,
                                  sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b,
                                  grad_kernel, viscosity_correction=1)
    return dv_particle
end

@doc raw"""
    ArtificialViscosityMonaghan(; alpha, beta=0.0, epsilon=0.01)

Artificial viscosity by Monaghan ([Monaghan1992](@cite), [Monaghan1989](@cite)).

See [`Viscosity`](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `alpha`: A value of `0.02` is usually used for most simulations. For a relation with the
           kinematic viscosity, see description above.
- `beta=0.0`: A value of `0.0` works well for most fluid simulations and simulations
              with shocks of moderate strength. In simulations where the Mach number can be
              very high, eg. astrophysical calculation, good results can be obtained by
              choosing a value of `beta=2.0` and `alpha=1.0`.
- `epsilon=0.01`: Parameter to prevent singularities.
"""
struct ArtificialViscosityMonaghan{ELTYPE, BETA}
    # The type parameter `BETA` is the boolean `beta != 0`, so that the terms with `beta`
    # can be removed at compile time (see `beta_term`).
    alpha   :: ELTYPE
    beta    :: ELTYPE
    epsilon :: ELTYPE

    function ArtificialViscosityMonaghan(; alpha, beta=0.0, epsilon=0.01)
        new{typeof(alpha), !iszero(beta)}(alpha, beta, epsilon)
    end
end

# The term `beta * x` of the artificial viscosity, which is removed at compile time
# for `beta = 0`.
@inline beta_term(viscosity::ArtificialViscosityMonaghan, x) = viscosity.beta * x
@inline beta_term(::ArtificialViscosityMonaghan{<:Any, false}, x) = zero(x)

# See, e.g.,
# Joseph J. Monaghan. "Smoothed Particle Hydrodynamics".
# In: Reports on Progress in Physics (2005), pages 1703-1759.
# [doi: 10.1088/0034-4885/68/8/r01](http://dx.doi.org/10.1088/0034-4885/68/8/R01)
@inline function kinematic_viscosity(system, viscosity::ArtificialViscosityMonaghan,
                                     smoothing_length, sound_speed)
    (; alpha) = viscosity

    return alpha * smoothing_length * sound_speed / (2 * ndims(system) + 4)
end

@propagate_inbounds function (viscosity::ArtificialViscosityMonaghan)(dv_particle,
                                                                      particle_system,
                                                                      neighbor_system,
                                                                      v_particle_system,
                                                                      v_neighbor_system,
                                                                      particle, neighbor,
                                                                      pos_diff, distance,
                                                                      sound_speed,
                                                                      m_a, m_b,
                                                                      rho_a, rho_b,
                                                                      v_a, v_b, grad_kernel,
                                                                      viscosity_correction=1)
    v_visc_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_visc_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_visc_a - v_visc_b

    # v_ab ⋅ r_ab
    vr = dot(v_diff, pos_diff)

    h_a = smoothing_length(particle_system, particle)
    h_b = smoothing_length(neighbor_system, neighbor)
    h = (h_a + h_b) / 2

    (; alpha, epsilon) = viscosity
    c = sound_speed

    # The viscosity is
    #     -m_b * (-alpha * c * mu + beta * mu^2) / rho_mean * grad_kernel
    # with `mu = h * vr / (distance^2 + epsilon * h^2)`
    # and `rho_mean = (rho_a + rho_b) / 2`.
    # Since this is one of the most performance critical functions and divisions are
    # expensive (especially when SIMD-vectorized), we compute both divisions with
    # a single division:
    #      m_b * (alpha * c * mu / rho_mean - beta * mu * mu / rho_mean) * grad_kernel
    #    = m_b * (alpha * c - beta * mu) * mu / rho_mean * grad_kernel
    #    = 2 * m_b * (alpha * c - beta * tmp * rho_sum) * tmp * grad_kernel
    # with `rho_sum = rho_a + rho_b` and `tmp = mu / rho_sum`.
    #`div_fast` gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    rho_sum = rho_a + rho_b
    # `inv_denominator = 1 / (distance^2 + epsilon * h^2)`.
    # Note that `dot(pos_diff, pos_diff)` has usually already been computed
    # by the neighborhood search and can be reused with inlining, unlike `distance^2`.
    inv_denominator = div_fast(1, (dot(pos_diff, pos_diff) + epsilon * h^2) * rho_sum)
    tmp = h * vr * inv_denominator

    # Factors that are constant for all neighbors are combined first
    factor = 2 * m_b * (alpha * c - beta_term(viscosity, tmp * rho_sum)) * tmp

    # Monaghan 2005 p. 1741 (doi: 10.1088/0034-4885/68/8/r01):
    # "In the case of shock tube problems, it is usual to turn the viscosity on for
    # approaching particles and turn it off for receding particles. In this way, the
    # viscosity is used for shocks and not rarefactions."
    # We don't use a branch here, but compute the viscosity for all neighbors and discard it
    # for receding particles. The sign of `vr` is hard to predict for the CPU, so a branch
    # is much slower, and it would prevent SIMD vectorization.
    dv_viscosity = ifelse(vr < 0, factor, zero(factor)) * grad_kernel

    return dv_particle + viscosity_correction * dv_viscosity
end

@doc raw"""
    ViscosityMorris(; nu, epsilon=0.01)

Viscosity by [Morris (1997)](@cite Morris1997) also used by [Fourtakas (2019)](@cite Fourtakas2019).

See [`Viscosity`](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `nu`: Kinematic viscosity
- `epsilon=0.01`: Parameter to prevent singularities.
"""
struct ViscosityMorris{ELTYPE}
    nu::ELTYPE
    epsilon::ELTYPE

    function ViscosityMorris(; nu, epsilon=0.01)
        new{typeof(nu)}(nu, epsilon)
    end
end

@inline function kinematic_viscosity(system, viscosity::ViscosityMorris, smoothing_length,
                                     sound_speed)
    return viscosity.nu
end

@propagate_inbounds function (viscosity::ViscosityMorris)(dv_particle,
                                                          particle_system,
                                                          neighbor_system,
                                                          v_particle_system,
                                                          v_neighbor_system,
                                                          particle, neighbor,
                                                          pos_diff, distance,
                                                          sound_speed,
                                                          m_a, m_b, rho_a, rho_b,
                                                          v_a, v_b, grad_kernel,
                                                          viscosity_correction=1)
    v_visc_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_visc_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_visc_a - v_visc_b

    smoothing_length_particle = smoothing_length(particle_system, particle)
    smoothing_length_neighbor = smoothing_length(neighbor_system, neighbor)
    h = (smoothing_length_particle + smoothing_length_neighbor) / 2

    nu_a = kinematic_viscosity(particle_system,
                               viscosity_model(neighbor_system, particle_system),
                               smoothing_length_particle, sound_speed)
    nu_b = kinematic_viscosity(neighbor_system,
                               viscosity_model(particle_system, neighbor_system),
                               smoothing_length_neighbor, sound_speed)

    epsilon = viscosity.epsilon

    mu_a = nu_a * rho_a
    mu_b = nu_b * rho_b

    # `clamp_distance` makes this safe for `distance == 0` and `epsilon == 0`.
    # The result is then exactly zero, since `pos_diff` is exactly zero.
    distance_ = clamp_distance(distance, h)

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    dv_viscosity = div_fast(m_b * (mu_a + mu_b) * dot(pos_diff, grad_kernel),
                            rho_a * rho_b * (distance_^2 + epsilon * h^2)) * v_diff
    dv_particle += viscosity_correction * dv_viscosity

    return dv_particle
end

@doc raw"""
    ViscosityAdami(; nu, epsilon=0.01)

Viscosity by [Adami (2012)](@cite Adami2012).

See [`Viscosity`](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `nu`: Kinematic viscosity. Must be positive.
- `epsilon=0.01`: Parameter to prevent singularities.
"""
struct ViscosityAdami{ELTYPE}
    nu::ELTYPE
    epsilon::ELTYPE

    function ViscosityAdami(; nu, epsilon=0.01)
        # The harmonic mean of the dynamic viscosities is `0 / 0` for `nu == 0`.
        nu > 0 || throw(ArgumentError("`nu` must be positive"))

        new{typeof(nu)}(nu, epsilon)
    end
end

@inline function add_dv_adami_viscosity(dv_particle, h, pos_diff, distance,
                                        grad_kernel, m_a, m_b, rho_a, rho_b,
                                        v_diff, nu_a, nu_b, epsilon,
                                        viscosity_correction=1)
    eta_a = nu_a * rho_a
    eta_b = nu_b * rho_b

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    volume_a = div_fast(m_a, rho_a)
    volume_b = div_fast(m_b, rho_b)

    # `clamp_distance` makes this safe for `distance == 0` and `epsilon == 0`.
    # The result is then exactly zero, since `pos_diff` is exactly zero.
    distance_ = clamp_distance(distance, h)

    # eta_tilde = 2 * (eta_a * eta_b) / (eta_a + eta_b)
    # tmp = eta_tilde / (distance_^2 + epsilon * h^2) / m_a
    tmp = div_fast(2 * eta_a * eta_b, (eta_a + eta_b) * (distance_^2 + epsilon * h^2) * m_a)

    # This formulation was introduced by Hu and Adams (2006). https://doi.org/10.1016/j.jcp.2005.09.001
    # They argued that the formulation is more flexible because of the possibility to formulate
    # different inter-particle averages or to assume different inter-particle distributions.
    # Ramachandran (2019) and Adami (2012) use this formulation also for the pressure acceleration.
    #
    # TODO: Is there a better formulation to discretize the Laplace operator?
    # Because when using this formulation for the pressure acceleration, it is not
    # energy conserving.
    # See issue: https://github.com/trixi-framework/TrixiParticles.jl/issues/394
    visc = (volume_a^2 + volume_b^2) * dot(grad_kernel, pos_diff) * tmp

    dv_particle += viscosity_correction * visc * v_diff

    return dv_particle
end

@inline function (viscosity::ViscosityAdami)(dv_particle, particle_system,
                                             neighbor_system,
                                             v_particle_system, v_neighbor_system,
                                             particle, neighbor, pos_diff,
                                             distance, sound_speed, m_a, m_b,
                                             rho_a, rho_b, v_a, v_b, grad_kernel,
                                             viscosity_correction=1)
    epsilon = viscosity.epsilon

    smoothing_length_particle = smoothing_length(particle_system, particle)
    smoothing_length_neighbor = smoothing_length(neighbor_system, neighbor)
    smoothing_length_average = (smoothing_length_particle + smoothing_length_neighbor) / 2

    nu_a = kinematic_viscosity(particle_system,
                               viscosity_model(neighbor_system, particle_system),
                               smoothing_length_particle, sound_speed)
    nu_b = kinematic_viscosity(neighbor_system,
                               viscosity_model(particle_system, neighbor_system),
                               smoothing_length_neighbor, sound_speed)

    v_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_a - v_b

    return add_dv_adami_viscosity(dv_particle, smoothing_length_average, pos_diff,
                                  distance, grad_kernel, m_a, m_b, rho_a, rho_b,
                                  v_diff, nu_a, nu_b, epsilon, viscosity_correction)
end

@inline function kinematic_viscosity(system, viscosity::ViscosityAdami, smoothing_length,
                                     sound_speed)
    return viscosity.nu
end

@doc raw"""
    ViscosityAdamiSGS(; nu, C_S=0.1, epsilon=0.001)

Viscosity model that extends the standard [Adami formulation](@ref ViscosityAdami)
by incorporating a subgrid-scale (SGS) eddy viscosity via a Smagorinsky-type [Smagorinsky (1963)](@cite Smagorinsky1963) closure.
The effective kinematic viscosity is defined as

```math
\nu_{\text{eff}} = \nu_{\text{std}} + \nu_{\text{SGS}},
```

with

```math
\nu_{\text{SGS}} = (C_S h)^2 |S|,
```

and an approximation for the strain rate magnitude given by

```math
|S| \approx \frac{\|v_{ab}\|}{\|r_{ab}\| + \epsilon},
```

where:
- ``C_S`` is the Smagorinsky constant (typically 0.1 to 0.2),
- ``h`` is the local smoothing length.

The effective dynamic viscosities are then computed as
```math
\eta_{a,\text{eff}} = \rho_a\, \nu_{\text{eff}},
```
and averaged as
```math
\bar{\eta}_{ab} = \frac{2 \eta_{a,\text{eff}} \eta_{b,\text{eff}}}{\eta_{a,\text{eff}}+\eta_{b,\text{eff}}}.
```

This model is appropriate for turbulent flows where unresolved scales contribute additional dissipation.

# Keywords
- `nu`:      Standard kinematic viscosity. Must be positive.
- `C_S`:     Smagorinsky constant.
- `epsilon=0.001`: Parameter to prevent singularities.
"""
struct ViscosityAdamiSGS{ELTYPE}
    nu      :: ELTYPE # Kinematic viscosity [e.g., 1e-6 m²/s]
    C_S     :: ELTYPE # Smagorinsky constant [e.g., 0.1-0.2]
    epsilon :: ELTYPE # Epsilon for singularity prevention [e.g., 0.001]
end

function ViscosityAdamiSGS(; nu, C_S=0.1, epsilon=0.001)
    # The harmonic mean of the dynamic viscosities is `0 / 0` for `nu == 0`
    # and zero relative velocity.
    nu > 0 || throw(ArgumentError("`nu` must be positive"))

    # The eltype is determined by the type of `nu`.
    return ViscosityAdamiSGS{typeof(nu)}(nu, C_S, epsilon)
end

@propagate_inbounds function (viscosity::ViscosityAdamiSGS)(dv_particle,
                                                            particle_system,
                                                            neighbor_system,
                                                            v_particle_system,
                                                            v_neighbor_system,
                                                            particle, neighbor, pos_diff,
                                                            distance, sound_speed, m_a, m_b,
                                                            rho_a, rho_b,
                                                            v_a, v_b, grad_kernel,
                                                            viscosity_correction=1)
    epsilon = viscosity.epsilon

    smoothing_length_particle = smoothing_length(particle_system, particle)
    smoothing_length_neighbor = smoothing_length(neighbor_system, neighbor)
    smoothing_length_average = (smoothing_length_particle + smoothing_length_neighbor) / 2

    nu_a = kinematic_viscosity(particle_system,
                               viscosity_model(neighbor_system, particle_system),
                               smoothing_length_particle, sound_speed)
    nu_b = kinematic_viscosity(neighbor_system,
                               viscosity_model(particle_system, neighbor_system),
                               smoothing_length_neighbor, sound_speed)

    v_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_a - v_b

    # ------------------------------------------------------------------------------
    # SGS part: Compute the subgrid-scale eddy viscosity.
    # ------------------------------------------------------------------------------
    # In classical LES [Lilly (1967)](@cite Lilly1967) the Smagorinsky model defines:
    #   ν_SGS = (C_S Δ)^2 |S|,
    # where |S| is the norm of the strain-rate tensor Sᵢⱼ = ½(∂ᵢvⱼ+∂ⱼvᵢ).
    #
    # In SPH, one could compute ∂ᵢvⱼ via kernel gradients, but this is costly.
    # A common low-order surrogate is to approximate the strain‐rate magnitude by a
    # finite difference along each particle pair:
    #
    #   |S| ≈ ‖v_ab‖ / (‖r_ab‖ + δ),
    #
    # where δ regularizes the denominator to avoid singularities when particles are very close.
    #
    # This yields:
    #   S_mag = norm(v_diff) / (distance + ε)
    #
    # and then the Smagorinsky eddy viscosity:
    #   ν_SGS = (C_S * h̄)^2 * S_mag.
    #
    # `clamp_distance` makes this safe for `distance == 0` and `epsilon == 0`.
    distance_ = clamp_distance(distance, smoothing_length_average)

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    S_mag = div_fast(sqrt(dot(v_diff, v_diff)), (distance_ + epsilon))
    nu_SGS = (viscosity.C_S * smoothing_length_average)^2 * S_mag

    # Effective kinematic viscosity is the sum of the standard and SGS parts.
    nu_a = nu_a + nu_SGS
    nu_b = nu_b + nu_SGS

    return add_dv_adami_viscosity(dv_particle, smoothing_length_average, pos_diff,
                                  distance, grad_kernel, m_a, m_b, rho_a, rho_b,
                                  v_diff, nu_a, nu_b, epsilon, viscosity_correction)
end

@inline function kinematic_viscosity(system, viscosity::ViscosityAdamiSGS,
                                     smoothing_length, sound_speed)
    return viscosity.nu
end

@doc raw"""
    ViscosityMorrisSGS(; nu, C_S=0.1, epsilon=0.001)

Subgrid-scale (SGS) viscosity model based on the formulation by [Morris (1997)](@cite Morris1997),
by incorporating a subgrid-scale (SGS) eddy viscosity via a Smagorinsky-type [Smagorinsky (1963)](@cite Smagorinsky1963) closure.
The effective kinematic viscosity is defined as

```math
\nu_{\text{eff}} = \nu_{\text{std}} + \nu_{\text{SGS}},
```

with

```math
\nu_{\text{SGS}} = (C_S h)^2 |S|,
```

and an approximation for the strain rate magnitude given by

```math
|S| \approx \frac{\|v_{ab}\|}{\|r_{ab}\| + \epsilon},
```

where:
- ``C_S`` is the Smagorinsky constant (typically 0.1 to 0.2),
- ``h`` is the local smoothing length.

The effective dynamic viscosities are then computed as
```math
\eta_{a,\text{eff}} = \rho_a\, \nu_{\text{eff}},
```
and averaged as
```math
\bar{\eta}_{ab} = \frac{2 \eta_{a,\text{eff}} \eta_{b,\text{eff}}}{\eta_{a,\text{eff}}+\eta_{b,\text{eff}}}.
```

This model is appropriate for turbulent flows where unresolved scales contribute additional dissipation.

# Keywords
- `nu`:      Standard kinematic viscosity.
- `C_S`:     Smagorinsky constant.
- `epsilon=0.001`: Parameter to prevent singularities.
"""
struct ViscosityMorrisSGS{ELTYPE}
    nu      :: ELTYPE # Kinematic viscosity [e.g., 1e-6 m²/s]
    C_S     :: ELTYPE # Smagorinsky constant [e.g., 0.1-0.2]
    epsilon :: ELTYPE # Epsilon for singularity prevention [e.g., 0.001]
end

function ViscosityMorrisSGS(; nu, C_S=0.1, epsilon=0.001)
    return ViscosityMorrisSGS{typeof(nu)}(nu, C_S, epsilon)
end

@propagate_inbounds function (viscosity::ViscosityMorrisSGS)(dv_particle,
                                                             particle_system,
                                                             neighbor_system,
                                                             v_particle_system,
                                                             v_neighbor_system,
                                                             particle, neighbor, pos_diff,
                                                             distance, sound_speed, m_a,
                                                             m_b, rho_a, rho_b,
                                                             v_a, v_b, grad_kernel,
                                                             viscosity_correction=1)
    epsilon = viscosity.epsilon

    smoothing_length_particle = smoothing_length(particle_system, particle)
    smoothing_length_neighbor = smoothing_length(neighbor_system, neighbor)
    h = (smoothing_length_particle + smoothing_length_neighbor) / 2

    nu_a = kinematic_viscosity(particle_system,
                               viscosity_model(neighbor_system, particle_system),
                               smoothing_length_particle, sound_speed)
    nu_b = kinematic_viscosity(neighbor_system,
                               viscosity_model(particle_system, neighbor_system),
                               smoothing_length_neighbor, sound_speed)

    v_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_a - v_b

    # SGS part: Compute the subgrid-scale eddy viscosity.
    # See comments above for `ViscosityAdamiSGS`.
    # `clamp_distance` makes this and the viscous term below safe for `distance == 0`
    # and `epsilon == 0`.
    distance_ = clamp_distance(distance, h)

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    S_mag = div_fast(sqrt(dot(v_diff, v_diff)), (distance_ + epsilon))
    nu_SGS = (viscosity.C_S * h)^2 * S_mag

    # Effective viscosities include the SGS term.
    nu_a_eff = nu_a + nu_SGS
    nu_b_eff = nu_b + nu_SGS

    # For the Morris model, dynamic viscosities are:
    mu_a = nu_a_eff * rho_a
    mu_b = nu_b_eff * rho_b

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    dv_viscosity = div_fast(m_b * (mu_a + mu_b) * dot(pos_diff, grad_kernel),
                            rho_a * rho_b * (distance_^2 + epsilon * h^2)) * v_diff
    dv_particle += viscosity_correction * dv_viscosity

    return dv_particle
end

@inline function kinematic_viscosity(system, viscosity::ViscosityMorrisSGS,
                                     smoothing_length, sound_speed)
    return viscosity.nu
end

@doc raw"""
    ViscosityCarreauYasuda(; nu0, nu_inf, lambda, a, n, epsilon=0.01,
                           shear_rate_epsilon=eps())

Non-Newtonian viscosity model based on the Carreau–Yasuda law [Carreau (1972)](@cite Carreau1972), [Yasuda et al. (1981)](@cite Yasuda1981).

See [the docs on viscosity](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `nu0`:     Zero-shear kinematic viscosity.
- `nu_inf`:  Infinite-shear kinematic viscosity.
- `lambda`:  Time constant of the Carreau-Yasuda law.
- `a`:       Yasuda parameter controlling the transition shape.
- `n`:       Power-law index (shear-thinning/thickening behavior).
- `epsilon`: Dimensionless regularization in the Adami viscous-force denominator.
- `shear_rate_epsilon`: Dimensionless lower bound for the distance used in the
                        pairwise shear-rate estimate, scaled by the smoothing length.
"""
struct ViscosityCarreauYasuda{ELTYPE}
    nu0                :: ELTYPE  # zero-shear kinematic viscosity
    nu_inf             :: ELTYPE  # infinite-shear kinematic viscosity
    lambda             :: ELTYPE  # time constant
    a                  :: ELTYPE  # Yasuda parameter
    n                  :: ELTYPE  # power-law index
    epsilon            :: ELTYPE  # Adami force regularization
    shear_rate_epsilon :: ELTYPE  # shear-rate distance regularization
end

function ViscosityCarreauYasuda(; nu0, nu_inf, lambda, a, n, epsilon=0.01,
                                shear_rate_epsilon=eps(typeof(nu0)))
    ViscosityCarreauYasuda{typeof(nu0)}(nu0, nu_inf, lambda, a, n, epsilon,
                                        shear_rate_epsilon)
end

@propagate_inbounds function (viscosity::ViscosityCarreauYasuda)(dv_particle,
                                                                 particle_system,
                                                                 neighbor_system,
                                                                 v_particle_system,
                                                                 v_neighbor_system,
                                                                 particle, neighbor,
                                                                 pos_diff, distance,
                                                                 sound_speed,
                                                                 m_a, m_b, rho_a, rho_b,
                                                                 v_a, v_b, grad_kernel,
                                                                 viscosity_correction=1)
    epsilon = viscosity.epsilon

    smoothing_length_particle = smoothing_length(particle_system, particle)
    smoothing_length_neighbor = smoothing_length(neighbor_system, neighbor)
    smoothing_length_average = (smoothing_length_particle + smoothing_length_neighbor) / 2

    v_a = viscous_velocity(v_particle_system, particle_system, particle, v_a)
    v_b = viscous_velocity(v_neighbor_system, neighbor_system, neighbor, v_b)
    v_diff = v_a - v_b

    # Approximate the shear-rate magnitude from the pairwise velocity difference.
    # Bound the denominator below by shear_rate_epsilon times the average smoothing length.
    # `clamp_distance` makes this safe for `distance == 0` and `shear_rate_epsilon == 0`.
    shear_rate_distance = max(clamp_distance(distance, smoothing_length_average),
                              viscosity.shear_rate_epsilon *
                              smoothing_length_average)
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    gamma_dot = div_fast(sqrt(dot(v_diff, v_diff)), shear_rate_distance)

    # Compute Carreau-Yasuda effective viscosity
    (; nu0, nu_inf, lambda, a, n) = viscosity
    nu_eff = nu_inf + (nu0 - nu_inf) * (1 + (lambda * gamma_dot)^a)^((n - 1) / a)
    nu_a = nu_eff
    nu_b = nu_eff

    return add_dv_adami_viscosity(dv_particle, smoothing_length_average, pos_diff,
                                  distance, grad_kernel, m_a, m_b, rho_a, rho_b,
                                  v_diff, nu_a, nu_b, epsilon, viscosity_correction)
end

@inline function kinematic_viscosity(system, viscosity::ViscosityCarreauYasuda,
                                     smoothing_length, sound_speed)
    return viscosity.nu0
end
