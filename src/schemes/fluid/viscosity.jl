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

@inline viscosity_kernel_gradient(system, neighbor_system, particle, neighbor,
                                  pos_diff, distance, grad_kernel) = grad_kernel

# Squared distance in the denominator of the physical viscous operators, which
# approximate the Laplacian through `r_ab ⋅ ∇W_ab / ‖r_ab‖²`. Only near-coincident pairs
# (`‖r_ab‖ < √ε h`) are regularized. An additive `‖r_ab‖² + ε h²` would weaken every pair
# by a relative `ε h² / ‖r_ab‖²`, which does not vanish under refinement at a fixed
# ratio `h/Δx` (about -2.4% of the viscous force for `h = 2.5Δx` and `ε = 0.01`).
@inline regularized_distance2(distance, epsilon, h) = max(distance^2, epsilon * h^2)

# External boundary/structure forces keep their existing gradient: structure
# reactions already use the exact opposite fluid force. Reciprocal fluid pairs
# need one antisymmetric gradient even when only one endpoint is corrected.
@inline function viscosity_kernel_gradient(system::AbstractFluidSystem,
                                           neighbor_system::AbstractFluidSystem,
                                           particle, neighbor, pos_diff, distance,
                                           grad_kernel)
    if has_asymmetric_gradient(system_correction(system)) ||
       has_asymmetric_gradient(system_correction(neighbor_system))
        other_gradient = smoothing_kernel_grad(neighbor_system, -pos_diff, distance,
                                               neighbor)
        return (grad_kernel - other_gradient) / 2
    end
    return grad_kernel
end

@propagate_inbounds function add_dv_viscosity(dv_particle,
                                              viscosity, particle_system, neighbor_system,
                                              v_particle_system, v_neighbor_system,
                                              particle, neighbor, pos_diff, distance,
                                              sound_speed, m_a, m_b, rho_a, rho_b,
                                              v_a, v_b, grad_kernel, viscosity_correction=1)
    grad_kernel = viscosity_kernel_gradient(particle_system, neighbor_system, particle,
                                            neighbor, pos_diff, distance, grad_kernel)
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
struct ArtificialViscosityMonaghan{ELTYPE}
    alpha   :: ELTYPE
    beta    :: ELTYPE
    epsilon :: ELTYPE

    function ArtificialViscosityMonaghan(; alpha, beta=0.0, epsilon=0.01)
        new{typeof(alpha)}(alpha, beta, epsilon)
    end
end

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

    # Monaghan 2005 p. 1741 (doi: 10.1088/0034-4885/68/8/r01):
    # "In the case of shock tube problems, it is usual to turn the viscosity on for
    # approaching particles and turn it off for receding particles. In this way, the
    # viscosity is used for shocks and not rarefactions."
    if vr < 0
        h_a = smoothing_length(particle_system, particle)
        h_b = smoothing_length(neighbor_system, neighbor)
        h = (h_a + h_b) / 2

        rho_mean = (rho_a + rho_b) / 2
        (; alpha, beta, epsilon) = viscosity

        # Since this is one of the most performance critical functions, using fast divisions
        # here gives a significant speedup on GPUs.
        # See the docs page "Development" for more details on `div_fast`.
        mu = div_fast(h * vr, distance^2 + epsilon * h^2)
        c = sound_speed
        # TODO why is m_b inside the `div_fast` faster on H100 than `m_b * div_fast(...)`?
        dv_viscosity = div_fast(m_b * alpha * c * mu - m_b * beta * mu^2, rho_mean) *
                       grad_kernel
        dv_particle += viscosity_correction * dv_viscosity
    end

    return dv_particle
end

@doc raw"""
    ViscosityMorris(; nu, epsilon=0.01)

Viscosity by [Morris (1997)](@cite Morris1997) also used by [Fourtakas (2019)](@cite Fourtakas2019).

See [`Viscosity`](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `nu`: Kinematic viscosity
- `epsilon=0.01`: Parameter to prevent singularities. The squared pair distance in the
                  denominator is bounded below by `epsilon * h^2`, so only pairs closer
                  than `sqrt(epsilon) * h` are regularized.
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

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    dv_viscosity = div_fast(m_b * (mu_a + mu_b) * dot(pos_diff, grad_kernel),
                            rho_a * rho_b * regularized_distance2(distance, epsilon, h)) *
                   v_diff
    dv_particle += viscosity_correction * dv_viscosity

    return dv_particle
end

@doc raw"""
    ViscosityAdami(; nu, epsilon=0.01)

Viscosity by [Adami (2012)](@cite Adami2012).

See [`Viscosity`](@ref viscosity_sph) for an overview and comparison of implemented viscosity models.

# Keywords
- `nu`: Kinematic viscosity
- `epsilon=0.01`: Parameter to prevent singularities. The squared pair distance in the
                  denominator is bounded below by `epsilon * h^2`, so only pairs closer
                  than `sqrt(epsilon) * h` are regularized.
"""
struct ViscosityAdami{ELTYPE}
    nu::ELTYPE
    epsilon::ELTYPE

    function ViscosityAdami(; nu, epsilon=0.01)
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

    # eta_tilde = 2 * (eta_a * eta_b) / (eta_a + eta_b)
    # tmp = eta_tilde / max(distance^2, epsilon * h^2) / m_a
    tmp = div_fast(2 * eta_a * eta_b,
                   (eta_a + eta_b) * regularized_distance2(distance, epsilon, h) * m_a)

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
- `nu`:      Standard kinematic viscosity.
- `C_S`:     Smagorinsky constant.
- `epsilon=0.001`: Parameter to prevent singularities. It regularizes the strain-rate
                   estimate above and bounds the squared pair distance in the viscous
                   denominator below by `epsilon * h^2`.
"""
struct ViscosityAdamiSGS{ELTYPE}
    nu      :: ELTYPE # Kinematic viscosity [e.g., 1e-6 m²/s]
    C_S     :: ELTYPE # Smagorinsky constant [e.g., 0.1-0.2]
    epsilon :: ELTYPE # Epsilon for singularity prevention [e.g., 0.001]
end

function ViscosityAdamiSGS(; nu, C_S=0.1, epsilon=0.001)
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
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    S_mag = div_fast(sqrt(dot(v_diff, v_diff)), (distance + epsilon))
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
- `epsilon=0.001`: Parameter to prevent singularities. It regularizes the strain-rate
                   estimate above and bounds the squared pair distance in the viscous
                   denominator below by `epsilon * h^2`.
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
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    S_mag = div_fast(sqrt(dot(v_diff, v_diff)), (distance + epsilon))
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
                            rho_a * rho_b * regularized_distance2(distance, epsilon, h)) *
                   v_diff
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
- `epsilon`: Dimensionless regularization in the Adami viscous-force denominator:
             the squared pair distance is bounded below by `epsilon * h^2`.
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
    shear_rate_distance = max(distance,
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
