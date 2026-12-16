abstract type AbstractShiftingTechnique end

# No shifting for a system by default
@inline shifting_technique(system) = nothing

# WARNING: Be careful if defining this function for a specific system type.
# The version for a specific system type will override this generic version.
function requires_update_callback(system, semi)
    return requires_update_callback(shifting_technique(system))
end
requires_update_callback(::Nothing) = false
requires_update_callback(::AbstractShiftingTechnique) = false

# This is called from the `UpdateCallback`
particle_shifting_from_callback!(u_ode, shifting, system, v_ode, semi, integrator) = u_ode

create_cache_shifting(initial_condition, ::Nothing) = (;)

function create_cache_shifting(initial_condition, ::AbstractShiftingTechnique)
    delta_v = zeros(eltype(initial_condition), ndims(initial_condition),
                    nparticles(initial_condition))

    return (; delta_v)
end

# `δv` is the correction to the particle velocity due to the shifting.
# Particles are advected with the velocity `v + δv`.
@propagate_inbounds function delta_v(system, particle)
    return delta_v(system, shifting_technique(system), particle)
end

# Zero when no shifting is used
@inline function delta_v(system, shifting, particle)
    return zero(SVector{ndims(system), eltype(system)})
end

@propagate_inbounds function delta_v(system, ::AbstractShiftingTechnique, particle)
    return extract_svector(system.cache.delta_v, system, particle)
end

function update_shifting!(system, shifting, v, u, v_ode, u_ode, semi)
    return system
end

# Additional term in the momentum equation due to the shifting technique
@inline function add_dv_shifting(dv_particle, shifting, system, neighbor_system,
                                 v_system, v_neighbor_system, particle, neighbor,
                                 m_a, m_b, rho_a, rho_b, v_a, v_b, pos_diff, distance,
                                 grad_kernel, correction)
    return dv_particle
end

# Add additional term(s) in the continuity equation due to the shifting technique
# and return the modified term.
@inline function continuity_equation_shifting_term(v_diff, shifting, particle_system,
                                                   neighbor_system,
                                                   particle, neighbor, rho_a, rho_b)
    return v_diff
end

@doc raw"""
    ParticleShiftingTechnique(; integrate_shifting_velocity=true,
                              update_everystage=false,
                              modify_continuity_equation=true,
                              second_continuity_equation_term=ContinuityEquationTermSun2019(),
                              momentum_equation_term=MomentumEquationTermSun2019(),
                              v_max_factor=1, sound_speed_factor=0)

Particle shifting based on [Sun et al. (2017)](@cite Sun2017)
and [Sun et al. (2019)](@cite Sun2019). The keyword arguments select a position
correction or an integrated shifting velocity. See the [shift normalization](@ref sun_shift_velocity)
and the [derivation of the discrete transport terms](@ref sun_field_transport) for the
differences from the published schemes.

The default values of the keyword arguments provide the version of shifting
that we recommend based on our experiments.
The default values are subject to change in future releases.

See [Particle Shifting Technique](@ref shifting) for more information on the method.

We provide the following convenience constructors for common variants of the method:
- [`ParticleShiftingTechniqueSun2017()`](@ref):
    Particle Shifting Technique by [Sun et al. (2017)](@cite Sun2017).
    Shifting is applied as a position correction in a callback after each time step.
    No additional terms are added to the momentum or continuity equations.
- [`ConsistentShiftingSun2019()`](@ref):
    Advective discretization of the shifted equations of [Sun et al. (2019)](@cite Sun2019).
    Shifting is applied with a shifting velocity in each stage of the time integration.
    The momentum and continuity equations use difference gradients to transport
    velocity and density along each particle's shifted trajectory.

# Keywords
- `integrate_shifting_velocity`: If `true`, the shifting is applied in each stage of the
                                time integration method as a shifting velocity that is
                                added to the physical velocity in the time integration.
                                If `false`, the shifting is applied as a position correction
                                in a callback after each time step.
- `update_everystage`:          If `true`, the shifting velocity is updated in every stage
                                of a multi-stage time integration method.
                                This requires `integrate_shifting_velocity=true`.
                                If `false`, the shifting velocity is only updated once
                                per time step in a callback, and the same shifting velocity
                                is used for all stages.
                                `update_everystage=false` reduces the computational cost,
                                but may reduce the stability of the scheme and require
                                a smaller time step.
- `modify_continuity_equation`: If `true`, account for shifting in the continuity equation.
                                With `second_continuity_equation_term=nothing`, only the
                                divergence of the transport velocity is used, which can
                                be unstable at solid walls.
                                This requires `integrate_shifting_velocity=true`.
                                It only affects [`ContinuityDensity`](@ref). With
                                [`SummationDensity`](@ref), density is recomputed from the
                                shifted particle positions.
- `second_continuity_equation_term`: With [`ContinuityEquationTermSun2019`](@ref), use
                                physical-velocity compression plus advection of density
                                by the particle's shifting velocity.
                                This requires `modify_continuity_equation=true`.
- `momentum_equation_term`:     Additional term to be added to the momentum equation
                                to account for the shifting velocity.
                                This requires `integrate_shifting_velocity=true`.
                                See [`MomentumEquationTermSun2019`](@ref).
- `v_max_factor`:               Factor to scale the expected maximum velocity used in the
                                shifting velocity. The maximum expected velocity is computed as
                                `v_max_factor * max(|v|)`, where `v` is the physical velocity.
                                As opposed to `sound_speed_factor`, the computed expected
                                maximum velocity depends on the current flow field
                                and can change over time.
                                Only one of `v_max_factor` and `sound_speed_factor`
                                can be non-zero.
- `sound_speed_factor`:         Factor to compute the maximum expected velocity used in the
                                shifting velocity from the speed of sound.
                                The maximum expected velocity is computed as
                                `sound_speed_factor * c`, where `c` is the speed of sound.
                                Only one of `v_max_factor` and `sound_speed_factor`
                                can be non-zero.

!!! warning
    The Particle Shifting Technique needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
struct ParticleShiftingTechnique{integrate_shifting_velocity,
                                 update_everystage,
                                 modify_continuity_equation,
                                 compute_v_max,
                                 ELTYPE, S, M} <: AbstractShiftingTechnique
    v_factor                        :: ELTYPE
    second_continuity_equation_term :: S
    momentum_equation_term          :: M

    function ParticleShiftingTechnique(; integrate_shifting_velocity=true,
                                       update_everystage=false,
                                       modify_continuity_equation=true,
                                       second_continuity_equation_term=ContinuityEquationTermSun2019(),
                                       momentum_equation_term=MomentumEquationTermSun2019(),
                                       v_max_factor=1, sound_speed_factor=0)
        if !integrate_shifting_velocity && update_everystage
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "integrate_shifting_velocity=false requires " *
                                "update_everystage=false"))
        end

        if !integrate_shifting_velocity && modify_continuity_equation
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "modify_continuity_equation=true requires " *
                                "integrate_shifting_velocity=true"))
        end

        if !modify_continuity_equation && !isnothing(second_continuity_equation_term)
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "a second_continuity_equation_term requires " *
                                "modify_continuity_equation=true"))
        end

        if !integrate_shifting_velocity && !isnothing(momentum_equation_term)
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "a momentum_equation_term requires " *
                                "integrate_shifting_velocity=true"))
        end

        if v_max_factor > 0 && sound_speed_factor > 0
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "Only one of v_max_factor and sound_speed_factor " *
                                "can be non-zero"))
        end

        if v_max_factor <= 0 && sound_speed_factor <= 0
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "One of v_max_factor and sound_speed_factor " *
                                "must be positive"))
        end

        v_factor = max(v_max_factor, sound_speed_factor)
        compute_v_max = v_max_factor > 0

        new{integrate_shifting_velocity,
            update_everystage,
            modify_continuity_equation,
            compute_v_max, typeof(v_factor),
            typeof(second_continuity_equation_term),
            typeof(momentum_equation_term)}(v_factor,
                                            second_continuity_equation_term,
                                            momentum_equation_term)
    end
end

"""
    ParticleShiftingTechniqueSun2017(; kwargs...)

Position shifting based on [Sun et al. (2017)](@cite Sun2017), using the
[spacing-dependent normalization](@ref sun_shift_velocity).
Following the original paper, the callback is applied in every time step and not
in every stage of a multi-stage time integration method to reduce the computational cost.

This is a convenience constructor for:
```jldoctest; output = false
ParticleShiftingTechnique(integrate_shifting_velocity=false,
                          update_everystage=false,
                          modify_continuity_equation=false,
                          second_continuity_equation_term=nothing,
                          momentum_equation_term=nothing,
                          v_max_factor=1, sound_speed_factor=0)

# output
ParticleShiftingTechnique{false, false, false, true, Int64, Nothing, Nothing}(1, nothing, nothing)
```

See [ParticleShiftingTechnique](@ref ParticleShiftingTechnique) for all available options.

# Keywords
- `kwargs...`: All keywords are passed to the main constructor.

# Examples
```jldoctest; output = false
shifting_technique = ParticleShiftingTechniqueSun2017()

# output
ParticleShiftingTechnique{false, false, false, true, Int64, Nothing, Nothing}(1, nothing, nothing)
```

!!! warning
    The Particle Shifting Technique needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
function ParticleShiftingTechniqueSun2017(; kwargs...)
    return ParticleShiftingTechnique(; integrate_shifting_velocity=false,
                                     update_everystage=false,
                                     modify_continuity_equation=false,
                                     second_continuity_equation_term=nothing,
                                     momentum_equation_term=nothing,
                                     v_max_factor=1, sound_speed_factor=0,
                                     kwargs...)
end

"""
    ConsistentShiftingSun2019(; sound_speed_factor=0.1f0, kwargs...)

Integrated shifting based on the quasi-Lagrangian equations of [Sun et al. (2019)](@cite Sun2019).
TrixiParticles.jl discretizes advection by the local shift times a difference gradient.
See [the stencil comparison and its conservation properties](@ref sun_field_transport).

This is a convenience constructor for:
```jldoctest; output = false
ParticleShiftingTechnique(integrate_shifting_velocity=true,
                          update_everystage=true,
                          modify_continuity_equation=true,
                          second_continuity_equation_term=ContinuityEquationTermSun2019(),
                          momentum_equation_term=MomentumEquationTermSun2019(),
                          v_max_factor=0, sound_speed_factor=0.1f0)

# output
ParticleShiftingTechnique{true, true, true, false, Float32, ContinuityEquationTermSun2019, MomentumEquationTermSun2019}(0.1f0, ContinuityEquationTermSun2019(), MomentumEquationTermSun2019())
```

See [ParticleShiftingTechnique](@ref ParticleShiftingTechnique) for all available options.

# Keywords
- `sound_speed_factor`: Factor to compute the maximum expected velocity used in the
                        shifting velocity from the speed of sound.
                        The maximum expected velocity is computed as
                        `sound_speed_factor * c`, where `c` is the speed of sound.
                        Since the speed of sound is usually chosen as 10 times the maximum
                        expected velocity in weakly compressible SPH, a value of 0.1
                        corresponds to the maximum expected velocity.
- `kwargs...`: All keywords are passed to the main constructor.

# Examples
```jldoctest; output = false
shifting_technique = ConsistentShiftingSun2019()

# output
ParticleShiftingTechnique{true, true, true, false, Float32, ContinuityEquationTermSun2019, MomentumEquationTermSun2019}(0.1f0, ContinuityEquationTermSun2019(), MomentumEquationTermSun2019())
```

!!! warning
    The Particle Shifting Technique needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
function ConsistentShiftingSun2019(; kwargs...)
    return ParticleShiftingTechnique(; integrate_shifting_velocity=true,
                                     update_everystage=true,
                                     modify_continuity_equation=true,
                                     second_continuity_equation_term=ContinuityEquationTermSun2019(),
                                     momentum_equation_term=MomentumEquationTermSun2019(),
                                     v_max_factor=0, sound_speed_factor=0.1f0,
                                     kwargs...)
end

# `ParticleShiftingTechnique{<:Any, false}` means `update_everystage=false`,
# so the `UpdateCallback` is required to update the shifting velocity.
requires_update_callback(::ParticleShiftingTechnique{<:Any, false}) = true

# `ParticleShiftingTechnique{false}` means `integrate_shifting_velocity=false`.
# Zero if PST is applied in a callback as a position correction
# and not with a shifting velocity in the time integration stages
# (which would be `integrate_shifting_velocity=false`).
@inline function delta_v(system, ::ParticleShiftingTechnique{false}, particle)
    return zero(SVector{ndims(system), eltype(system)})
end

"""
    MomentumEquationTermSun2019()

Account for the shifted trajectory in the momentum equation of [Sun et al. (2019)](@cite Sun2019).
The advective form uses velocity differences, so shifting cannot accelerate a uniform flow.

See [the derivation of the transport terms](@ref sun_field_transport).
"""
struct MomentumEquationTermSun2019 end

@inline sun_velocity_difference(v_neighbor, neighbor_system, neighbor, v_a, v_b) = v_b - v_a

# Additional term in the momentum equation due to the shifting technique
@propagate_inbounds function add_dv_shifting(dv_particle,
                                             shifting::ParticleShiftingTechnique,
                                             system, neighbor_system,
                                             v_system, v_neighbor_system, particle,
                                             neighbor,
                                             m_a, m_b, rho_a, rho_b, v_a, v_b, pos_diff,
                                             distance, grad_kernel, correction)
    return add_dv_shifting(dv_particle, shifting.momentum_equation_term, system,
                           neighbor_system, v_system, v_neighbor_system,
                           particle, neighbor, m_a, m_b, rho_a, rho_b, v_a, v_b,
                           pos_diff, distance, grad_kernel, correction)
end

@propagate_inbounds function add_dv_shifting(dv_particle, ::MomentumEquationTermSun2019,
                                             system, neighbor_system,
                                             v_system, v_neighbor_system,
                                             particle, neighbor, m_a, m_b, rho_a, rho_b,
                                             v_a, v_b, pos_diff, distance,
                                             grad_kernel, correction)
    delta_v_a = delta_v(system, particle)
    v_ba = sun_velocity_difference(v_neighbor_system, neighbor_system, neighbor, v_a, v_b)
    # For the Sun et al. (2019) trajectory v + w, w = δv, the extra acceleration is
    # div(v ⊗ w) - v div(w) = (w ⋅ ∇)v. With G = ∇_a W_ab and V_b = m_b/ρ_b,
    # the former TrixiParticles pair term discretized the two divergences separately:
    #   V_b [(v_a ⊗ w_a + v_b ⊗ w_b) G + v_a ((w_a - w_b) ⋅ G)].
    # For uniform v this sums to 2v_a (w_a ⋅ Σ_b V_b G), not necessarily zero on an
    # irregular stencil. Apply the product rule first: velocity differences vanish for
    # uniform flow, and w_a differentiates along particle a's own trajectory.
    #
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    return dv_particle + (div_fast(m_b, rho_b) * dot(delta_v_a, grad_kernel)) * v_ba
end

# `ParticleShiftingTechnique{<:Any, <:Any, true}` means `modify_continuity_equation=true`
@propagate_inbounds function continuity_equation_shifting_term(v_diff,
                                                               shifting::ParticleShiftingTechnique{<:Any,
                                                                                                   <:Any,
                                                                                                   true},
                                                               system, neighbor_system,
                                                               particle, neighbor,
                                                               rho_a, rho_b)
    return sun_continuity_velocity_difference(v_diff,
                                              shifting.second_continuity_equation_term,
                                              system, neighbor_system, particle, neighbor,
                                              rho_a, rho_b)
end

"""
    ContinuityEquationTermSun2019()

Account for the density flux in the shifted continuity equation of [Sun et al. (2019)](@cite Sun2019).
The combined shifting terms are discretized in advective form, using density differences
and the shifting velocity of the particle whose density is being evolved.

See [the derivation of the transport terms](@ref sun_field_transport).
"""
struct ContinuityEquationTermSun2019 end

@propagate_inbounds function sun_continuity_velocity_difference(v_diff,
                                                                ::ContinuityEquationTermSun2019,
                                                                system, neighbor_system,
                                                                particle, neighbor, rho_a,
                                                                rho_b)
    # Shifted continuity: -ρ div(v + w) + div(ρ w) = -ρ div(v) + w ⋅ ∇ρ, w = δv.
    # In the former split stencil, the shift inside the continuity sum was
    #   (w_a - w_b) + (ρ_a w_a + ρ_b w_b)/ρ_a = 2w_a + (ρ_b - ρ_a)w_b/ρ_a.
    # Dropping 2w_a preserves uniform density, but still uses the neighbor's shift w_b.
    # Use w_a to transport density along the same trajectory as EDAC pressure. The caller
    # multiplies by ρ_a (m_b/ρ_b) and dots with ∇_a W_ab, hence the division by ρ_a below.
    # For undamped EDAC with p = c²ρ + const on the stencil, this gives dp/dt = c² dρ/dt.
    #
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    return v_diff + div_fast(rho_b - rho_a, rho_a) * delta_v(system, particle)
end

@propagate_inbounds function sun_continuity_velocity_difference(v_diff, ::Nothing, system,
                                                                neighbor_system, particle,
                                                                neighbor, rho_a, rho_b)
    # Without the density flux, compression uses the difference of transport velocities.
    return v_diff + (delta_v(system, particle) - delta_v(neighbor_system, neighbor))
end

# `ParticleShiftingTechnique{<:Any, true}` means `update_everystage=true`
function update_shifting!(system, shifting::ParticleShiftingTechnique{<:Any, true},
                          v, u, v_ode, u_ode, semi)
    @trixi_timeit timer() "update shifting" begin
        update_shifting_inner!(system, shifting, v, u, v_ode, u_ode, semi)
    end
end

# `ParticleShiftingTechnique{<:Any, false}` means `update_everystage=false`
function update_shifting_from_callback!(system,
                                        shifting::ParticleShiftingTechnique{<:Any, false},
                                        v_ode, u_ode, semi)
    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    @trixi_timeit timer() "update shifting" begin
        update_shifting_inner!(system, shifting, v, u, v_ode, u_ode, semi)
    end
end

# `ParticleShiftingTechnique{<:Any, <:Any, <:Any, true}`
# means `compute_v_max=true`
function v_max(shifting::ParticleShiftingTechnique{<:Any, <:Any, <:Any, true},
               v, system)
    # This has similar performance as `maximum(..., eachparticle(system))`,
    # but is GPU-compatible.
    velocity = current_velocity(v, system)
    v_max2 = maximum(x -> dot(x, x),
                     reinterpret(reshape, SVector{ndims(system), eltype(velocity)},
                                 velocity))
    v_max = sqrt(v_max2)

    return shifting.v_factor * v_max
end

# `ParticleShiftingTechnique{<:Any, <:Any, <:Any, false}`
# means `compute_v_max=false`
function v_max(shifting::ParticleShiftingTechnique{<:Any, <:Any, <:Any, false},
               v, system)
    sound_speed = system_sound_speed(system)

    return shifting.v_factor * sound_speed
end

@fastpow function update_shifting_inner!(system, shifting::ParticleShiftingTechnique,
                                         v, u, v_ode, u_ode, semi)
    (; cache) = system
    (; delta_v) = cache

    set_zero!(delta_v)

    v_max_ = v_max(shifting, v, system)

    # TODO this needs to be adapted to multi-resolution.
    # Section 3.2 explains what else needs to be changed.
    dx = particle_spacing(system, 1)
    Wdx = smoothing_kernel(system, dx, 1)
    h = smoothing_length(system, 1)

    foreach_system_wrapped(semi, v_ode,
                           u_ode) do neighbor_system, v_neighbor, u_neighbor
        if !has_system_interaction(system, neighbor_system, semi)
            # No interaction between these systems.
            return
        end

        system_coords = current_coordinates(u, system)
        neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

        foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords,
                               semi;
                               points=each_integrated_particle(system)) do particle,
                                                                           neighbor,
                                                                           pos_diff,
                                                                           distance
            # Normalized kernel corrections can have a nonzero local gradient at
            # zero separation. It is needed by physical consistency operators, but
            # must not shift a particle against itself (or a coincident neighbor).
            distance < almostzero(h) && return

            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
            rho_a = @inbounds current_density(v, system, particle)
            rho_b = @inbounds current_density(v_neighbor, neighbor_system, neighbor)

            kernel = smoothing_kernel(system, distance, particle)
            # PST differentiates the geometric particle concentration. Normalizing
            # this gradient as for a physical field removes the very imbalance
            # that the shift is meant to detect (notably with mixed correction).
            grad_kernel = kernel_grad(system_smoothing_kernel(system), pos_diff, distance,
                                      smoothing_length(system, particle))

            # Eq. 7 in Sun et al. (2017). R = 0.2 and n = 4 according to p. 29 below Eq. 9.
            # Bulk Sun velocity: -2h U Σ_b V_b B_ab ∇_a W_ab, B_ab = 1 + R(W_ab/Wdx)^n
            # (Adepu & Ramachandran, Sec. 3.3.1). Sun et al. write CFL * Ma = Δt U/h
            # (p. 29, just above Eq. 9). With this normalization the amount of shifting
            # varied too much when changing h relative to the particle spacing.
            # We use Δt v_max_/(2Δx) instead: at equal densities and speed this scales
            # the bulk shift by h/(2Δx). The displacement prefactor scales as Δt h²/Δx:
            # quadratically with h at fixed Δx, linearly with spacing at fixed h/Δx,
            # and linearly with the time step (the time integration supplies Δt).
            # This empirical choice worked for both small and large smoothing-length
            # factors; see https://github.com/trixi-framework/TrixiParticles.jl/pull/834.
            # It is independent of the change of trajectory in the field equations.
            delta_v_ = -v_max_ * (2 * h)^2 / (2 * dx) * (1 + (kernel / Wdx)^4 * 2 / 10) *
                       m_b / (rho_a + rho_b) * grad_kernel

            # Write into the buffer
            for i in eachindex(delta_v_)
                @inbounds delta_v[i, particle] += delta_v_[i]
            end
        end
    end

    modify_shifting_at_free_surfaces!(system, u, semi)
    limit_planar_shift!(system, u, semi, planar_slip(semi))

    return system
end

# `ParticleShiftingTechnique{<:Any, false}` means `update_everystage=false`.
# Only update shifting from callback if `update_everystage=false`.
# Only apply shifting from callback if PST is to be applied in a callback
# (`integrate_shifting_velocity=false`), but this also requires `update_everystage=false`.
function particle_shifting_from_callback!(u_ode,
                                          shifting::ParticleShiftingTechnique{<:Any, false},
                                          system, v_ode, semi, integrator)
    # Update the shifting velocity
    update_shifting_from_callback!(system, shifting, v_ode, u_ode, semi)

    @trixi_timeit timer() "apply particle shifting" begin
        # Update the particle positions with the shifting velocity
        apply_particle_shifting!(u_ode, shifting, system, semi, integrator.dt)
    end

    # Particle shifting updates the ODE state and introduces a derivative discontinuity.
    derivative_discontinuity!(integrator, true)

    return u_ode
end

# `ParticleShiftingTechnique{false}` means `integrate_shifting_velocity=false`.
# Only apply shifting from callback if PST is to be applied in a callback
# and not with a shifting velocity in the time integration stages
# (which would be `integrate_shifting_velocity=false`).
function apply_particle_shifting!(u_ode, ::ParticleShiftingTechnique{false},
                                  system, semi, dt)
    (; cache) = system
    (; delta_v) = cache

    u = wrap_u(u_ode, system, semi)

    # Add δr from the cache to the current coordinates
    @threaded semi for particle in eachparticle(system)
        for i in axes(delta_v, 1)
            @inbounds u[i, particle] += dt * delta_v[i, particle]
        end
    end

    return u
end

function apply_particle_shifting!(u_ode, ::ParticleShiftingTechnique{true},
                                  system, semi, dt)
    return u_ode
end

"""
    TransportVelocityAdami(; background_pressure::Real, modify_continuity_equation=false)

Transport Velocity Formulation (TVF) by [Adami et al. (2013)](@cite Adami2013)
to suppress pairing and tensile instability.
See [TVF](@ref transport_velocity_formulation) for more details of the method.

# Keywords
- `background_pressure`: Background pressure. Suggested is a background pressure which is
                         on the order of the reference pressure.
- `modify_continuity_equation`: If `true`, the continuity equation is modified to be based
                                on the transport velocity instead of the physical velocity.
                                This guarantees conservation of volume in closed systems,
                                but is unstable at solid wall boundaries, according to our
                                experiments.

!!! warning
    The Transport Velocity Formulation needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
struct TransportVelocityAdami{modify_continuity_equation, T <: Real} <:
       AbstractShiftingTechnique
    background_pressure::T

    function TransportVelocityAdami(; background_pressure, modify_continuity_equation=false)
        new{modify_continuity_equation, typeof(background_pressure)}(background_pressure)
    end
end

@propagate_inbounds function add_dv_shifting(dv_particle, ::TransportVelocityAdami,
                                             system, neighbor_system,
                                             v_system, v_neighbor_system, particle,
                                             neighbor,
                                             m_a, m_b, rho_a, rho_b, v_a, v_b, pos_diff,
                                             distance, grad_kernel, correction)
    delta_v_a = delta_v(system, particle)
    delta_v_b = delta_v(neighbor_system, neighbor)

    # This is the same as using `transpose`, but it's faster due to
    # https://github.com/JuliaLang/LinearAlgebra.jl/issues/1102.
    A_a = rho_a * v_a * permutedims(delta_v_a)
    A_b = rho_b * v_b * permutedims(delta_v_b)

    # The following term depends on the pressure acceleration formulation.
    # See the large comment below. In the original paper (Adami et al., 2013), this is
    #   (V_a^2 + V_b^2) / m_a * ((A_a + A_b) / 2) * ∇W_ab.
    # With the most common pressure acceleration formulation, this is
    #   m_b * (A_a + A_b) / (ρ_a * ρ_b) * ∇W_ab.
    # In order to obtain this, we pass `p_a = A_a` and `p_b = A_b` to the
    # inter-particle pressure operator, bypassing physical boundary repulsion.
    dv_particle += pressure_acceleration_interparticle(system, neighbor_system, particle,
                                                       neighbor,
                                                       m_a, m_b, A_a, A_b, rho_a, rho_b,
                                                       pos_diff, distance, grad_kernel,
                                                       correction)

    return dv_particle
end

# The function above misuses the pressure acceleration function by passing a Matrix as `p_a`.
# This doesn't work with `tensile_instability_control`, so we disable TIC in this case.
@inline function tensile_instability_control(m_a, m_b, rho_a, rho_b, p_a::SMatrix, p_b, W_a)
    return pressure_acceleration_continuity_density(m_a, m_b, rho_a, rho_b, p_a, p_b, W_a)
end

@propagate_inbounds function continuity_equation_shifting_term(v_diff,
                                                               ::TransportVelocityAdami{true},
                                                               particle_system,
                                                               neighbor_system,
                                                               particle, neighbor,
                                                               rho_a, rho_b)
    delta_v_diff = delta_v(particle_system, particle) -
                   delta_v(neighbor_system, neighbor)

    return v_diff + delta_v_diff
end

function update_shifting!(system, shifting::TransportVelocityAdami, v, u, v_ode,
                          u_ode, semi)
    @trixi_timeit timer() "update shifting" begin
        update_shifting_inner!(system, shifting, v, u, v_ode, u_ode, semi)
    end
end

function update_shifting_inner!(system, shifting::TransportVelocityAdami,
                                v, u, v_ode, u_ode, semi)
    (; delta_v) = system.cache
    (; background_pressure) = shifting

    sound_speed = system_sound_speed(system)

    set_zero!(delta_v)

    foreach_system_wrapped(semi, v_ode,
                           u_ode) do neighbor_system, v_neighbor, u_neighbor
        if !has_system_interaction(system, neighbor_system, semi)
            # No interaction between these systems.
            return
        end

        system_coords = current_coordinates(u, system)
        neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

        foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords,
                               semi;
                               points=each_integrated_particle(system)) do particle,
                                                                           neighbor,
                                                                           pos_diff,
                                                                           distance
            m_a = @inbounds hydrodynamic_mass(system, particle)
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)

            rho_a = @inbounds current_density(v, system, particle)
            rho_b = @inbounds current_density(v_neighbor, neighbor_system, neighbor)

            h = smoothing_length(system, particle)

            grad_kernel = smoothing_kernel_grad(system, pos_diff, distance, particle)

            # In the original paper (Adami et al., 2013), the transport velocity is applied
            # as follows:
            #   v_{1/2} = v_0 + Δt/2 * a,
            # where a is the regular SPH acceleration term (pressure, viscosity, etc.).
            #   r_1 = r_0 + Δt * (v_{1/2},
            # where ̃v_{1/2} = v_{1/2} + Δt/2 * p_0 / m_a * \sum_b[ (V_a^2 + V_b^2) * ∇W_ab ]
            # is the transport velocity.
            # We call δv_{1/2} = ̃v_{1/2} - v_{1/2} the shifting velocity.
            # We will call δv_{1/2} the shifting velocity, which is given by
            #   δv = -Δt/2 * p_0 / m_a * \sum_b[ (V_a^2 + V_b^2) * ∇W_ab ],
            # where p_0 is the background pressure, V_a = m_a / ρ_a, V_b = m_b / ρ_b.
            # This term depends on the pressure acceleration formulation.
            # In Zhang et al. (2017), the pressure acceleration term
            #   m_b * (p_a / ρ_a^2 + p_b / ρ_b^2) * ∇W_ab
            # is used. They consequently changed the shifting velocity to
            #   δv = -Δt/2 * p_0 * \sum_b[ m_b * (1 / ρ_a^2 + 1 / ρ_b^2) * ∇W_ab ].
            # We therefore use the inter-particle pressure operator to compute the
            # shifting velocity according to the used pressure acceleration formulation.
            # In most cases, this will be
            #   δv = -Δt/2 * p_0 * \sum_b[ m_b * (1 + 1) / (ρ_a * ρ_b) * ∇W_ab ].
            #
            # In these papers, the shifting velocity is scaled by the time step Δt.
            # We generally want the spatial discretization to be independent of the time step.
            # Scaling the shifting velocity by the time step would lead to less shifting
            # when very small time steps are used for testing/debugging purposes.
            # This is especially problematic in TrixiParticles.jl, as the time step can vary
            # significantly between different time integration methods (low vs high order).
            # In order to eliminate the time step from the shifting velocity, we apply the
            # CFL condition used in Adami et al. (2013):
            #   Δt <= 0.25 * h / c,
            # where h is the smoothing length and c is the sound speed.
            # Applying this equation as equality yields the shifting velocity
            #   δv = -p_0 / 8 * h / c * \sum_b[ m_b * (1 + 1) / (ρ_a * ρ_b) * ∇W_ab ].
            # The last part is achieved by passing `p_a = 1` and `p_b = 1` to the
            # inter-particle pressure operator, bypassing physical boundary repulsion.
            delta_v_ = background_pressure / 8 * h / sound_speed *
                       pressure_acceleration_interparticle(system, neighbor_system,
                                                           particle, neighbor,
                                                           m_a, m_b, 1, 1, rho_a, rho_b,
                                                           pos_diff,
                                                           distance, grad_kernel,
                                                           system_correction(system))

            # Write into the buffer
            for i in eachindex(delta_v_)
                @inbounds delta_v[i, particle] += delta_v_[i]
            end
        end
    end

    modify_shifting_at_free_surfaces!(system, u, semi)

    return system
end

# TODO: Implement free surface detection to disable shifting close to free surfaces
@inline modify_shifting_at_free_surfaces!(system, u, semi) = system
