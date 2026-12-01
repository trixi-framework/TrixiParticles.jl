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
                              v_max_factor=1, sound_speed_factor=0, strain_coefficient=nothing,
                              density_neutral_iterations=0)

Particle Shifting Technique by [Sun et al. (2017)](@cite Sun2017)
and [Sun et al. (2019)](@cite Sun2019).
The keyword arguments allow to choose between the original methods from the two papers
and variants in between.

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
    Consistent Particle Shifting Technique by [Sun et al. (2019)](@cite Sun2019).
    Shifting is applied with a shifting velocity in each stage of the time integration.
    Additional terms account for transport by the shifting velocity in the momentum
    and continuity equations. The density transport term preserves uniform density
    on irregular particle sets.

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
- `modify_continuity_equation`: If `true`, the continuity equation is modified to be based
                                on the transport velocity instead of the physical velocity.
                                Using transport velocity without the second continuity term
                                can be unstable at solid walls.
                                This requires `integrate_shifting_velocity=true`.
                                It only affects systems using [`ContinuityDensity`](@ref);
                                see the note on shifting with summation density below.
- `second_continuity_equation_term`: Additional term to be added to the
                                continuity equation to solve the stability problems with
                                the modified continuity equation at solid wall boundaries.
                                This requires `modify_continuity_equation=true`.
                                See [`ContinuityEquationTermSun2019`](@ref).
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
- `strain_coefficient`:         Select a local speed ``C\,\Delta x_a\sqrt{2 D_a:D_a}``,
                                where ``C`` is a positive dimensionless coefficient and
                                ``D_a`` is the symmetric gradient of the physical velocity.
                                It replaces both global speed factors. The gradient uses
                                neighbors of the same system and its configured kernel
                                gradient correction. With [`GradientCorrection`](@ref),
                                rigid rotation gives zero strain on a full-rank stencil.
                                For example, use `ConsistentShiftingSun2019(strain_coefficient=3.6)`.
                                Use `strain_coefficient=:auto` for a coefficient-free local
                                speed: the largest absolute rate of change of a pair distance
                                inside the particle's kernel support. This uses the physical
                                velocities directly and does not need a gradient correction.
- `density_neutral_iterations`: Only for systems using [`SummationDensity`](@ref).
                                If positive, reduce the part of the shifting velocity that
                                changes the raw summed density, using this many
                                Jacobi-preconditioned conjugate-gradient iterations
                                (see the note below). Each iteration costs two additional
                                neighbor loops. A value of `0` disables the projection.

!!! note "Shifting with summation density"
    Particles are advected with the transport velocity ``v + \delta v``. With
    [`SummationDensity`](@ref), the density is computed from these positions, so the
    shifting velocity ``\delta v`` changes it directly, and the continuity-equation terms
    above have no effect. In weakly compressible flows, the pressure response then makes
    the physical velocity ``v`` compensate the compressive part of ``\delta v``.
    In a fixed-``h/\Delta x`` Taylor–Green study this limited the velocity error to about
    half order under refinement with a fixed shifting speed; see the
    [first-order accuracy study](@ref first_order_accuracy).

    With `density_neutral_iterations > 0`, the shifting velocity is replaced by
    ``\delta v - M^{-1} R^T \lambda`` with ``R M^{-1} R^T \lambda = R(\delta v)``, where
    ``M`` holds the particle masses and
    ```math
    R(\bm{u})_a = \sum_b m_b (\bm{u}_a - \bm{u}_b) \cdot \nabla_a W_{ab}
    ```
    is the rate of change of the summed density ``\sum_b m_b W_{ab}`` when particles move
    with ``\bm{u}``. The converged projection is the smallest mass-weighted change of
    ``\delta v`` that cancels this rate. A finite iteration count approximates that
    projection; it does not explicitly constrain a Shepard normalization denominator.
    Particles of other systems are treated as fixed.

!!! warning
    The Particle Shifting Technique needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
struct ParticleShiftingTechnique{integrate_shifting_velocity,
                                 update_everystage,
                                 modify_continuity_equation,
                                 speed_scale,
                                 ELTYPE, S, M} <: AbstractShiftingTechnique
    v_factor                        :: ELTYPE
    second_continuity_equation_term :: S
    momentum_equation_term          :: M
    density_neutral_iterations      :: Int

    function ParticleShiftingTechnique(; integrate_shifting_velocity=true,
                                       update_everystage=false,
                                       modify_continuity_equation=true,
                                       second_continuity_equation_term=ContinuityEquationTermSun2019(),
                                       momentum_equation_term=MomentumEquationTermSun2019(),
                                       strain_coefficient=nothing,
                                       v_max_factor=isnothing(strain_coefficient) ? 1 : 0,
                                       sound_speed_factor=0,
                                       density_neutral_iterations=0)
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

        if !isnothing(strain_coefficient)
            if !(strain_coefficient === :auto ||
                 (strain_coefficient isa Real && isfinite(strain_coefficient) &&
                  strain_coefficient > 0))
                throw(ArgumentError("strain_coefficient must be :auto or a finite positive number"))
            end
            if !iszero(v_max_factor) || !iszero(sound_speed_factor)
                throw(ArgumentError("strain_coefficient replaces both v_max_factor and sound_speed_factor"))
            end
        elseif v_max_factor > 0 && sound_speed_factor > 0
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "Only one of v_max_factor and sound_speed_factor " *
                                "can be non-zero"))
        elseif v_max_factor <= 0 && sound_speed_factor <= 0
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "One of v_max_factor and sound_speed_factor " *
                                "must be positive"))
        end

        if !(density_neutral_iterations isa Integer) || density_neutral_iterations < 0
            throw(ArgumentError("ParticleShiftingTechnique: " *
                                "density_neutral_iterations must be a nonnegative integer"))
        end

        v_factor, speed_scale = if strain_coefficient === :auto
            nothing, :separation
        elseif !isnothing(strain_coefficient)
            strain_coefficient, :strain
        elseif v_max_factor > 0
            v_max_factor, :maximum
        else
            sound_speed_factor, :sound
        end

        new{integrate_shifting_velocity,
            update_everystage,
            modify_continuity_equation,
            speed_scale, typeof(v_factor),
            typeof(second_continuity_equation_term),
            typeof(momentum_equation_term)}(v_factor,
                                            second_continuity_equation_term,
                                            momentum_equation_term,
                                            density_neutral_iterations)
    end
end

"""
    ParticleShiftingTechniqueSun2017(; kwargs...)

Particle Shifting Technique by [Sun et al. (2017)](@cite Sun2017).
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
ParticleShiftingTechnique{false, false, false, :maximum, Int64, Nothing, Nothing}(1, nothing, nothing, 0)
```

See [ParticleShiftingTechnique](@ref ParticleShiftingTechnique) for all available options.

# Keywords
- `kwargs...`: All keywords are passed to the main constructor.

# Examples
```jldoctest; output = false
shifting_technique = ParticleShiftingTechniqueSun2017()

# output
ParticleShiftingTechnique{false, false, false, :maximum, Int64, Nothing, Nothing}(1, nothing, nothing, 0)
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
                                     kwargs...)
end

"""
    ConsistentShiftingSun2019(; sound_speed_factor=0.1f0, kwargs...)

Consistent Particle Shifting Technique by [Sun et al. (2019)](@cite Sun2019).

This is a convenience constructor for:
```jldoctest; output = false
ParticleShiftingTechnique(integrate_shifting_velocity=true,
                          update_everystage=true,
                          modify_continuity_equation=true,
                          second_continuity_equation_term=ContinuityEquationTermSun2019(),
                          momentum_equation_term=MomentumEquationTermSun2019(),
                          v_max_factor=0, sound_speed_factor=0.1f0)

# output
ParticleShiftingTechnique{true, true, true, :sound, Float32, ContinuityEquationTermSun2019, MomentumEquationTermSun2019}(0.1f0, ContinuityEquationTermSun2019(), MomentumEquationTermSun2019(), 0)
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
ParticleShiftingTechnique{true, true, true, :sound, Float32, ContinuityEquationTermSun2019, MomentumEquationTermSun2019}(0.1f0, ContinuityEquationTermSun2019(), MomentumEquationTermSun2019(), 0)
```

!!! warning
    The Particle Shifting Technique needs to be disabled close to the free surface
    and therefore requires a free surface detection method. This is not yet implemented.
    **This technique cannot be used in a free surface simulation.**
"""
function ConsistentShiftingSun2019(; strain_coefficient=nothing,
                                   sound_speed_factor=isnothing(strain_coefficient) ?
                                                      0.1f0 : 0,
                                   kwargs...)
    return ParticleShiftingTechnique(; integrate_shifting_velocity=true,
                                     update_everystage=true,
                                     modify_continuity_equation=true,
                                     second_continuity_equation_term=ContinuityEquationTermSun2019(),
                                     momentum_equation_term=MomentumEquationTermSun2019(),
                                     v_max_factor=0, sound_speed_factor, strain_coefficient,
                                     kwargs...)
end

function create_cache_shifting(initial_condition, shifting::ParticleShiftingTechnique)
    ELTYPE = eltype(initial_condition)
    n = nparticles(initial_condition)
    delta_v = zeros(ELTYPE, ndims(initial_condition), n)
    shifting.density_neutral_iterations > 0 || return (; delta_v)

    # Work arrays of the conjugate-gradient projection, see `ParticleShiftingTechnique`
    vectors = ntuple(_ -> zeros(ELTYPE, n), 5)
    shifting_projection = (; residual=vectors[1], direction=vectors[2], product=vectors[3],
                           preconditioned=vectors[4], diagonal=vectors[5],
                           correction=zeros(ELTYPE, ndims(initial_condition), n))

    return (; delta_v, shifting_projection)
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

A term by [Sun et al. (2019)](@cite Sun2019) to be added to the momentum equation.

See [`ParticleShiftingTechnique`](@ref).
"""
struct MomentumEquationTermSun2019 end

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
    delta_v_b = delta_v(neighbor_system, neighbor)

    tensor_product = v_a * delta_v_a' + v_b * delta_v_b'

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    dv_particle += div_fast(m_b, rho_b) *
                   (tensor_product * grad_kernel +
                    v_a * dot(delta_v_a - delta_v_b, grad_kernel))

    return dv_particle
end

# `ParticleShiftingTechnique{<:Any, <:Any, true}` means `modify_continuity_equation=true`
@propagate_inbounds function continuity_equation_shifting_term(v_diff,
                                                               shifting::ParticleShiftingTechnique{<:Any,
                                                                                                   <:Any,
                                                                                                   true},
                                                               system, neighbor_system,
                                                               particle, neighbor,
                                                               rho_a, rho_b)
    delta_v_a = delta_v(system, particle)
    delta_v_b = delta_v(neighbor_system, neighbor)
    delta_v_diff = delta_v_a - delta_v_b

    shifting_term = second_continuity_equation_term(delta_v_diff,
                                                    shifting.second_continuity_equation_term,
                                                    delta_v_a, delta_v_b, rho_a, rho_b)
    return v_diff + shifting_term
end

"""
    ContinuityEquationTermSun2019()

A second term by [Sun et al. (2019)](@cite Sun2019) to be added to the continuity equation.
The combined shifting terms use density differences so that shifting alone cannot change
a spatially constant density, even when the discrete kernel gradients do not sum to zero.

See [`ParticleShiftingTechnique`](@ref).
"""
struct ContinuityEquationTermSun2019 end

@propagate_inbounds function second_continuity_equation_term(v_diff,
                                                             ::ContinuityEquationTermSun2019,
                                                             delta_v_a, delta_v_b,
                                                             rho_a, rho_b)
    # Combining transport divergence and mass flux gives
    # (δv_a - δv_b) + (ρ_a δv_a + ρ_b δv_b)/ρ_a = 2δv_a + (ρ_b - ρ_a)δv_b/ρ_a.
    # The first term multiplies the discrete gradient of a constant. Remove it
    # analytically instead of relying on Σ_b V_b ∇W_ab = 0 on a deformed stencil.
    return div_fast(rho_b - rho_a, rho_a) * delta_v_b
end

@inline function second_continuity_equation_term(v_diff, second_continuity_equation_term,
                                                 delta_v_a, delta_v_b, rho_a, rho_b)
    return v_diff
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

function v_max(shifting::ParticleShiftingTechnique{<:Any, <:Any, <:Any, :maximum},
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

function v_max(shifting::ParticleShiftingTechnique{<:Any, <:Any, <:Any, :sound},
               v, system)
    sound_speed = system_sound_speed(system)

    return shifting.v_factor * sound_speed
end

# First assemble Sun's geometric shift at unit speed, then scale each particle
# using its strain before applying free-surface handling or the density projection.
const LocalSunShifting = Union{ParticleShiftingTechnique{<:Any, <:Any, <:Any, :strain},
                               ParticleShiftingTechnique{<:Any, <:Any, <:Any, :separation}}

@inline v_max(::LocalSunShifting, v, system) = one(eltype(system))

@inline scale_shift_by_strain!(delta_v, shifting, v, u, system, semi) = nothing

function scale_shift_by_strain!(delta_v, shifting::LocalSunShifting, v, u, system, semi)
    coords = current_coordinates(u, system)
    search = get_neighborhood_search(system, system, semi)
    backend = semi.parallelization_backend
    @threaded semi for a in each_integrated_particle(system)
        speed = local_sun_speed(shifting, system, v, coords, search, backend, a)
        for i in 1:ndims(system)
            @inbounds delta_v[i, a] *= speed
        end
    end

    return nothing
end

@inline function local_sun_speed(shifting::ParticleShiftingTechnique{<:Any, <:Any, <:Any,
                                                                     :strain},
                                 system, v, coords, search, backend, a)
    init = zero(SMatrix{ndims(system), ndims(system), eltype(system)})
    v_a = @inbounds current_velocity(v, system, a)
    gradient = mapreduce_neighbor(+, coords, coords, search, backend, a;
                                  init) do particle,
                                           b, d, r
        iszero(r) && return init
        v_b = @inbounds current_velocity(v, system, b)
        volume = @inbounds hydrodynamic_mass(system, b) / current_density(v, system, b)
        grad = smoothing_kernel_grad(system, d, r, particle)
        return volume * ((v_b - v_a) * grad')
    end
    strain_rate = sqrt(sum(abs2, gradient + transpose(gradient)) / 2)
    return shifting.v_factor * particle_spacing(system, a) * strain_rate
end

@inline function local_sun_speed(::ParticleShiftingTechnique{<:Any, <:Any, <:Any,
                                                             :separation},
                                 system, v, coords, search, backend, a)
    init = zero(eltype(system))
    radius = compact_support(system_smoothing_kernel(system), smoothing_length(system, a))
    v_a = @inbounds current_velocity(v, system, a)
    # d|x_a-x_b|/dt = (v_a-v_b)⋅(x_a-x_b)/r. A rigid motion leaves every
    # distance unchanged, even on a distorted stencil. Empty stencils give zero.
    return mapreduce_neighbor(max, coords, coords, search, backend, a; init) do _, b, d, r
        if iszero(r) || r >= radius
            return init
        end
        v_b = @inbounds current_velocity(v, system, b)
        return abs(dot(v_a - v_b, d / r))
    end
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
            # According to the paper, CFL * Ma can be rewritten as Δt * v_max / h
            # (see p. 29, right above Eq. 9), but this does not yield the same amount
            # of shifting when scaling h.
            # When setting CFL * Ma = Δt * v_max / (2 * Δx), PST works as expected
            # for both small and large smoothing length factors.
            # We need to scale
            # - quadratically with the smoothing length,
            # - linearly with the particle spacing,
            # - linearly with the time step.
            # See https://github.com/trixi-framework/TrixiParticles.jl/pull/834.
            delta_v_ = -v_max_ * (2 * h)^2 / (2 * dx) * (1 + (kernel / Wdx)^4 * 2 / 10) *
                       m_b / (rho_a + rho_b) * grad_kernel

            # Write into the buffer
            for i in eachindex(delta_v_)
                @inbounds delta_v[i, particle] += delta_v_[i]
            end
        end
    end

    scale_shift_by_strain!(delta_v, shifting, v, u, system, semi)
    modify_shifting_at_free_surfaces!(system, u, semi)

    project_summation_density_shift!(system, shifting, u, v_ode, u_ode, semi)

    return system
end

# Remove the part of the shifting velocity that changes a summed density.
# See the note in the docstring of `ParticleShiftingTechnique`.
@inline project_summation_density_shift!(system, shifting, u, v_ode, u_ode, semi) = system

function project_summation_density_shift!(system::AbstractFluidSystem,
                                          shifting::ParticleShiftingTechnique,
                                          u, v_ode, u_ode, semi)
    iterations = shifting.density_neutral_iterations
    (iterations > 0 && density_calculator(system) isa SummationDensity) || return system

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
