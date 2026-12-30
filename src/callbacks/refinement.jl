struct ParticleRefinementCallback{I, N}
    interval         :: I
    n_startup_rounds :: N # `nothing` means `default_n_startup_rounds`
end

"""
    ParticleRefinementCallback(; interval::Integer=1, dt=0.0, n_startup_rounds=nothing)

Callback to apply particle refinement to all fluid systems with a `ParticleRefinement`
either at the end of every `interval` time steps or in intervals of `dt` in terms of
integration time by adding additional `tstops` (note that this may change the solution).
Without this callback, the systems are not refined.

Before the time integration starts, the callback builds the graded particle distribution
by applying `n_startup_rounds` refinement rounds to all systems with refinement.
When the simulation is restarted from files written by a simulation with refinement
(see `restart_with` in [`semidiscretize`](@ref)), the particles are already graded and
these rounds are skipped.
Refinement can add particles to a system, in which case the integrator is resized.
Therefore, every fluid system with a `ParticleRefinement` needs a `buffer_size`.

During the time integration, all quantities that are stored in the systems are recomputed
after refinement, so the order of this callback relative to other callbacks does not matter
there. The startup, however, runs when the callbacks are initialized, which happens in
the order of the `CallbackSet`. So put this callback before the [`SolutionSavingCallback`](@ref)
and the [`UpdateCallback`](@ref). Otherwise, the solution at the initial time is saved
before the startup, and the `UpdateCallback` initializes the shifting velocities
of the particles before the startup.

# Keywords
- `interval=1`:                 Apply refinement at the end of every `interval` time steps.
                                Refinement is not applied after the last time step.
- `dt=0.0`:                     Apply refinement in regular intervals of `dt` in terms of
                                integration time by adding additional `tstops` (note that
                                this may change the solution). Refinement is skipped at the
                                final time `tspan[2]`. Only one of `interval` and `dt` can
                                be set.
- `n_startup_rounds=nothing`:   Number of refinement rounds before the time integration.
                                By default, three times the number of spacing levels
                                between `min_spacing` and `max_spacing` (with the ratio
                                `spacing_ratio`), using the maximum across all refined
                                systems.
                    of the system with the most levels, at least three.
"""
function ParticleRefinementCallback(; interval::Integer=-1, dt=0.0,
                                    n_startup_rounds=nothing)
    if dt > 0 && interval !== -1
        throw(ArgumentError("setting both `interval` and `dt` is not supported"))
    end

    if interval !== -1 && interval < 1
        throw(ArgumentError("`interval` must be positive"))
    end

    if !isnothing(n_startup_rounds) &&
       !(n_startup_rounds isa Integer && n_startup_rounds >= 0)
        throw(ArgumentError("`n_startup_rounds` must be a non-negative integer"))
    end

    # Apply refinement in intervals in terms of simulation time
    if dt > 0
        interval = Float64(dt)

        # Apply refinement every time step (default)
    elseif interval == -1
        interval = 1
    end

    refinement_callback = ParticleRefinementCallback(interval, n_startup_rounds)

    if dt > 0
        # Add a `tstop` every `dt`. Skip refinement at the final time so that the final
        # solution is not modified, matching `save_final_solution=false` for `interval`.
        return PeriodicCallback(refinement_callback, dt,
                                initialize=(initial_refinement!),
                                save_positions=(false, false))
    else
        # The first one is the `condition`, the second the `affect!`
        return DiscreteCallback(refinement_callback, refinement_callback,
                                initialize=(initial_refinement!),
                                save_positions=(false, false))
    end
end

# `initialize`
function initial_refinement!(cb, u, t, integrator)
    # The `ParticleRefinementCallback` is either `cb.affect!` (with `DiscreteCallback`)
    # or `cb.affect!.affect!` (with `PeriodicCallback`).
    # Let recursive dispatch handle this.
    initial_refinement!(cb.affect!, u, t, integrator)
end

function initial_refinement!(cb::ParticleRefinementCallback, u, t, integrator)
    semi = integrator.p.semi
    check_refinement_buffers(semi)

    v_ode, u_ode = integrator.u.x
    if length(v_ode) != sum(length, semi.ranges_v) ||
       length(u_ode) != sum(length, semi.ranges_u)
        throw(ArgumentError("`semi` was resized in place by a previous simulation. " *
                            "Call `semidiscretize` again before solving."))
    end

    # After a restart, the particles are already graded and the startup is skipped
    any_needs_refinement_startup(semi) || return integrator

    n_rounds = cb.n_startup_rounds
    if isnothing(n_rounds)
        n_rounds = default_n_startup_rounds(semi.systems)
    end

    @trixi_timeit timer() "refinement startup" begin
        apply_refinement!(integrator) do semi, v_ode, u_ode
            refinement_startup!(semi, v_ode, u_ode, n_rounds)
        end
    end

    foreach_system(semi) do system
        set_needs_refinement_startup!(system, false)
    end

    return integrator
end

# Splitting puts new particles into inactive slots of the `SystemBuffer` and merging
# deactivates particles. Without a buffer, refinement would only fail at the first split
# or merge, so check this before the startup.
# This is not checked in the system constructors, so that systems with refinement
# can be used without a buffer when they are never refined (e.g., in unit tests).
function check_refinement_buffers(semi)
    foreach_system(semi) do system
        isnothing(get_refinement(system)) && return

        if !(system.buffer isa SystemBuffer)
            throw(ArgumentError("particle refinement requires a `SystemBuffer`. " *
                                "Pass `buffer_size` to the " *
                                "`$(nameof(typeof(system)))` when using " *
                                "`particle_refinement`."))
        end
    end

    return semi
end

# `condition`
function (refinement_callback::ParticleRefinementCallback)(u, t, integrator)
    (; interval) = refinement_callback

    # Refining after the last time step would change the final solution
    return condition_integrator_interval(integrator, interval, save_final_solution=false)
end

# `affect!`
function (refinement_callback::ParticleRefinementCallback)(integrator)
    # Skip refinement at the final time when using `PeriodicCallback` (`dt` variant)
    if refinement_callback.interval isa AbstractFloat &&
       integrator.t >= integrator.sol.prob.tspan[2]
        return integrator
    end

    @trixi_timeit timer() "refinement" apply_refinement!(refinement!, integrator)

    return integrator
end

# Apply `refinement_function!(semi, v_ode, u_ode)` and update the integrator
function apply_refinement!(refinement_function!, integrator)
    semi = integrator.p.semi
    any(system -> !isnothing(get_refinement(system)), semi.systems) || return integrator

    v_ode, u_ode = integrator.u.x

    length_v = length(v_ode)
    length_u = length(u_ode)

    # Refinement uses the density and pressure to merge particles and to correct
    # the particle properties after shifting (Haftu et al. (2022), Eq. 37).
    # Before the first time step, the summation density is not computed yet.
    # During the simulation, the stored quantities are from the last stage
    # of the previous time step, not from the current positions.
    update_systems_and_nhs(v_ode, u_ode, semi, integrator.t)

    refinement_function!(semi, v_ode, u_ode)

    # Refinement resizes `v_ode` and `u_ode` when new particles don't fit
    # into the existing buffer (see `resize_systems!`).
    if length(v_ode) != length_v || length(u_ode) != length_u
        resize!(integrator, (length(v_ode), length(u_ode)))
    end

    # Recompute all quantities that are stored in the systems (e.g. the pressure),
    # since particles were added, removed and moved.
    # Otherwise, they would be stale until the next update, for example when
    # the `UpdateCallback` comes before this callback.
    update_systems_and_nhs(v_ode, u_ode, semi, integrator.t)

    # Shifting velocities that are only computed in the `UpdateCallback` are not
    # updated above (e.g. `ParticleShiftingTechnique` with `update_everystage=false`).
    foreach_system(semi) do system
        update_shifting_from_callback!(system, shifting_technique(system), v_ode, u_ode,
                                       semi)
    end

    # Tell OrdinaryDiffEq that the solution was modified
    derivative_discontinuity!(integrator, true)

    return integrator
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:ParticleRefinementCallback})
    @nospecialize cb # reduce precompilation time
    print(io, "ParticleRefinementCallback(interval=", (cb.affect!.interval), ")")
end

function Base.show(io::IO,
                   cb::DiscreteCallback{<:Any,
                                        <:PeriodicCallbackAffect{<:ParticleRefinementCallback}})
    @nospecialize cb # reduce precompilation time
    print(io, "ParticleRefinementCallback(dt=", cb.affect!.affect!.interval, ")")
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:ParticleRefinementCallback})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        refinement_cb = cb.affect!
        setup = [
            "interval" => refinement_cb.interval,
            "n_startup_rounds" => isnothing(refinement_cb.n_startup_rounds) ? "auto" :
                                  refinement_cb.n_startup_rounds
        ]
        summary_box(io, "ParticleRefinementCallback", setup)
    end
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any,
                                        <:PeriodicCallbackAffect{<:ParticleRefinementCallback}})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        refinement_cb = cb.affect!.affect!
        setup = [
            "dt" => refinement_cb.interval,
            "n_startup_rounds" => isnothing(refinement_cb.n_startup_rounds) ? "auto" :
                                  refinement_cb.n_startup_rounds
        ]
        summary_box(io, "ParticleRefinementCallback", setup)
    end
end
