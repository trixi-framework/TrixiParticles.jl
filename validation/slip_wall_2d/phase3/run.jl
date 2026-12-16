module SlipWallPhase3

using TrixiParticles, CSV
using LinearAlgebra: BLAS, dot, norm
using Statistics: mean
using Random: Xoshiro, shuffle!
include("../study.jl")
const S = SlipWallStudy
const V = SlipWallVortex
const TP = TrixiParticles
const METHODS = (:fixed, :dynamic, :affine, :mirrored, :mirrored_affine, :continuity)

function problem(n, mode; seed=nothing, frozen=false, t_end=0.1)
    mode in METHODS || throw(ArgumentError("unknown method: $mode"))
    continuity = mode === :continuity
    return V.problem(n, :wcsph, continuity ? :continuity : :summation,
                     :gradient, 0.01, 10.0, t_end; frozen, seed, wall_gradient=:none,
                     reflect_viscosity=true, reflect_continuity=continuity,
                     dynamic_mass=mode === :dynamic,
                     reflect_summation=mode in (:mirrored, :mirrored_affine),
                     pressure_order=mode in (:affine, :mirrored_affine) ? 1 : 0)
end

function integrate(n, mode; seed=nothing, tight=false, t_end=0.1, setup=problem)
    ode = setup(n, mode; seed, t_end)
    times = range(0.0, t_end; length=round(Int, 100t_end) + 1)
    result = @timed V.integrate(ode, 0.01, 10.0, times;
                                dt_factor=tight ? 0.5 : 1.0, tol_factor=tight ? 0.1 : 1.0)
    sol = result.value
    sol.retcode == TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete solve for $mode/$n: $(sol.retcode) through $(last(sol.t))")
    return sol,
           (; seconds=result.time, bytes=result.bytes, steps=sol.stats.naccept,
            rejected=sol.stats.nreject)
end

function moving(n, mode; seed=nothing, tight=false, t_end=0.1, setup=problem)
    sol, stats = integrate(n, mode; seed, tight, t_end, setup)
    semi = sol.prob.p.semi
    f, w = semi.systems
    metrics, history = S.moving_measurements(sol, (; geometry=:wall, nu=0.01))
    metric(region, field,
           stat) = only(r.value
                        for r in metrics
                        if
                        (r.region, r.metric, r.statistic) == (region, field, stat))
    minrho, max_volume = Inf, 0.0
    pressure_bias = Float64[]
    for (state, t) in zip(sol.u, sol.t)
        v, u = state.x
        TP.update_systems_and_nhs(v, u, semi, t)
        GC.@preserve v u begin
            coords = TP.wrap_u(u, f, semi)
            density = TP.current_density(TP.wrap_v(v, f, semi), f)
            model = w.boundary_model
            minrho = min(minrho, minimum(density), minimum(model.cache.density))
            max_volume = max(max_volume, maximum(f.mass ./ density),
                             maximum(model.hydrodynamic_mass ./ model.cache.density))
            exact = [V.pressure(x, t, 0.01) for x in eachcol(coords)]
            push!(pressure_bias, dot(f.mass, f.pressure - exact) / sum(f.mass))
        end
    end
    clearance = minimum(r.clearance for r in history) * n
    minrho > 0 && isfinite(max_volume) || error("invalid sampled density or volume")
    clearance >= 0 || error("wall crossing")
    return (; n, mode, seed=something(seed, 0), tight, t_end, stats...,
            velocity=metric(:whole, :velocity, :time_rms),
            pressure_rms=metric(:whole, :pressure, :time_rms),
            normal=metric(:wall, :normal, :peak), pressure=metric(:wall, :pressure, :peak),
            strip_normal=metric(:strip, :normal, :peak),
            strip_pressure=metric(:strip, :pressure, :peak),
            interior=metric(:interior, :velocity, :time_rms), clearance, minrho, max_volume,
            pressure_drift=last(pressure_bias)-first(pressure_bias),
            pressure_bias_peak=maximum(abs, pressure_bias))
end

function frozen(n, mode)
    ode = problem(n, mode; frozen=true)
    semi = ode.p.semi
    f, w = semi.systems
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    production = S.accelerations(dv, f, semi)
    phase!(fn) =
        TP.foreach_system_wrapped(semi, v, u) do system, vs, us
            fn(system, vs, us, v, u, semi, 0.0)
        end
    TP.predict_dummy_mass!(w, u, semi)
    phase!(TP.update_quantities!)
    rho = () -> TP.current_density(TP.wrap_v(v, f, semi), f)
    raw = copy(rho())
    predicted = TP.needs_boundary_density_prediction(w, semi)
    TP.predict_boundary_densities!(semi, v, u, 0.0)
    provisional = predicted ? copy(w.boundary_model.cache.density) : nothing
    phase!(TP.update_density_correction_values!)
    shepard = get(f.cache, :kernel_correction_coefficient, nothing)
    coefficient = isnothing(shepard) ? nothing : copy(shepard)
    phase!(TP.update_density_correction!)
    corrected = copy(rho())
    phase!(TP.update_pressure!)
    phase!(TP.update_boundary_interpolation!)
    phase!(TP.update_gradient_correction!)

    # Evaluate the production pair forces on the reconstructed state, then
    # replay with exact fluid and/or dummy pressures at the same volumes.
    fill!(dv, 0)
    TP.system_interaction!(dv, v, u, semi)
    a = S.accelerations(dv, f, semi)
    isapprox(a, production; rtol=1e-12, atol=1e-12) ||
        error("reconstruction replay changed the force")
    forces = S.replay_forces(v, u, semi, 0.01, a)

    x = f.initial_condition.coordinates
    d = V.distance_to_wall.(x[2, :])
    wd = abs.(V.distance_to_wall.(w.coordinates[2, :]))
    exact = V.pressure_force.(eachcol(x))
    masks = V.region_masks(d, f)
    wall_fit = get(w.boundary_model.cache, :pressure_affine_used, nothing)
    relative = [(; n, mode, region, replay, force=S.rel_error(value, exact, f.mass, mask))
                for (region, mask) in pairs(masks) for (replay, value) in forces]

    function summarize_layers(distances, fluid)
        model = w.boundary_model
        layer = floor.(Int, n .* distances) .+ 1
        count_layers = fluid ? min(5, maximum(layer)) : maximum(layer)
        rho_ref = if fluid
            f.initial_condition.density
        else
            [TP.inverse_state_equation(f.state_equation, V.pressure(z, 0.0, 0.01))
             for z in eachcol(w.coordinates)]
        end
        coords = fluid ? x : w.coordinates
        p_ref = [V.pressure(z, 0.0, 0.01) for z in eachcol(coords)]
        r, p = fluid ? (corrected, f.pressure) : (model.cache.density, model.pressure)
        # Means reveal systematic row bias and the RMS retains tangential variation.
        return [begin
                    mask = layer .== j
                    weight = fluid ? f.mass[mask] : ones(count(mask))
                    rms(q) = S.rms(q[mask], weight)
                    avg(q) = mean(q[mask])
                    (; n, mode, region=fluid ? :fluid : :dummy, layer=j, replay,
                     distance=avg(distances), count=count(mask),
                     raw_density=fluid ? avg(raw) : missing,
                     raw_rms=fluid ? rms(raw-rho_ref) : missing,
                     provisional=fluid || isnothing(provisional) ? missing :
                                 avg(provisional),
                     provisional_rms=fluid || isnothing(provisional) ? missing :
                                     rms(provisional-rho_ref),
                     shepard=fluid && !isnothing(coefficient) ? avg(coefficient) : missing,
                     density=avg(r), density_rms=rms(r-rho_ref),
                     pressure=avg(p), pressure_rms=rms(p-p_ref),
                     force_rms=fluid ? rms(norm.(value-exact)) : missing,
                     affine_fraction=fluid || isnothing(wall_fit) ? missing :
                                     mean(wall_fit[mask]))
                end
                for j in 1:count_layers
                for (replay, value) in (fluid ? forces : (first(forces),))]
    end
    layers = vcat(summarize_layers(d, true), summarize_layers(wd, false))
    fill!(dv, 0)
    TP.interact!(dv, v, u, f, f, semi)
    internal = S.accelerations(dv, f, semi)
    fill!(dv, 0)
    TP.interact!(dv, v, u, f, w, semi)
    boundary = S.accelerations(dv, f, semi)
    isapprox(internal + boundary, a; rtol=1e-12, atol=1e-12) ||
        error("force partition changed the result")
    scale = sum(f.mass .* norm.(exact))
    internal_balance = norm(sum(f.mass .* internal))/scale
    wall_tangent = abs(sum(f.mass .* first.(boundary)))/scale
    wall_normal = abs(sum(f.mass .* last.(boundary)))/scale
    return relative, layers, (; n, mode, internal_balance, wall_tangent, wall_normal)
end

function timing(path, grids; repetitions=5)
    isfile(path) && error("use a fresh path: $path")
    Threads.nthreads() == BLAS.get_num_threads() == 1 ||
        error("use one Julia and BLAS thread")
    for mode in METHODS
        integrate(16, mode; t_end=0.02)
    end
    for n in grids
        order = collect(METHODS)
        rng = Xoshiro(1420+n)
        for rep in 1:repetitions, mode in shuffle!(rng, order)
            GC.gc()
            sol, stats = integrate(n, mode)
            rows = [V.measure_flow(state.x..., sol.prob.p.semi, t, 0.01)
                    for (state, t) in zip(sol.u, sol.t)]
            row = (; n, mode, rep, stats...,
                   normal=maximum(r.wall_normal_error for r in rows),
                   pressure=maximum(r.wall_pressure_error for r in rows),
                   clearance=n*minimum(r.clearance for r in rows))
            CSV.write(path, [row]; append=isfile(path))
        end
    end
end

function column(n, solver, order, condition)
    condition in (:gravity, :accelerating, :affine) ||
        throw(ArgumentError("unknown column condition"))
    dx = 1/n
    wall_acceleration = condition === :accelerating ? 0.4 : 0.0
    gravity = condition === :affine ? 0.0 : -0.6
    effective = gravity - wall_acceleration
    displacement(t) = wall_acceleration * t^2 / 2
    motion = condition === :accelerating ?
             PrescribedMotion((x, t) -> x + SVector(0, displacement(t)), t -> true) :
             nothing
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true), n_layers=6)
    c = 10.0
    eos = StateEquationCole(; sound_speed=c, reference_density=1.0, exponent=1)
    # Hydrostatic balance with rho=1 for EDAC and the linear Cole EOS for WCSPH.
    function exact(x, t)
        z = x[2]-displacement(t)-0.5
        condition === :affine && return 0.2 + 0.3x[1] + 0.4z
        return solver === :edac ? effective*z : c^2*expm1(effective*z/c^2)
    end
    p0(x) = exact(x, 0.0)
    density(x) = solver === :edac ? 1.0 : TP.inverse_state_equation(eos, p0(x))
    ic = InitialCondition(; coordinates=tank.fluid.coordinates, density, pressure=p0,
                          particle_spacing=dx)
    common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=2.5dx,
              gradient_correction=GradientCorrection(),
              density_calculator=ContinuityDensity(),
              acceleration=(0.0, gravity),
              pressure_acceleration=TP.inter_particle_averaged_pressure)
    fluid = solver === :edac ?
            EntropicallyDampedSPHSystem(ic; sound_speed=c, alpha=0.0, common...) :
            WeaklyCompressibleSPHSystem(ic; state_equation=eos, common...)
    model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                        gradient_correction=nothing,
                                        boundary_density_calculator=AdamiPressureExtrapolation(reconstruction_order=order))
    wall = WallBoundarySystem(tank.boundary, model; prescribed_motion=motion)
    box = PeriodicBox(min_corner=(0.0, -0.75), max_corner=(1.0, 1.75))
    semi = Semidiscretization(fluid, wall; parallelization_backend=SerialBackend(),
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
    ode = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    return ode, exact, displacement, wall_acceleration
end

function column_measurement(n, solver, order, condition)
    ode, exact, displacement, acceleration = column(n, solver, order, condition)
    semi = ode.p.semi
    f, w = semi.systems
    model = w.boundary_model
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    sampled = model.cache.volume .> eps()
    if condition === :affine # an affine field cannot be extended across the x seam
        sampled .&= (5/n .< w.coordinates[1, :] .< 1-5/n)
    end
    used = get(model.cache, :pressure_affine_used, nothing)
    fit = isnothing(used) ? 0 : count(used .& sampled)
    err = model.pressure - [exact(z, 0.0) for z in eachcol(w.coordinates)]
    wall_rms = sqrt(mean(abs2, err[sampled]))
    accepted_rms = fit == 0 ? missing : sqrt(mean(abs2, err[used .& sampled]))
    balance = sqrt(mean(sum(abs2, a-SVector(0, acceleration))
                        for a in S.accelerations(dv, f, semi)))
    if condition === :affine
        return (; n, solver, order, condition, wall_rms, accepted_rms, fit,
                sampled=count(sampled),
                balance, velocity=missing, pressure=missing, clearance=missing,
                pressure_drift=missing)
    end
    times = range(0.0, 0.1; length=11)
    sol = V.integrate(ode, 0.01, 10.0, times)
    sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete column solve")
    results = map(sol.u, sol.t) do state, t
        vs, us = state.x
        TP.update_systems_and_nhs(vs, us, semi, t)
        GC.@preserve vs us begin
            vf = TP.wrap_v(vs, f, semi)
            coords = TP.wrap_u(us, f, semi)
            dp = TP.current_pressure(vf, f) - [exact(z, t) for z in eachcol(coords)]
            bias = dot(f.mass, dp)/sum(f.mass)
            ve = [norm(TP.current_velocity(vf, f, i)-SVector(0, acceleration*t))
                  for i in eachindex(f.mass)]
            clearance = n*minimum(V.distance_to_wall.(coords[2, :] .- displacement(t)))
            return (; velocity=S.rms(ve, f.mass), pressure=S.rms(dp .- bias, f.mass), bias,
                    clearance)
        end
    end
    return (; n, solver, order, condition, wall_rms, accepted_rms, fit,
            sampled=count(sampled), balance,
            velocity=maximum(r.velocity for r in results),
            pressure=maximum(r.pressure for r in results),
            clearance=minimum(r.clearance for r in results),
            pressure_drift=(last(results).bias-first(results).bias))
end

function columns(path, grids)
    isfile(path) && error("use a fresh path: $path")
    for n in grids, solver in (:edac, :wcsph),
        condition in (:affine, :gravity, :accelerating), order in (0, 1)
        @info "Phase 3 column" n solver condition order
        row = column_measurement(n, solver, order, condition)
        CSV.write(path, [row]; append=isfile(path))
    end
end

function campaign(path, phase, modes, grids)
    isfile(path) && error("use a fresh path: $path")
    for n in grids, mode in modes
        @info "Phase 3" phase mode n
        if phase === :frozen
            force, layers, balance = frozen(n, mode)
            layer_path = replace(path, r"\.csv$" => "_layers.csv")
            layer_path != path || error("use a .csv path")
            CSV.write(layer_path, layers; append=isfile(layer_path))
            balance_path = replace(path, r"\.csv$" => "_balance.csv")
            CSV.write(balance_path, [balance]; append=isfile(balance_path))
            rows = force
        else
            phase in (:moving, :tight, :stress) || error("unexpected phase")
            seed = phase === :stress ? 1234 : nothing
            rows = [moving(n, mode; seed, tight=phase===:tight,
                           t_end=phase===:stress ? 0.3 : 0.1)]
        end
        CSV.write(path, rows; append=isfile(path))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 4 || error("usage: run.jl path.csv phase mode|all N [N ...]")
    phase = Symbol(ARGS[2])
    grids = parse.(Int, ARGS[4:end])
    if phase === :timing
        ARGS[3] == "all" || error("timing requires all")
        SlipWallPhase3.timing(ARGS[1], grids)
    elseif phase === :column
        ARGS[3] == "all" || error("column requires all")
        SlipWallPhase3.columns(ARGS[1], grids)
    else
        modes = ARGS[3] == "all" ? SlipWallPhase3.METHODS : (Symbol(ARGS[3]),)
        SlipWallPhase3.campaign(ARGS[1], phase, modes, grids)
    end
end
