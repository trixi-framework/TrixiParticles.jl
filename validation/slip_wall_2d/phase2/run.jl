module SlipWallPhase2

using TrixiParticles, CSV
using LinearAlgebra: BLAS, norm
using Random: Xoshiro, shuffle!
include("../slip_wall_vortex.jl")
const V = SlipWallVortex
const TP = TrixiParticles

function switches(solver, variant)
    edac = solver === :edac
    combined = variant in (:compression, :compression_diffusion, :all)
    return (; reflect_viscosity=variant !== :periodic,
            reflect_continuity=combined || variant === :density_only,
            reflect_edac=edac && (combined || variant === :edac_only),
            reflect_diffusion=variant in (:diffusion, :compression_diffusion, :all),
            limit_normal_shift=variant in (:shift, :all))
end

function problem(n, solver, variant, seed; t_end=0.1, kwargs...)
    return V.problem(n, solver, :continuity, :gradient, 0.01, 10.0, t_end;
                     geometry=variant===:periodic ? :periodic : :wall,
                     wall_gradient=:none, seed=iszero(seed) ? nothing : seed,
                     switches(solver, variant)..., kwargs...)
end

function rates(ode, field)
    semi = ode.p.semi
    fluid = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    GC.@preserve v dv begin
        vf = TP.wrap_v(v, fluid, semi)
        for (i, x) in enumerate(eachcol(fluid.initial_condition.coordinates))
            vf[1:2, i] .= field(x)
        end
        TP.kick!(dv, v, u, ode.p, 0.0)
        return Array(TP.wrap_v(dv, fluid, semi))
    end
end

function manufactured(n, solver, variant, seed)
    ode = problem(n, solver, variant, seed; shifting=false, constant_pressure=0.0,
                  delta=0.0, alpha=0.0)
    fluid = first(ode.p.semi.systems)
    coords = fluid.initial_condition.coordinates
    x = eachcol(coords)
    mask, _ = V.regions(coords, fluid)
    ref = [-2pi*(cospi(2z[1])+0.5cospi(2z[2])) for z in x]
    comp = rates(ode, z->SVector(sinpi(2z[1]), 0.5sinpi(2z[2])))
    divfree = rates(ode, z->V.velocity(z, 0.0, 0.01))
    const_flow = rates(ode, _ -> SVector(1.0, 0.0))
    # Compatible with the lower plane. Exclude both seams for periodic data.
    affine = rates(ode, z->SVector(1+z[1], 0.5z[2]))
    safe = [5/n < z[1] < 1-5/n && (variant===:periodic ? 5/n < z[2] < 1-5/n : z[2]<5/n)
            for z in x]
    rel(r) = norm(r[mask]-ref[mask])/norm(ref[mask])
    return (; n, solver, variant, seed, wall=rel(comp[end, :]),
            pressure=solver===:edac ? rel(comp[3, :] ./ 100) : missing,
            coupling=solver===:edac ? maximum(abs, comp[3, :] ./ 100-comp[end, :]) :
                     missing,
            affine=maximum(abs, affine[end, safe] .+ 1.5),
            constant_rms=norm(const_flow[end, mask])/sqrt(count(mask)),
            divergence_rms=norm(divfree[end, mask])/sqrt(count(mask)))
end

function diffusion(n, solver, variant, seed)
    ode = problem(n, solver, variant, seed; frozen=true)
    fluid = first(ode.p.semi.systems)
    coords = fluid.initial_condition.coordinates
    mask, _ = V.regions(coords, fluid)
    dv = rates(ode, _ -> SVector(0.0, 0.0))
    edac = solver===:edac
    h = TP.initial_smoothing_length(fluid)
    coef = edac ? fluid.nu_edac : fluid.density_diffusion.delta*10h
    exact = [-16pi^2*coef*V.pressure(z, 0.0, 0.01)/(edac ? 1 : 100)
             for z in eachcol(coords)]
    err = dv[3, :]-exact
    rel = V.relative_l2(abs2.(err), abs2.(exact), fluid.mass, mask)
    return (; n, solver, variant, seed, coefficient=coef, wall=rel)
end

function moving(n, solver, variant, seed, tight; t_end=0.1)
    ode = problem(n, solver, variant, seed; t_end)
    times = range(0.0, t_end; length=round(Int, 100t_end) + 1)
    sol = V.integrate(ode, 0.01, 10.0, times; dt_factor=tight ? 0.5 : 1.0,
                      tol_factor=tight ? 0.1 : 1.0)
    sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete solve: $(sol.retcode) through $(last(sol.t))")
    rows = [V.flow_regions(state.x..., ode.p.semi, t, 0.01; extra=true,
                           periodic=variant===:periodic)
            for (state, t) in zip(sol.u, sol.t)]
    all(r -> r.wall.clearance >= 0, rows) || error("negative sampled wall clearance")
    peak(f) = maximum(f, rows)
    function rms(f)
        v = abs2.(f.(rows))
        return sqrt((sum(v)-(first(v)+last(v))/2)/(length(v)-1))
    end
    return (; n, solver, variant, seed, tight, steps=sol.stats.naccept,
            rejected=sol.stats.nreject,
            velocity=rms(r->r.whole.velocity), pressure_rms=rms(r->r.whole.pressure),
            normal=peak(r->r.wall.normal), pressure=peak(r->r.wall.pressure),
            strip_normal=peak(r->r.strip.normal), strip_pressure=peak(r->r.strip.pressure),
            interior=rms(r->r.interior.velocity),
            clearance=n*minimum(r.wall.clearance for r in rows))
end

function benchmark(path, n; repetitions=5)
    isfile(path) && error("use a fresh path: $path")
    Threads.nthreads() == BLAS.get_num_threads() == 1 ||
        error("use one Julia and BLAS thread")
    solvers = (:wcsph, :edac)
    variants = (:baseline, :compression, :compression_diffusion, :all)
    # Warm the RHS, initial setup and solver specializations; only time integration.
    function advance(n, solver, variant)
        ode = problem(n, solver, variant, 0)
        times = range(0.0, 0.1; length=11)
        GC.gc()
        timing = @timed V.integrate(ode, 0.01, 10.0, times)
        sol = timing.value
        sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
            error("incomplete solve")
        flow = [V.measure_flow(state.x..., ode.p.semi, t, 0.01)
                for (state, t) in zip(sol.u, sol.t)]
        return (; n, solver, variant, seconds=timing.time, bytes=timing.bytes,
                steps=sol.stats.naccept,
                normal=maximum(r -> r.wall_normal_error, flow),
                pressure=maximum(r -> r.wall_pressure_error, flow),
                clearance=n*minimum(r -> r.clearance, flow))
    end
    cases = vec(collect(Iterators.product(solvers, variants)))
    for (solver, variant) in cases
        advance(16, solver, variant)
    end
    rng = Xoshiro(1420)
    for rep in 1:repetitions
        for (solver, variant) in shuffle!(rng, cases)
            row = advance(n, solver, variant)
            CSV.write(path, [(; rep, row...)]; append=isfile(path))
        end
    end
end

function campaign(path, solver, phase, ns)
    isfile(path) && error("use a fresh path: $path")
    singles = solver===:edac ? (:density_only, :edac_only) : ()
    variants = if phase===:operators
        (:baseline, :periodic, :compression, singles...)
    elseif phase===:diffusion
        (:baseline, :periodic, :diffusion)
    elseif phase in (:controls, :controls_tight)
        (:periodic, :diffusion, :shift, singles...)
    elseif phase in (:core, :jitter, :tight, :stress)
        (:baseline, :compression, :compression_diffusion, :all)
    else
        throw(ArgumentError("unknown phase $phase"))
    end
    seeds = phase === :jitter ? (1234, 5678, 9012) :
            phase === :operators ? (0, 1234, 5678, 9012) :
            phase === :stress ? (1234,) : (0,)
    for n in ns, variant in variants, seed in seeds
        @info "Phase 2" n solver phase variant seed
        row = if phase === :operators
            manufactured(n, solver, variant, seed)
        elseif phase === :diffusion
            diffusion(n, solver, variant, seed)
        else
            moving(n, solver, variant, seed, phase in (:tight, :controls_tight);
                   t_end=phase === :stress ? 0.3 : 0.1)
        end
        all(x->!(x isa AbstractFloat) || isfinite(x), row) || error("nonfinite metrics")
        CSV.write(path, [row]; append=isfile(path))
    end
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)>=4 || error("usage: run.jl output.csv solver phase N [N ...]")
    if ARGS[3] == "timing"
        length(ARGS)==4 && ARGS[2]=="both" || error("use output.csv both timing N")
        SlipWallPhase2.benchmark(ARGS[1], parse(Int, ARGS[4]))
    else
        SlipWallPhase2.campaign(ARGS[1], Symbol(ARGS[2]), Symbol(ARGS[3]),
                                parse.(Int, ARGS[4:end]))
    end
end
