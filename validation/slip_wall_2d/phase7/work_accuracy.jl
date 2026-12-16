module SlipWallWorkAccuracy

using TrixiParticles, CSV
using LinearAlgebra: BLAS, dot
using Random: Xoshiro, shuffle!
include("../study.jl")
const S = SlipWallStudy
const V = SlipWallVortex
const TP = TrixiParticles
const NU = 0.01
const C = 10.0
const TIMES = range(0.0, 0.1; length=11)
const GRIDS = (32, 40, 44, 48, 64, 96)
const RATIOS = (1.3, 1.6, 2.0, 2.5)
const CORRECTIONS = (:none, :gradient, :mixed)
const SOLVERS = (:edac, :wcsph)

function problem(k; frozen=false, viscosity_images=true, compression_images=true,
                 shifting=(!frozen), end_time=last(TIMES))
    return V.problem(k.n, k.solver, :continuity, k.correction, NU, C, end_time;
                     h_over_dx=k.ratio, wall_gradient=:none, frozen, shifting,
                     reflect_viscosity=viscosity_images,
                     reflect_continuity=compression_images,
                     reflect_edac=compression_images && k.solver === :edac)
end

function integrate(k)
    setup = @timed problem(k)
    # Reset Linux RSS high-water mark to current RSS before the measured solve.
    reset = S.reset_rss_peak()
    run = @timed V.integrate(setup.value, NU, C, TIMES)
    peak = reset ? S.proc_status("VmHWM") : missing
    sol = run.value
    sol.retcode == TP.SciMLBase.ReturnCode.Success && sol.t ≈ TIMES ||
        error("incomplete solve for $k: $(sol.retcode) through $(last(sol.t))")
    return sol,
           (; setup_seconds=setup.time, seconds=run.time, bytes=run.bytes,
            gc_seconds=run.gctime,
            peak_rss_bytes=ismissing(peak) ? missing :
                           1024parse(Int, first(split(peak))),
            steps=sol.stats.naccept, rejected=sol.stats.nreject, nf=sol.stats.nf,
            nf2=sol.stats.nf2, cpus=S.proc_status("Cpus_allowed_list"))
end

function flow_errors(sol, n)
    series = [V.flow_regions(state.x..., sol.prob.p.semi, t, NU; extra=true)
              for (state, t) in zip(sol.u, sol.t)]
    time_rms(values) = sqrt((sum(abs2, values) - (first(values)^2 + last(values)^2) / 2) /
                            (length(values) - 1))
    row = (; normal=maximum(r -> r.wall.normal, series),
           pressure=maximum(r -> r.wall.pressure, series),
           strip_normal=maximum(r -> r.strip.normal, series),
           strip_pressure=maximum(r -> r.strip.pressure, series),
           velocity=time_rms([r.whole.velocity for r in series]),
           clearance=n * minimum(r -> r.wall.clearance, series))
    row.clearance >= 0 && all(isfinite, row) || error("invalid flow metrics: $row")
    return row
end

function initial_force(k)
    ode = problem(k; frozen=true)
    f = first(ode.p.semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    a = S.accelerations(dv, f, ode.p.semi)
    x = f.initial_condition.coordinates
    ref = V.pressure_force.(eachcol(x))
    masks = V.region_masks(V.distance_to_wall.(x[2, :]), f)
    force(mask) = S.rel_error(a, ref, f.mass, mask)
    return (; force=force(masks.wall), strip_force=force(masks.strip))
end

function rhs_sample(sol)
    v, u = sol.u[6].x
    dv, du = zero(v), zero(u)
    rhs!() = (TP.kick!(dv, v, u, sol.prob.p, sol.t[6]);
              TP.drift!(du, v, u, sol.prob.p, sol.t[6]))
    rhs!()
    return (@elapsed for _ in 1:5
                rhs!()
            end) / 5
end

function screen(out, solver, ratio)
    solver in SOLVERS && ratio in RATIOS || throw(ArgumentError("unknown screen shard"))
    mkpath(out)
    path = joinpath(out, "accuracy_$(solver)_$(ratio).csv")
    ispath(path) && error("use a new path: $path")
    for n in GRIDS, correction in CORRECTIONS
        k = (; n, solver, ratio, correction)
        @info "Phase 7 screen" k
        sol, stats = integrate(k)
        row = (; k..., initial_force(k)..., flow_errors(sol, n)..., stats...,
               rhs_hint=rhs_sample(sol))
        CSV.write(path, [row]; append=isfile(path))
    end
end

function benchmark(out)
    path = joinpath(out, "timings.csv")
    ispath(path) && error("use a new path: $path")
    cases = [(; n=r.n, solver=Symbol(r.solver), ratio=r.ratio,
              correction=Symbol(r.correction))
             for r in CSV.File(joinpath(out, "selected.csv"))]
    !isempty(cases) && allunique(cases) || error("missing or duplicate benchmark cases")
    CSV.write(joinpath(out, "environment.csv"),
              [(; julia=string(VERSION),
                pointneighbors=string(pkgversion(TP.PointNeighbors)),
                cpu=Sys.cpu_info()[1].model,
                cpus=S.proc_status("Cpus_allowed_list"), threads=Threads.nthreads(),
                blas_threads=BLAS.get_num_threads(), timers=TP.timeit_debug_enabled(),
                horizon=last(TIMES), saved_times=length(TIMES))])
    for solver in SOLVERS, correction in CORRECTIONS
        integrate((; n=16, solver, ratio=2.0, correction))
    end
    rng = Xoshiro(1420)
    for rep in 1:5, k in shuffle!(rng, cases)
        @info "Phase 7 timed solve" rep k
        GC.gc()
        sol, stats = integrate(k)
        row = (; k..., rep, stats..., flow_errors(sol, k.n)...)
        CSV.write(path, [row]; append=isfile(path))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    using LinearAlgebra: BLAS
    Threads.nthreads() == BLAS.get_num_threads() == 1 ||
        error("use one Julia and BLAS thread")
    length(ARGS) >= 2 ||
        error("usage: work_accuracy.jl output_directory screen solver ratio | output_directory timing")
    SlipWallWorkAccuracy.TP.disable_debug_timings()
    if length(ARGS) == 4 && ARGS[2] == "screen"
        SlipWallWorkAccuracy.screen(ARGS[1], Symbol(ARGS[3]), parse(Float64, ARGS[4]))
    elseif length(ARGS) == 2 && ARGS[2] == "timing"
        SlipWallWorkAccuracy.benchmark(ARGS[1])
    else
        error("unknown invocation")
    end
end
