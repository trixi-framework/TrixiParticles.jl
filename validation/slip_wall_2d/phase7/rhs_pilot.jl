# Paired serial/threaded RHS measurements on identical Phase 4 vortex states.
include("../phase4/run.jl")
using .SlipWallPhase4: SlipWallPhase4 as P4
using CSV
using LinearAlgebra: BLAS
using Random: Xoshiro, shuffle!
using Statistics: median, quantile

const TP = P4.TP
const TO = TP.TimerOutputs
const REPEATS = 10
const SNAPSHOT_TIME = 0.01

function prepare(k, state, backend)
    ode = P4.problem(k; backend)
    ode.p.semi.update_callback_used[] = true
    v, u = ode.u0.x
    copyto!(v, state.x[1])
    copyto!(u, state.x[2])
    dv, du = zero(v), zero(u)
    function evaluate!()
        TP.kick!(dv, v, u, ode.p, SNAPSHOT_TIME)
        TP.drift!(du, v, u, ode.p, SNAPSHOT_TIME)
    end
    evaluate!()
    return evaluate!, dv, du
end

function measure(evaluate!)
    timing = @timed for _ in 1:REPEATS
        evaluate!()
    end
    return (; seconds=(timing.time/REPEATS), bytes=(timing.bytes/REPEATS))
end

function cpu_affinity()
    Sys.islinux() && isfile("/proc/self/status") || return missing
    status = readlines("/proc/self/status")
    line = findfirst(s -> startswith(s, "Cpus_allowed_list:"), status)
    isnothing(line) && return missing
    return strip(split(status[line], ':'; limit=2)[2])
end

function pilot(out)
    Threads.nthreads() >= 2 && BLAS.get_num_threads() == 1 ||
        error("use at least two Julia threads and one BLAS thread")
    ispath(out) && error("use a fresh output directory")
    mkpath(out)
    TP.disable_debug_timings()
    samples, summary, profile = NamedTuple[], NamedTuple[], NamedTuple[]
    evaluators = []
    backends = (; serial=P4.SerialBackend(), static=TP.ThreadsStaticBackend(),
                polyester=TP.PolyesterBackend())
    cases = collect(Iterators.product((32, 64, 128), P4.SOLVERS, P4.GEOMETRIES))
    rng = Xoshiro(1420)
    for (n, solver, geometry) in vec(cases)
        k = P4.settings(n, solver, geometry, :fixed; end_time=SNAPSHOT_TIME)
        ode = P4.problem(k)
        sol = P4.V.integrate(ode, P4.NU, k.c, (0.0, SNAPSHOT_TIME))
        TP.SciMLBase.successful_retcode(sol) && last(sol.t) == SNAPSHOT_TIME ||
            error("snapshot solve failed")
        state = last(sol.u)
        prepared = map(backend -> prepare(k, state, backend), backends)
        serial, ds, us = prepared.serial
        push!(evaluators, (; n, solver, geometry, serial))
        serial_kick, serial_drift = Array(ds), Array(us)
        deltas = map(prepared) do (_, dv, du)
            kick, drift = Array(dv), Array(du)
            isapprox(serial_kick, kick; atol=1e-10, rtol=1e-10) &&
            isapprox(serial_drift, drift; atol=1e-10, rtol=1e-10) ||
                error("backend mismatch at $n/$solver/$geometry")
            (; max_kick_delta=maximum(abs, serial_kick - kick),
             max_drift_delta=maximum(abs, serial_drift - drift))
        end
        # Warm the timed wrapper as well, then compare backends in randomized blocks.
        foreach(e -> measure(first(e)), prepared)
        group = (; n, solver, geometry, threads=Threads.nthreads())
        times = map(_ -> Float64[], backends)
        for rep in 1:5, backend in shuffle!(rng, collect(keys(backends)))
            result = measure(first(prepared[backend]))
            push!(times[backend], result.seconds)
            push!(samples, (; group..., rep, backend, deltas[backend]..., result...))
        end
        for (backend, seconds) in pairs(times)
            speedup = times.serial ./ seconds
            push!(summary,
                  (; group..., backend, deltas[backend]...,
                   rhs_ms=1000median(seconds), speedup=median(speedup),
                   speedup_q25=quantile(speedup, 0.25),
                   speedup_q75=quantile(speedup, 0.75)))
        end
    end
    CSV.write(joinpath(out, "rhs_samples.csv"), samples)
    CSV.write(joinpath(out, "rhs_summary.csv"), summary)

    # Instrumented timings are collected separately from the wall-clock samples.
    TP.enable_debug_timings()
    for (; n, solver, geometry, serial) in evaluators
        n == 128 || continue
        serial()
        TP.reset_timer!(TP.timer())
        for _ in 1:REPEATS
            serial()
        end
        kick = TP.timer()["kick!"]
        updates = kick["update systems and nhs"]
        pairs = kick["system interaction"]
        push!(profile,
              (; n, solver, geometry, update_ms=TO.time(updates)/REPEATS/1e6,
               nhs_ms=TO.time(updates["update nhs"])/REPEATS/1e6,
               pairs_ms=TO.time(pairs)/REPEATS/1e6,
               shifting_ms=TO.time(updates["update shifting"])/REPEATS/1e6,
               correction_ms=TO.time(updates["compute correction matrix"])/REPEATS/1e6))
        open(joinpath(out, "profile_$(solver)_$(geometry).txt"), "w") do io
            TP.print_timer(io, TP.timer())
        end
    end
    CSV.write(joinpath(out, "rhs_profile.csv"), profile)
    CSV.write(joinpath(out, "environment.csv"),
              [(; julia=string(VERSION),
                pointneighbors=string(pkgversion(TP.PointNeighbors)),
                cpu=Sys.cpu_info()[1].model,
                threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
                cpu_affinity=cpu_affinity())])
end

length(ARGS) == 1 || error("usage: rhs_pilot.jl fresh_output_directory")
pilot(only(ARGS))
