# Timed counterfactual RHS calls on the same reflected-compression snapshots.
include("work_accuracy.jl")
using .SlipWallWorkAccuracy: SlipWallWorkAccuracy as W
using CSV
using LinearAlgebra: BLAS
using Random: Xoshiro, shuffle!

const TP = W.TP
const TO = TP.TimerOutputs
const VARIANTS = ((:full, true, true, true), (:no_viscous_images, false, true, true),
                  (:no_compression_images, true, false, true),
                  (:no_images, false, false, true),
                  (:no_shift, true, true, false))

function snapshot(k)
    ode = W.problem(k; end_time=0.01)
    sol = W.V.integrate(ode, W.NU, W.C, range(0.0, 0.01; length=11))
    TP.SciMLBase.successful_retcode(sol) && last(sol.t) == 0.01 ||
        error("snapshot solve failed")
    return last(sol.u)
end

function evaluator(k, state, viscosity_images, compression_images, shifting)
    ode = W.problem(k; viscosity_images, compression_images, shifting)
    ode.p.semi.update_callback_used[] = true
    v, u = ode.u0.x
    copyto!(v, state.x[1])
    copyto!(u, state.x[2])
    dv, du = zero(v), zero(u)
    return () -> (TP.kick!(dv, v, u, ode.p, 0.01); TP.drift!(du, v, u, ode.p, 0.01))
end

function batch(rhs!)
    result = @timed for _ in 1:5
        rhs!()
    end
    return (; rhs_ms=200result.time, bytes=(result.bytes/5))
end

section(timer, label) = haskey(timer.inner_timers, label) ? TO.time(timer[label])/5e6 : 0.0

function run(out)
    Threads.nthreads() == BLAS.get_num_threads() == 1 ||
        error("use one Julia and BLAS thread")
    ispath(out) && error("use a fresh directory")
    mkpath(out)
    rng = Xoshiro(1421)
    times, stages = NamedTuple[], NamedTuple[]
    for n in (64, 128, 256), solver in W.SOLVERS
        @info "Phase 7 snapshot profile" n solver
        k = (; n, solver, ratio=2.5, correction=:gradient)
        TP.disable_debug_timings()
        state = snapshot(k)
        evaluators = [(name, evaluator(k, state, viscosity, compression, shifting))
                      for (name, viscosity, compression, shifting) in VARIANTS]
        for (_, rhs!) in evaluators
            rhs!()
            batch(rhs!)
        end
        for rep in 1:5, (variant, rhs!) in shuffle!(rng, evaluators)
            push!(times, (; n, solver, variant, rep, batch(rhs!)...))
        end
        CSV.write(joinpath(out, "samples.csv"), times)
        TP.enable_debug_timings()
        for (variant, rhs!) in evaluators
            rhs!()
            TP.reset_timer!(TP.timer())
            batch(rhs!)
            kick = TP.timer()["kick!"]
            updates = kick["update systems and nhs"]
            pairs = kick["system interaction"]
            push!(stages,
                  (; n, solver, variant, pre_pair_ms=TO.time(updates)/5e6,
                   search_ms=section(updates, "update nhs"),
                   pressure_ms=section(updates, "compute boundary pressure"),
                   correction_ms=section(updates, "compute correction matrix"),
                   shifting_ms=section(updates, "update shifting"),
                   fluid_pair_ms=section(pairs, "fluid1-fluid1"),
                   wall_pair_ms=section(pairs, "fluid1-boundary2")))
        end
        CSV.write(joinpath(out, "stages.csv"), stages)
    end
end

length(ARGS) == 1 || error("usage: profile_images.jl fresh_output_directory")
run(only(ARGS))
