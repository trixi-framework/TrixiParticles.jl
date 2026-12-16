# Warmed RHS costs on one pinned CPU and the SignedDistanceField sampling check.
include("run.jl")
using .SlipWallPhase5: SlipWallPhase5 as P5
using CSV
using LinearAlgebra: BLAS
using Statistics: median, quantile

function run(out)
    Threads.nthreads()==BLAS.get_num_threads()==1 || error("use one Julia and BLAS thread")
    ispath(joinpath(out, "rhs_timing.csv")) && error("use a fresh path")
    mkpath(out)
    rows = NamedTuple[]
    for (case, n, kinds) in ((:channel, 48, (:planar, :geometry, :rotated)),
         (:disk, 32, (:ordinary, :geometry)))
        for kind in kinds
            ode = case===:channel ? first(P5.vortex_setup(n, :edac, kind, 2, 10.0)) :
                  first(P5.shell_setup(n, kind, false))
            v, u = ode.u0.x
            dv = zero(v)
            ode.p.semi.update_callback_used[] = true
            kick() = P5.TP.kick!(dv, v, u, ode.p, 0.0)
            kick()
            kick()
            for rep in 1:7
                dt = @elapsed for _ in 1:20
                    kick()
                end
                push!(rows, (; case, n, kind, rep, seconds=dt/20))
            end
        end
    end
    CSV.write(joinpath(out, "rhs_timing.csv"), rows)
    P5.sampled_radius(1.0, 8)
    samples = [P5.sampled_radius(1.0, n) for n in (16, 24, 32, 48, 64)]
    CSV.write(joinpath(out, "sdf.csv"), samples)
end

length(ARGS)==1 || error("usage: benchmark.jl output_directory")
run(only(ARGS))
