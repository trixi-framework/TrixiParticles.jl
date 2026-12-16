module SlipWallDevelopment

using TrixiParticles, CSV
using LinearAlgebra: BLAS
using Random: Xoshiro, shuffle!
include("study.jl")
const S = SlipWallStudy
const V = SlipWallVortex
const TP = TrixiParticles

function config(n, solver; mode=:continuity, gradient=:gradient, wall_gradient=:none,
                wall_depth=1, ratio=2.5, reflect=true, dynamic=false, diffusion=:standard,
                t_end=0.1, tight=false, seed=0)
    # Scaling the dimensionless strength with h makes the numerical diffusion
    # coefficient O(h²), while matching the standard coefficient at h=2.5/32.
    scale = if diffusion === :scaled
        min(1.0, ratio/n / (2.5/32))
    elseif diffusion === :half
        0.5
    elseif diffusion === :quarter
        0.25
    elseif diffusion === :off
        0.0
    elseif diffusion in (:standard, :antuono)
        1.0
    else
        throw(ArgumentError("unknown diffusion protocol"))
    end
    return (; n, solver, mode, gradient, wall_gradient, wall_depth, ratio, reflect, dynamic,
            diffusion,
            alpha=0.5scale, delta=0.1scale, t_end, tight, seed)
end

function problem(k; kwargs...)
    return V.problem(k.n, k.solver, k.mode, k.gradient, 0.01, 10.0, k.t_end;
                     k.wall_gradient, k.wall_depth, k.alpha, k.delta, h_over_dx=k.ratio,
                     reflect_viscosity=k.reflect, dynamic_mass=k.dynamic,
                     seed=iszero(k.seed) ? nothing : k.seed,
                     diffusion_model=k.diffusion===:antuono ? :antuono : :standard,
                     kwargs...)
end

function frozen(k)
    ode = problem(k; frozen=true)
    semi = ode.p.semi
    fluid = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    a = S.accelerations(dv, fluid, semi)
    x = fluid.initial_condition.coordinates
    region = V.region_masks(V.distance_to_wall.(x[2, :]), fluid)
    ref = V.pressure_force.(eachcol(x))
    err(mask) = S.rel_error(a, ref, fluid.mass, mask)
    return (; force=err(region.wall), strip_force=err(region.strip),
            interior_force=err(region.interior))
end

function integrate(k)
    ode = problem(k)
    times = range(0.0, k.t_end; length=round(Int, 100k.t_end)+1)
    run = @timed V.integrate(ode, 0.01, 10.0, times; dt_factor=k.tight ? 0.5 : 1.0,
                             tol_factor=k.tight ? 0.1 : 1.0)
    sol=run.value
    sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete solve: $(sol.retcode) through $(last(sol.t))")
    return sol,
           (; seconds=run.time, bytes=run.bytes, steps=sol.stats.naccept,
            rejected=sol.stats.nreject)
end

# The high-frequency diagnostic subtracts a fluid-only, kernel-weighted local
# mean from the pressure *error*. It is gauge invariant and uses the advected
# positions rather than neighbors on the initial lattice.
function pressure_noise(state, t, semi)
    v, u=state.x
    f=first(semi.systems)
    TP.update_systems_and_nhs(v, u, semi, t)
    GC.@preserve v u begin
        vf=TP.wrap_v(v, f, semi)
        x=TP.current_coordinates(TP.wrap_u(u, f, semi), f)
        p=TP.current_pressure(vf, f)
        ref=[V.pressure(z, t, 0.01) for z in eachcol(x)]
        err=p-ref
        residual=zero(err)
        weight=zero(err)
        TP.foreach_point_neighbor(f, f, x, x, semi) do i, j, d, r
            w=TP.smoothing_kernel(f, r, i)*f.mass[j]/TP.current_density(vf, f, j)
            residual[i] += w*(err[i]-err[j])
            weight[i] += w
        end
        residual ./= weight
        return S.rms(residual, f.mass)/S.rms(ref, f.mass), maximum(abs, p)
    end
end

function measure(k)
    force=frozen(k)
    sol, stats=integrate(k)
    metrics, history=S.moving_measurements(sol, (; geometry=:wall, nu=0.01))
    metric(region, field,
           stat) = only(r.value
                        for r in metrics
                        if
                        (r.region, r.metric, r.statistic)==(region, field, stat))
    clearance=k.n*minimum(r.clearance for r in history)
    clearance>=0 || error("negative sampled clearance $clearance")
    noise=[pressure_noise(state, t, sol.prob.p.semi) for (state, t) in zip(sol.u, sol.t)]
    row=(; k..., force..., normal=metric(:wall, :normal, :peak),
         strip_normal=metric(:strip, :normal, :peak),
         velocity=metric(:whole, :velocity, :time_rms),
         pressure=metric(:wall, :pressure, :peak),
         pressure_rms=metric(:whole, :pressure, :time_rms), noise=maximum(first, noise),
         last_noise=first(last(noise)), max_abs_p=maximum(last, noise), clearance,
         stats.steps, stats.rejected)
    all(x->!(x isa AbstractFloat) || isfinite(x), row) || error("nonfinite metrics")
    return row
end

function cases(phase, solver, ns)
    jobs = NamedTuple[]
    for n in ns
        if phase===:wall
            for reflect in (false, true), g in (:none, :gradient), w in (:none, :gradient)
                push!(jobs, config(n, solver; reflect, gradient=g, wall_gradient=w))
            end
            push!(jobs, config(n, solver; wall_gradient=:gradient, wall_depth=2))
        elseif phase===:mass && solver===:wcsph
            for reflect in (false, true), dynamic in (false, true)
                push!(jobs, config(n, solver; reflect, dynamic, mode=:summation))
            end
        elseif phase in (:diffusion, :stress, :transfer)
            variants=(:standard, :half, :quarter, :scaled, :off)
            solver===:wcsph && (variants=(variants..., :antuono))
            for diffusion in variants
                push!(jobs,
                      config(n, solver; diffusion, reflect=phase!==:transfer,
                             t_end=phase===:stress ? 0.3 : 0.1,
                             seed=phase===:stress ? 1234 : 0))
            end
        elseif phase in (:support, :timing)
            for ratio in (1.3, 1.6, 2.0, 2.5), gradient in (:none, :gradient, :mixed)
                push!(jobs, config(n, solver; ratio, gradient))
            end
        elseif phase===:tight
            for diffusion in (:standard, :half, :scaled)
                push!(jobs, config(n, solver; diffusion, tight=true))
            end
        else
            throw(ArgumentError("invalid campaign $phase for $solver"))
        end
    end
    return jobs
end

# Collect the initial operator checks independently of the moving solve.
function operators(path, ns=(32, 64, 128, 256))
    rows = NamedTuple[]
    for n in ns, reflect in (false, true)
        k = config(n, :edac; reflect)
        ode = problem(k; shifting=false, constant_pressure=0.0)
        semi = ode.p.semi
        fluid = first(semi.systems)
        v, u = ode.u0.x
        dv = zero(v)
        coords = fluid.initial_condition.coordinates
        mask, _ = V.regions(coords, fluid)
        for field in (:vortex, :shear)
            GC.@preserve v begin
                vf = TP.wrap_v(v, fluid, semi)
                if field===:shear
                    vf[1, :] .= cospi.(2coords[2, :])
                    vf[2, :] .= 0
                end
                TP.kick!(dv, v, u, ode.p, 0.0)
                a = S.accelerations(dv, fluid, semi)
                factor = -0.01 * pi^2 * (field===:vortex ? 8 : 4)
                ref = [factor*TP.current_velocity(vf, fluid, i) for i in eachindex(a)]
                push!(rows,
                      (; n, enabled=reflect, field,
                       error=S.rel_error(a, ref, fluid.mass, mask)))
            end
        end
    end
    for n in ns, dynamic in (false, true)
        k=config(n, :wcsph; mode=:summation, dynamic)
        push!(rows, (; n, enabled=dynamic, field=:mass, error=frozen(k).force))
    end
    CSV.write(path, rows)
end

function run(path, phase, solvers, ns; repetitions=5)
    isfile(path) && throw(ArgumentError("use a new path: $path"))
    timing=phase===:timing
    if timing
        repetitions > 0 || throw(ArgumentError("repetitions must be positive"))
        Threads.nthreads()==BLAS.get_num_threads()==1 ||
            error("use single-threaded Julia and BLAS")
        for solver in solvers, gradient in (:none, :gradient, :mixed)
            integrate(config(16, solver; gradient, t_end=0.02))
        end
    end
    for n in ns
        block=vcat([cases(phase, s, (n,)) for s in solvers]...)
        rng=Xoshiro(1420+n)
        for rep in 1:(timing ? repetitions : 1)
            timing && shuffle!(rng, block)
            for k in block
                println(phase, " ", rep, " ", k)
                flush(stdout)
                if timing
                    GC.gc()
                    sol, stats=integrate(k)
                    # Check all timed trajectories outside the solve timer.
                    flow = [V.measure_flow(state.x..., sol.prob.p.semi, t, 0.01)
                            for (state, t) in zip(sol.u, sol.t)]
                    row=(; k..., rep, stats..., cpus=S.proc_status("Cpus_allowed_list"),
                         normal=maximum(r.wall_normal_error for r in flow),
                         pressure=maximum(r.wall_pressure_error for r in flow),
                         clearance=(k.n*minimum(r.clearance for r in flow)))
                else
                    row=measure(k)
                end
                CSV.write(path, [row]; append=isfile(path))
            end
        end
    end
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)>=4 || error("usage: development.jl output.csv phase solver|both N [N ...]")
    solvers=ARGS[3]=="both" ? (:edac, :wcsph) : (Symbol(ARGS[3]),)
    SlipWallDevelopment.run(ARGS[1], Symbol(ARGS[2]), solvers, parse.(Int, ARGS[4:end]))
end
