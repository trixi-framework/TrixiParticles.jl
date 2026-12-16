module SlipWallPhase4

using TrixiParticles, CSV
using LinearAlgebra: dot
using Statistics: mean
include("../slip_wall_vortex.jl")
const V = SlipWallVortex
const TP = TrixiParticles
const NU = 0.01
const SOLVERS = (:edac, :wcsph)
const GEOMETRIES = (:wall, :periodic)
const VARIANTS = (:fixed, :matched, :matched_shift, :standard, :reduced, :no_diffusion,
                  :antuono,
                  :phase1, :exact_viscosity, :no_shift, :taper, :growing, :growing_matched)

function settings(n, solver, geometry, variant; end_time=0.1, seed=0, tight=false)
    n >= 32 && solver in SOLVERS && geometry in GEOMETRIES && variant in VARIANTS ||
        throw(ArgumentError("invalid case"))
    isfinite(end_time) && end_time > 0 && seed >= 0 ||
        throw(ArgumentError("invalid end time or seed"))
    geometry === :periodic && variant in (:phase1, :taper) &&
        throw(ArgumentError("this control requires walls"))
    variant === :antuono && solver !== :wcsph &&
        throw(ArgumentError("Antuono is WCSPH only"))
    high_c = variant in (:matched, :matched_shift, :standard, :growing_matched)
    c = high_c ? 10.0n / 32 : 10.0
    ratio = variant in (:growing, :growing_matched) ? 2.5 * (n / 32)^(1/4) : 2.5
    h = ratio / n
    scale = if variant in (:matched, :matched_shift, :growing_matched)
        10 / c
    elseif variant === :no_diffusion
        0.0
    elseif variant === :reduced
        0.5
    else
        1.0
    end
    alpha = solver === :edac ? 0.5scale : 0.0
    delta = solver === :wcsph ? 0.1scale : 0.0
    diffusion = (solver === :edac ? alpha / 8 : delta) * h * c
    shift_factor = variant === :matched_shift ? Float64(0.1f0) * (10/c) :
                   variant === :no_shift ? 0.0 : Float64(0.1f0)
    cap = min(h / (4(c+1)), h^2 / (8NU)) * (tight ? 0.5 : 1.0)
    return (; n, solver, geometry, variant, end_time, seed, tight, c, mach=1/c,
            ratio, h, alpha, delta, diffusion, cap, shift_factor,
            shift_speed=shift_factor*c)
end

analytical_viscosity(x, v, rho, p, t) = (-8pi^2 * NU) * V.velocity(x, t, NU)

function problem(k; backend=SerialBackend())
    wall = k.geometry === :wall
    compression = wall && k.variant !== :phase1
    oracle = k.variant === :exact_viscosity
    shift = if k.variant === :no_shift
        nothing
    elseif k.variant === :matched_shift
        ConsistentShiftingSun2019(sound_speed_factor=k.shift_factor)
    else
        ConsistentShiftingSun2019()
    end
    return V.problem(k.n, k.solver, :continuity, :gradient, NU, k.c, k.end_time;
                     k.geometry, h_over_dx=k.ratio, k.alpha, k.delta, wall_gradient=:none,
                     reflect_viscosity=wall && !oracle, reflect_continuity=compression,
                     reflect_edac=compression && k.solver === :edac,
                     limit_normal_shift=(k.variant === :taper),
                     shifting_technique=shift,
                     viscosity=oracle ? nothing : ViscosityAdami(nu=NU),
                     source_terms=oracle ? analytical_viscosity : nothing,
                     diffusion_model=k.variant === :antuono ? :antuono : :standard,
                     seed=iszero(k.seed) ? nothing : k.seed, backend)
end

function metadata(ode)
    semi = ode.p.semi
    fluid = first(semi.systems)
    x = fluid.initial_condition.coordinates
    radius = TP.compact_support(fluid, fluid)
    counts = zeros(Int, size(x, 2))
    TP.foreach_point_neighbor(fluid, fluid, x, x, semi) do a, b, d, r
        r < radius && (counts[a] += 1)
    end
    core = V.distance_to_wall.(x[2, :]) .>= radius
    dummy = length(semi.systems) == 1 ? 0 : TP.nparticles(last(semi.systems))
    return (; fluid_particles=length(counts), dummy_particles=dummy,
            core_neighbors=mean(counts[core]),
            min_density0=minimum(fluid.initial_condition.density),
            max_density0=maximum(fluid.initial_condition.density),
            total_mass=sum(fluid.mass))
end

function run(path, k)
    ispath(path) && error("use a fresh directory: $path")
    mkpath(path)
    CSV.write(joinpath(path, "settings.csv"), [k])
    backend = Threads.nthreads() == 1 ? SerialBackend() : TP.ThreadsStaticBackend()
    try
        ode = problem(k; backend)
        meta = metadata(ode)
        times = range(0.0, k.end_time; length=11)
        result = @timed V.integrate(ode, NU, k.c, times;
                                    dt_factor=k.tight ? 0.5 : 1.0,
                                    tol_factor=k.tight ? 0.1 : 1.0)
        sol = result.value
        sol.retcode == TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
            error("incomplete solve: $(sol.retcode) through $(last(sol.t))")
        semi = ode.p.semi
        rows = [(; region, row...) for (state, t) in zip(sol.u, sol.t)
                for (region, row) in pairs(V.flow_regions(state.x..., semi, t, NU;
                                         extra=true, periodic=(k.geometry===:periodic)))]
        metrics = (:velocity, :pressure, :normal, :tangential)
        all(r -> all(f->isfinite(getproperty(r, f)), metrics) && r.clearance >= 0, rows) ||
            error("nonfinite diagnostics or negative sampled clearance")
        CSV.write(joinpath(path, "history.csv"), rows)
        summary = [(; region, metric, end_error=last(errors), peak=maximum(errors),
                    peak_time=times[argmax(errors)],
                    time_rms=sqrt((sum(abs2, errors) -
                                   (abs2(first(errors))+abs2(last(errors)))/2)/(length(times)-1)))
                   for region in
                       keys(V.region_masks(V.distance_to_wall.(first(semi.systems).initial_condition.coordinates[2,
                                                                                                                 :]),
                                           first(semi.systems)))
                   for metric in metrics
                   for errors in
                       ([getproperty(r, metric) for r in rows if r.region===region],)]
        CSV.write(joinpath(path, "metrics.csv"), summary)
        CSV.write(joinpath(path, "outcome.csv"),
                  [(; status=:ok, meta..., seconds=result.time,
                    steps=sol.stats.naccept, rejected=sol.stats.nreject, rhs=sol.stats.nf,
                    clearance_dx=(k.n*minimum(r.clearance for r in rows)),
                    threads=Threads.nthreads(),
                    julia=string(VERSION),
                    pointneighbors=string(pkgversion(TP.PointNeighbors)),
                    cpu=Sys.cpu_info()[1].model)])
    catch err
        err isa InterruptException && rethrow()
        CSV.write(joinpath(path, "outcome.csv"),
                  [(; status=:failed, message=sprint(showerror, err))])
        rethrow()
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 8 ||
        error("usage: run.jl output N solver geometry variant end_time seed tight")
    path, n, solver, geom, variant, t, seed, tight = ARGS
    k = SlipWallPhase4.settings(parse(Int, n), Symbol(solver), Symbol(geom),
                                Symbol(variant);
                                end_time=parse(Float64, t), seed=parse(Int, seed),
                                tight=parse(Bool, tight))
    SlipWallPhase4.run(path, k)
end
