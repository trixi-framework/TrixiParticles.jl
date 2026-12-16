if !isdefined(@__MODULE__, :SlipWallVortex)
    include("slip_wall_vortex.jl")
end

module SlipWallStudy

using ..SlipWallVortex: SlipWallVortex as Vortex
using TrixiParticles, CSV
using LinearAlgebra: BLAS, dot, norm, det
using Statistics: mean
using Random: Xoshiro, shuffle!
using SHA: sha256
using TOML: TOML

const TP = TrixiParticles
include("study_measurements.jl")

const GRIDS = (core=(16, 32, 64, 128), tight=(64, 128), periodic=(32, 64, 128),
               quadrature=(32, 64, 128, 256), jitter=(32, 64, 128), frozen=(256,),
               benchmark=(16, 32, 64, 128), profile=(64, 128), stokes=(16, 32, 64, 128),
               mach=(32, 64, 128), mach_fixed_diffusion=(32, 64, 128), dense=(64, 128),
               jitter_flow=(32, 64, 128), no_shepard=(32, 64, 128))

function settings(protocol, n, solver, density_mode, gradient; seed=0, t_end=nothing,
                  n_intervals=10, wall_gradient=gradient, wall_depth=1,
                  reflect_viscosity=false, dynamic_mass=false, support_ratio=2.5)
    protocol in keys(GRIDS) || throw(ArgumentError("unknown study protocol $protocol"))
    geometry = protocol in (:periodic, :stokes) ? protocol : :wall
    c = protocol in (:mach, :mach_fixed_diffusion) ? 20.0 : 10.0
    scale = protocol === :mach_fixed_diffusion ? 10 / c : 1.0
    h_over_dx = protocol === :quadrature ? support_ratio * (n / 32)^0.25 : support_ratio
    nu = geometry === :stokes ? 0.1 : 0.01
    T = isnothing(t_end) ? (geometry === :stokes ? 0.25 : 0.1) : Float64(t_end)
    n >= 16 && isfinite(T) && T > 0 && n_intervals > 0 ||
        throw(ArgumentError("invalid grid or times"))
    return (; protocol, n, solver, density_mode, gradient, seed, geometry, nu, c, t_end=T,
            wall_gradient, wall_depth, reflect_viscosity, dynamic_mass,
            n_intervals=protocol === :dense ? 2n_intervals : n_intervals, h_over_dx,
            h=h_over_dx / n, alpha=0.5 * scale, delta=0.1 * scale,
            dt_factor=protocol === :tight ? 0.5 : 1.0,
            tol_factor=protocol === :tight ? 0.1 : 1.0, shepard=protocol !== :no_shepard)
end

function problem(k; kwargs...)
    return Vortex.problem(k.n, k.solver, k.density_mode, k.gradient, k.nu, k.c, k.t_end;
                          k.geometry, k.h_over_dx, k.shepard, k.alpha, k.delta,
                          k.wall_gradient, k.wall_depth, k.reflect_viscosity,
                          k.dynamic_mass,
                          seed=iszero(k.seed) ? nothing : k.seed, kwargs...)
end

# Linux can reset the resident-set high-water mark to current RSS before a timed
# solve. This measures the absolute resident set (including the prepared problem).
# Keep the process high-water mark distinctly labelled on other platforms.
function reset_rss_peak()
    Sys.islinux() || return false
    try
        open(io -> write(io, "5"), "/proc/self/clear_refs", "w")
        return true
    catch err
        err isa SystemError || err isa Base.IOError || rethrow()
        return false
    end
end

function proc_status(key)
    Sys.islinux() || return missing
    return open("/proc/self/status") do io
        for line in eachline(io)
            startswith(line, key * ":") && return strip(split(line, ':'; limit=2)[2])
        end
        return missing
    end
end

function moving_solve(k)
    times = range(0.0, k.t_end; length=(k.n_intervals + 1))
    setup = @timed problem(k)
    peak_reset = k.protocol === :benchmark && reset_rss_peak()
    run = @timed Vortex.integrate(setup.value, k.nu, k.c, times; k.dt_factor, k.tol_factor)
    peak = peak_reset ? proc_status("VmHWM") : missing
    sol = run.value
    semi = setup.value.p.semi
    fluid_count = length(first(semi.systems).mass)
    dummy_count = length(semi.systems) == 1 ? 0 : TP.nparticles(last(semi.systems))
    stats = (; setup_seconds=setup.time, solve_seconds=run.time, bytes=run.bytes,
             gc_seconds=run.gctime, process_peak_rss_bytes=Sys.maxrss(),
             solve_peak_rss_bytes=ismissing(peak) ? missing :
                                  1024 * parse(Int, first(split(peak))),
             allowed_cpus=proc_status("Cpus_allowed_list"),
             fluid_count, dummy_count, naccept=sol.stats.naccept, nreject=sol.stats.nreject,
             nf=sol.stats.nf, nf2=sol.stats.nf2, retcode=string(sol.retcode),
             last_time=last(sol.t))
    return sol, stats, times
end

function stokes_drag(ode, nu)
    semi = ode.p.semi
    fluid, wall = semi.systems
    v, u = ode.u0.x
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    dv = zero(v)
    TP.interact!(dv, v, u, fluid, wall, semi)
    return dot(fluid.mass, first.(accelerations(dv, fluid, semi))) / (-2nu * pi)
end

function profile_rhs(dir, sol)
    TP.timeit_debug_enabled() || error("enable TrixiParticles debug timings for :profile")
    i = cld(length(sol.t), 2)
    v, u = sol.u[i].x
    dv, du = zero(v), zero(u)
    rhs!() = (TP.kick!(dv, v, u, sol.prob.p, sol.t[i]);
              TP.drift!(du, v, u, sol.prob.p, sol.t[i]))
    rhs!()
    TP.reset_timer!(TP.timer())
    elapsed = @elapsed for _ in 1:5
        rhs!()
    end
    open(joinpath(dir, "rhs_profile.txt"), "w") do io
        TP.print_timer(io, TP.timer())
    end
    N = length(first(sol.prob.p.semi.systems).mass)
    CSV.write(joinpath(dir, "rhs_profile.csv"),
              [(; time=sol.t[i], repeats=5, rhs_seconds=elapsed / 5,
                seconds_per_fluid_particle=elapsed / (5N))])
end

function run_cell(dir, k)
    metrics = NamedTuple[]
    clearance_dx = missing
    if k.geometry === :stokes
        ratio = stokes_drag(problem(k), k.nu)
        control = stokes_drag(problem(k; wall_viscosity=nothing), k.nu)
        add_metric!(metrics, :frozen, :whole, :drag_error, :absolute, abs(ratio - 1))
        add_metric!(metrics, :descriptive, :whole, :drag_ratio, :value, ratio)
        add_metric!(metrics, :descriptive, :whole, :zero_drag_ratio, :value, control)
    elseif !(k.protocol in (:benchmark, :profile, :tight, :dense))
        metrics,
        layers = frozen_measurements(problem(k; frozen=true),
                                     problem(k; frozen=true, constant_pressure=1.0), k)
        CSV.write(joinpath(dir, "layers.csv"), layers)
    end
    frozen_only = k.protocol in (:frozen, :quadrature, :jitter, :no_shepard)
    if !frozen_only
        sol, stats, times = moving_solve(k)
        # Preserve the retcode, counters and last saved time even if a check fails below.
        CSV.write(joinpath(dir, "solve.csv"), [stats])
        sol.retcode == TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
            error("incomplete solve: $(stats.retcode) through $(stats.last_time)")
        moving, history = moving_measurements(sol, k)
        append!(metrics, moving)
        CSV.write(joinpath(dir, "history.csv"), history)
        clearance_dx = k.n * minimum(r -> r.clearance, history)
        clearance_dx >= 0 || error("sampled wall crossing: clearance/dx=$clearance_dx")
        k.protocol === :profile && profile_rhs(dir, sol)
    end
    CSV.write(joinpath(dir, "metrics.csv"), metrics)
    return clearance_dx
end

function schedule(protocols; resolutions=nothing, solvers=(:wcsph, :edac),
                  density_modes=(:summation, :continuity), gradients=(:none, :gradient),
                  wall_gradient=:inherit, wall_depth=1, reflect_viscosity=false,
                  dynamic_mass=false, support_ratio=2.5,
                  seeds=(1234, 5678, 9012), repetitions=5, t_end=nothing, n_intervals=10)
    jobs = NamedTuple[]
    repetitions > 0 || throw(ArgumentError("repetitions must be positive"))
    any(p -> p in (:jitter, :jitter_flow), protocols) &&
        (isempty(seeds) || any(iszero, seeds)) &&
        throw(ArgumentError("jitter requires nonzero seeds (zero denotes the lattice)"))
    for protocol in protocols, n in something(resolutions, GRIDS[protocol])
        rng = Xoshiro(1420 + n)
        for rep in (protocol === :benchmark ? (1:repetitions) : (0:0))
            block = NamedTuple[]
            for solver in solvers, mode in density_modes, gradient in gradients,
                seed in (protocol in (:jitter, :jitter_flow) ? seeds : (0,))
                protocol === :no_shepard && mode !== :summation && continue
                k = settings(protocol, n, solver, mode, gradient; seed, t_end, n_intervals,
                             wall_gradient=wall_gradient === :inherit ? gradient :
                                           wall_gradient,
                             wall_depth, reflect_viscosity, dynamic_mass, support_ratio)
                path = joinpath(string(protocol),
                                "$(n)_$(solver)_$(mode)_$(gradient)_s$seed", "rep$rep")
                push!(block, (; k..., rep, path))
            end
            protocol === :benchmark && shuffle!(rng, block)
            append!(jobs, block)
        end
    end
    !isempty(jobs) && allunique(j.path for j in jobs) ||
        throw(ArgumentError("empty or duplicate schedule"))
    return jobs
end

function provenance(dir)
    project = Base.active_project()
    manifest = joinpath(dirname(project), "Manifest.toml")
    for file in (project, manifest)
        isfile(file) && cp(file, joinpath(dir, basename(file)))
    end
    revision(path) =
        try
            readchomp(`git -C $path rev-parse HEAD`)
        catch
            "unknown"
        end
    files = ("slip_wall_vortex.jl", "study_measurements.jl", "study.jl")
    source_dir = mkpath(joinpath(dir, "driver"))
    for f in files
        cp(joinpath(@__DIR__, f), joinpath(source_dir, f))
    end
    data = Dict("solver_revision" => revision(pkgdir(TP)),
                "driver_revision" => revision(@__DIR__),
                "driver_sha256" => Dict(f => bytes2hex(sha256(read(joinpath(@__DIR__, f))))
                                        for f in files),
                "julia" => string(VERSION),
                "pointneighbors" => string(pkgversion(TP.PointNeighbors)),
                "cpu" => Sys.cpu_info()[1].model,
                "os" => Sys.MACHINE * " / " * string(Sys.KERNEL),
                "julia_threads" => Threads.nthreads(),
                "blas_threads" => BLAS.get_num_threads(),
                "optimization_level" => Int(Base.JLOptions().opt_level),
                "check_bounds" => Int(Base.JLOptions().check_bounds),
                "backend" => "SerialBackend",
                "debug_timers" => TP.timeit_debug_enabled(),
                "manifest_sha256" => isfile(manifest) ? bytes2hex(sha256(read(manifest))) :
                                     "absent")
    # A branch name or HEAD alone cannot identify uncommitted solver changes.
    src = joinpath(pkgdir(TP), "src")
    source_files = sort([joinpath(root, f) for (root, _, names) in walkdir(src)
                         for f in names if endswith(f, ".jl")])
    data["solver_src_sha256"] = bytes2hex(sha256(join([relpath(f, src) * ":" *
                                                       bytes2hex(sha256(read(f)))
                                                       for f in source_files], "\n")))
    open(io -> TOML.print(io, data), joinpath(dir, "environment.toml"), "w")
end

function run_study(dir, protocols; kwargs...)
    jobs = schedule(protocols; kwargs...)
    :benchmark in protocols && (Threads.nthreads() != 1 || BLAS.get_num_threads() != 1) &&
        throw(ArgumentError("benchmark with one Julia and one BLAS thread"))
    ispath(dir) && !isempty(readdir(dir)) &&
        throw(ArgumentError("use a fresh study directory: $dir"))
    mkpath(dir)
    provenance(dir)
    CSV.write(joinpath(dir, "planned.csv"), jobs)
    warmed = Set{Tuple{Symbol, Symbol, Symbol}}()
    failed = 0
    for k in jobs
        dest = mkpath(joinpath(dir, k.path))
        println("Study: ", k.path)
        flush(stdout)
        try
            key = (k.solver, k.density_mode, k.gradient)
            if k.protocol === :benchmark && !(key in warmed)
                sol, _, _ = moving_solve(merge(k, (; n=16, t_end=0.002, n_intervals=2)))
                sol.retcode == TP.SciMLBase.ReturnCode.Success || error("warm-up failed")
                push!(warmed, key)
            end
            k.protocol === :benchmark && GC.gc()
            clearance_dx = run_cell(dest, k)
            CSV.write(joinpath(dest, "outcome.csv"),
                      [(; status=:ok, clearance_dx, message="")])
        catch err
            err isa InterruptException && rethrow()
            message = sprint(showerror, err)
            CSV.write(joinpath(dest, "outcome.csv"),
                      [(; status=:failed, clearance_dx=missing, message)])
            open(io -> showerror(io, err, catch_backtrace()), joinpath(dest, "error.txt"),
                 "w")
            @warn "Study case failed" case=k.path message
            failed += 1
        end
    end
    iszero(failed) || error("$failed study case(s) failed; see recorded outcomes in $dir")
    return dir
end

end # module SlipWallStudy
