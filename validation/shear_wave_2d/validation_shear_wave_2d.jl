using TrixiParticles, OrdinaryDiffEqLowStorageRK
using CSV: CSV

include("shear_wave.jl")

resolutions = (32,)
solvers = (:wcsph, :edac)
density_modes = (:summation, :continuity)
relaxation_seed = 1234
nu = 0.01
sound_speed = 10.0
t_end = 0.2
n_intervals = 20
output_directory = joinpath("out", "shear_wave_2d")
# Time-RMS limits for the default benchmark. Velocity errors are relative to the
# analytical velocity RMS; pressure has no relative error since its exact value is zero.
standard_bounds = (; amplitude_error=0.001, velocity_error=0.001, cross_stream=0.0003,
                   pressure_rms=0.002)
# The WCSPH equation of state turns errors in summed density into pressure errors.
error_bounds = Dict(
    (:wcsph,
     :summation) => (; amplitude_error=0.001, velocity_error=0.012,
                     cross_stream=0.009, pressure_rms=0.035),
    (:wcsph, :continuity) => standard_bounds,
    (:edac, :summation) => standard_bounds,
    (:edac, :continuity) => standard_bounds)

function run_shear_wave(ode, times, dtmax, nu)
    sol = solve(ode, RDPK3SpFSAL49(); abstol=1e-8, reltol=1e-4, dtmax, tstops=times,
                saveat=times, save_everystep=false, callback=UpdateCallback())
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("Incomplete shear-wave solve: $(sol.retcode)")
    semi = sol.prob.p.semi
    system = only(semi.systems)
    return map(eachindex(sol.t)) do i
        v, u = sol.u[i].x
        shear_wave_metrics(system, v, u, semi, sol.t[i], nu)
    end
end

all(n -> n isa Integer && n >= 16, resolutions) && !isempty(resolutions) ||
    throw(ArgumentError("use at least 16 particles per axis"))
all(solver -> solver in (:wcsph, :edac), solvers) && !isempty(solvers) ||
    throw(ArgumentError("solvers must contain :wcsph or :edac"))
all(mode -> mode in (:summation, :continuity), density_modes) && !isempty(density_modes) ||
    throw(ArgumentError("density_modes must contain :summation or :continuity"))
all(value -> isfinite(value) && value > 0, (nu, sound_speed, t_end)) &&
n_intervals isa Integer && n_intervals > 0 ||
    throw(ArgumentError("invalid shear-wave parameters"))

periodic_box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
times = range(0.0, t_end; length=n_intervals + 1)
mkpath(output_directory)
summaries = NamedTuple[]
for resolution in resolutions
    ic = shear_wave_initial_condition(resolution, relaxation_seed, nu, periodic_box)
    h = 2.5 * ic.particle_spacing
    dtmax = min(h / (4 * (sound_speed + 1)), h^2 / (8nu))
    for solver in solvers, density_mode in density_modes
        ode = shear_wave_problem(ic, solver, density_mode, nu, sound_speed, t_end,
                                 periodic_box)
        history = run_shear_wave(ode, times, dtmax, nu)
        history_file = "history_$(solver)_$(density_mode)_$(resolution)_$(relaxation_seed).csv"
        CSV.write(joinpath(output_directory, history_file), history)
        summary = (; solver, density_mode, resolution, relaxation_seed, nu, sound_speed,
                   t_end, history_file,
                   shear_wave_summary(history)...)
        push!(summaries, summary)
        println(summary)
    end
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
if !isnothing(error_bounds)
    for row in summaries
        check_shear_wave_errors(row, error_bounds)
    end
end
