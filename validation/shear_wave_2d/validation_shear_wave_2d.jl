using TrixiParticles, OrdinaryDiffEqLowStorageRK
using CSV: CSV

include("shear_wave.jl")

resolutions = (64, 128, 192)
methods = (:sun, :auto, :projected, :edac)
relaxation_seed = 1234
nu = 0.01
sound_speed = 10.0
t_end = 0.5
n_intervals = 200
dt_scale = 1.0
probe_iterations = (0, 5, 25, 100, 400)
output_directory = joinpath("out", "shear_wave_2d")
# Absolute limits for time-RMS errors. Velocity metrics are fractions (not %);
# pressure has physical units, since its analytical value is zero.
error_bounds = shear_wave_error_bounds()

function shear_wave_run(ic, method, nu, c, stop, intervals, step_factor, probe_iters)
    prob = shear_wave_problem(ic, method, nu, c, stop)
    times,
    options = shear_wave_options(ic.particle_spacing, nu, c, stop, intervals, step_factor)
    sol = solve(prob, RDPK3SpFSAL49(); options..., saveat=times)
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("Incomplete shear-wave solve: $(sol.retcode)")
    semi = sol.prob.p.semi
    system = only(semi.systems)
    probes = NamedTuple[]
    history = map(eachindex(times)) do i
        v, u = sol.u[i].x
        fields,
        snapshot = GC.@preserve v u begin
            TrixiParticles.update_systems_and_nhs(v, u, semi, times[i])
            counts = i in (1, 1 + intervals ÷ 2, length(times)) ? probe_iters : ()
            shear_wave_state(system, v, u, semi, times[i], nu, c, method, counts)
        end
        append!(probes, snapshot)
        fields
    end
    return history, probes, sol.stats.naccept
end

isfinite(nu) && nu > 0 && isfinite(sound_speed) && sound_speed > 0 &&
isfinite(t_end) && t_end > 0 && n_intervals > 0 && 0 < dt_scale <= 1 ||
    throw(ArgumentError("invalid shear-wave parameters"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions
    ic = shear_wave_initial_condition(n, relaxation_seed, nu)
    CSV.write(joinpath(output_directory, "tracers_$(n)_$(relaxation_seed).csv"),
              shear_wave_tracers(ic, nu, t_end))
    for method in methods
        formulation, correction, shift = shear_cases[method]
        config = (; n, method, formulation, correction, shift,
                  initial_distribution=:relaxed,
                  relaxation_seed, sound_speed, nu, h_over_dx=2.5, t_end, dt_scale)
        hist, probes,
        accepted_steps = shear_wave_run(deepcopy(ic), method, nu, sound_speed,
                                        t_end, n_intervals, dt_scale, probe_iterations)
        tag = "$(method)_$(n)_$(relaxation_seed)"
        CSV.write(joinpath(output_directory, "history_$tag.csv"), hist)
        isempty(probes) || CSV.write(joinpath(output_directory, "probe_$tag.csv"), probes)
        summary = (; config..., accepted_steps, shear_wave_summary(hist)...)
        push!(summaries, summary)
        CSV.write(joinpath(output_directory, "summary.csv"), summaries)
        println(summary)
        isnothing(error_bounds) || check_shear_wave_errors(summary, error_bounds)
    end
end
