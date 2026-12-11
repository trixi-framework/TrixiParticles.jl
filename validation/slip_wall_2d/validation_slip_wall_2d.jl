using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :SlipWallVortex)
    include("slip_wall_vortex.jl")
end

resolutions = (16, 32)
solvers = (:wcsph, :edac)
density_modes = (:summation, :continuity)
gradients = (:none, :gradient)
nu = 0.01
sound_speed = 10.0
t_end = 0.1
n_intervals = 10
output_directory = joinpath("out", "slip_wall_2d")
error_bounds = (; max_tangential=0.05, max_normal=0.05, max_interior_velocity=0.06,
                max_wall_pressure=1.0, max_interior_pressure=0.95)

all(p -> isfinite(p) && p > 0, (nu, sound_speed, t_end)) && n_intervals isa Integer &&
n_intervals > 0 || throw(ArgumentError("invalid slip-wall parameters"))
any(isempty, (resolutions, solvers, density_modes, gradients)) &&
    throw(ArgumentError("empty comparison"))

mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, solver in solvers, density_mode in density_modes,
    gradient in gradients
    summary,
    history = SlipWallVortex.run_case(n, solver, density_mode, gradient,
                                      nu, sound_speed, t_end, n_intervals)
    history_file = "history_$(n)_$(solver)_$(density_mode)_$(gradient).csv"
    CSV.write(joinpath(output_directory, history_file), history)
    push!(summaries, (; summary..., history_file))
    println(summary)
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
foreach(row -> SlipWallVortex.check_case(row, error_bounds), summaries)
