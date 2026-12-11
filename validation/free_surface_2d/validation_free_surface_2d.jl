using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :HydrostaticSurface)
    include("hydrostatic_surface.jl")
end

resolutions = (16, 32)
solvers = (:wcsph, :edac)
density_modes = (:continuity, :summation)
gradient_corrections = (false, true)
gravity = 1.0
sound_speed = 10.0
t_end = 0.1
n_intervals = 10
output_directory = joinpath("out", "free_surface_2d")
error_bounds = (; max_surface_pressure=0.18, max_surface_density=0.14,
                max_surface_speed=0.065, max_height_change=0.006)

all(p -> isfinite(p) && p > 0, (gravity, sound_speed, t_end)) && n_intervals isa Integer &&
n_intervals > 0 ||
    throw(ArgumentError("invalid free-surface parameters"))
any(isempty, (resolutions, solvers, density_modes, gradient_corrections)) &&
    throw(ArgumentError("empty comparison"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, solver in solvers, mode in density_modes,
    corrected in gradient_corrections
    row,
    history = HydrostaticSurface.run_case(n, solver, mode, corrected, gravity, sound_speed,
                                          t_end, n_intervals)
    file = "history_$(n)_$(solver)_$(mode)_$(corrected).csv"
    CSV.write(joinpath(output_directory, file), history)
    all(r -> all(isfinite, r) && r.min_density > 0 && r.min_y > 0, history) ||
        error("nonphysical or nonfinite free-surface history: $row")
    isfinite(row.surface_acceleration) && isfinite(row.bulk_acceleration) ||
        error("nonfinite force: $row")
    push!(summaries, (; row..., history_file=file))
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
if !isnothing(error_bounds)
    for r in summaries, (key, limit) in pairs(error_bounds)
        r[key] <= limit ||
            error("$(r.solver)/$(r.mode) at $(r.n)²: $key=$(r[key]) exceeds $limit")
    end
end
