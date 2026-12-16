using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :HydrostaticSurface)
    include("hydrostatic_surface.jl")
end

resolutions = (16, 32)
solvers = (:wcsph, :edac)
gradient_corrections = (false, true)
gravity = 1.0
sound_speed = 10.0
wave_amplitude = 0.01
n_intervals = 12
output_directory = joinpath("out", "free_surface_wave_2d")
wave_error_bound = 0.12

0 < wave_amplitude <= 0.02 || throw(ArgumentError("use a small-amplitude wave"))
all(p -> isfinite(p) && p > 0, (gravity, sound_speed)) && n_intervals isa Integer &&
n_intervals > 0 ||
    throw(ArgumentError("invalid wave parameters"))
any(isempty, (resolutions, solvers, gradient_corrections)) &&
    throw(ArgumentError("empty comparison"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, solver in solvers, corrected in gradient_corrections
    row,
    history = HydrostaticSurface.standing_wave(n, solver, corrected, gravity, sound_speed,
                                               wave_amplitude, n_intervals)
    file = "wave_$(n)_$(solver)_$(corrected).csv"
    CSV.write(joinpath(output_directory, file), history)
    isfinite(row.max_error) && row.crest_ratio > 0 || error("invalid gravity wave: $row")
    push!(summaries, (; row..., history_file=file))
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
if !isnothing(wave_error_bound)
    all(r -> r.max_error <= wave_error_bound, summaries) ||
        error("wave amplitude outside its error bound")
end
