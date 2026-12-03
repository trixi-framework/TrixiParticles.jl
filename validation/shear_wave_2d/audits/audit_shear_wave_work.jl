using TrixiParticles, OrdinaryDiffEqLowStorageRK
using CSV: CSV
using LinearAlgebra: norm, dot

include("../shear_wave.jl")
include("shear_wave_work.jl")

resolutions = (64, 128, 192)
methods = (:sun, :auto, :projected, :edac)
relaxation_seed = 1234
nu = 0.01
sound_speed = 10.0
t_end = 0.5
n_intervals = 200
dt_scale = 1.0
output_directory = joinpath("out", "corrections_periodic", "shear_wave_work")

0 < dt_scale <= 1 && isfinite(t_end) && t_end > 0 && nu > 0 && sound_speed > 0 &&
n_intervals > 0 || throw(ArgumentError("invalid shear-wave work parameters"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions
    ic = shear_wave_initial_condition(n, relaxation_seed, nu)
    for method in methods
        config = (; n, method, relaxation_seed, sound_speed, nu, h_over_dx=2.5, dt_scale,
                  t_end)
        rows = shear_wave_work_run(deepcopy(ic), method, nu, sound_speed, t_end,
                                   n_intervals, dt_scale)
        CSV.write(joinpath(output_directory, "work_$(method)_$(n)_$(relaxation_seed).csv"),
                  rows)
        push!(summaries, (; config..., shear_wave_work_summary(rows)...))
        CSV.write(joinpath(output_directory, "summary.csv"), summaries)
        println(last(summaries))
    end
end
