using TrixiParticles, OrdinaryDiffEqLowStorageRK
using CSV: CSV
using LinearAlgebra: norm, dot

include("../shear_wave.jl")
include("shear_wave_scales.jl")

resolutions = (64, 128, 192)
methods = (:sun, :auto, :projected, :edac)
relaxation_seed = 1234
nu = 0.01
sound_speed = 10.0
t_end = 0.5
n_intervals = 200
dt_scale = 1.0
output_directory = joinpath("out", "corrections_periodic", "shear_wave_scales")

mkpath(output_directory)
for n in resolutions
    ic = shear_wave_initial_condition(n, relaxation_seed, nu)
    for method in methods
        history = shear_scale_run(deepcopy(ic), method, nu, sound_speed, t_end, n_intervals,
                                  dt_scale, shear_scale_origins)
        config = (; n, method, relaxation_seed, nu, sound_speed, t_end, dt_scale,
                  n_intervals, h_over_dx=2.5)
        file = joinpath(output_directory,
                        "scales_$(method)_$(n)_$(relaxation_seed)_dt$(dt_scale).csv")
        CSV.write(file, ((; config..., r...) for r in history))
        println("Wrote $file")
    end
end
