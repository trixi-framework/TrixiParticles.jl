using CSV: CSV
using Plots

output_directory = joinpath("out", "shear_wave_2d")
save_figures = false

function plot_shear_wave(output_directory)
    summary = CSV.File(joinpath(output_directory, "summary.csv"))
    amplitude = plot(; xlabel="Time", ylabel="Shear amplitude")
    velocity = plot(; xlabel="Time", ylabel="Relative L2 velocity error")
    transverse = plot(; xlabel="Time", ylabel="Relative RMS transverse velocity")
    pressure = plot(; xlabel="Time", ylabel="Pressure RMS")
    for (i, row) in enumerate(summary)
        history = CSV.File(joinpath(output_directory, row.history_file))
        label = "$(uppercase(row.solver)) $(row.density_mode) $(row.resolution)²"
        if i == 1
            plot!(amplitude, history.time, history.exact_amplitude;
                  label="Analytical", linestyle=:dash, color=:black)
        end
        plot!(amplitude, history.time, history.amplitude; label)
        plot!(velocity, history.time, history.velocity_error; label)
        plot!(transverse, history.time, history.cross_stream; label)
        plot!(pressure, history.time, history.pressure_rms; label)
    end
    return plot(amplitude, velocity, transverse, pressure; layout=(2, 2), size=(1000, 750))
end

figure = plot_shear_wave(output_directory)
if save_figures
    savefig(figure, joinpath(output_directory, "shear_wave_validation.png"))
else
    display(figure)
end
