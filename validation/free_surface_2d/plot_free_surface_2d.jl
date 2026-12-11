using CSV: CSV
using Plots

output_directory = joinpath("out", "free_surface_2d")
hydrostatic_file = joinpath(output_directory, "summary.csv")
wave_file = joinpath("out", "free_surface_wave_2d", "summary.csv")
save_figures = false

function plot_free_surface(hydrostatic_file, wave_file)
    pressure = plot(; xlabel="Particles per axis", ylabel="Peak surface pressure error")
    force = plot(; xlabel="Particles per axis", ylabel="Initial surface acceleration / g")
    crest = plot(; xlabel="Particles per axis", ylabel="Measured / analytical crest")
    hline!(crest, [1.0]; label="Linear wave", linestyle=:dash, color=:black)
    hydro = collect(CSV.File(hydrostatic_file))
    for setup in unique((r.solver, r.mode, r.corrected) for r in hydro)
        rows = sort(filter(r -> (r.solver, r.mode, r.corrected) == setup, hydro);
                    by=r -> r.n)
        solver, mode, corrected = setup
        label = "$(uppercase(solver)) $mode $(corrected ? "gradient" : "raw")"
        plot!(pressure, getproperty.(rows, :n), getproperty.(rows, :max_surface_pressure);
              label, marker=:circle)
        plot!(force, getproperty.(rows, :n), getproperty.(rows, :surface_acceleration);
              label, marker=:circle)
    end
    waves = collect(CSV.File(wave_file))
    for setup in unique((r.solver, r.corrected) for r in waves)
        rows = sort(filter(r -> (r.solver, r.corrected) == setup, waves); by=r -> r.n)
        solver, corrected = setup
        label = "$(uppercase(solver)) $(corrected ? "gradient" : "raw")"
        plot!(crest, getproperty.(rows, :n), getproperty.(rows, :crest_ratio); label,
              marker=:circle)
    end
    return plot(pressure, force, crest; layout=(1, 3), size=(1350, 420), legendfontsize=6)
end

figure = plot_free_surface(hydrostatic_file, wave_file)
if save_figures
    mkpath(output_directory)
    savefig(figure, joinpath(output_directory, "free_surface_errors.png"))
else
    display(figure)
end
