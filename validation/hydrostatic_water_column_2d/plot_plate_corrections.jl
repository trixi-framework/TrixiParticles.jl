using CSV: CSV
using Plots

output_directory = joinpath("out", "fsi_plate_corrections")
summary_file = joinpath(output_directory, "summary.csv")
comparison_time = 0.01
save_figures = false

function plot_plate_corrections(file, time)
    rows = filter(r -> !r.reversed && r.t_end ≈ time, collect(CSV.File(file)))
    isempty(rows) && throw(ArgumentError("no forward runs through t=$time in $file"))
    panels = map((:final_pressure_error, :initial_load_ratio, :final_deflection),
                 ("Final relative pressure error", "Initial load / hydrostatic load",
                  "Final midspan deflection [m]")) do key, ylabel
        p = plot(; xlabel="Particles through plate thickness", ylabel, title="t = $time s")
        for setup in unique((r.solver, r.mode, r.shepard, r.corrected) for r in rows)
            data = sort(filter(r -> (r.solver, r.mode, r.shepard, r.corrected) == setup,
                               rows); by=r -> r.n)
            solver, mode, shepard, mixed = setup
            label = "$(uppercase(solver)) $mode$(shepard ? " + Shepard" : "")$(mixed ? " + mixed" : "")"
            plot!(p, getproperty.(data, :n), getproperty.(data, key); marker=:circle, label)
        end
        if key === :initial_load_ratio
            hline!(p, [1.0]; label="Hydrostatic reference", color=:black, linestyle=:dash)
        end
        return p
    end
    return plot(panels...; layout=(1, 3), size=(1500, 460), legendfontsize=6)
end

figure = plot_plate_corrections(summary_file, comparison_time)
if save_figures
    mkpath(output_directory)
    savefig(figure, joinpath(output_directory, "plate_corrections.png"))
else
    display(figure)
end
