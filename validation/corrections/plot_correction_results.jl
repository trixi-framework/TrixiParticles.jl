using CSV: CSV
using Plots

dimension = 2
output_directory = joinpath("out", "corrections_periodic", "$(dimension)d")
save_figures = false

function plot_correction_results(csv_file)
    data = collect(CSV.File(csv_file))
    cases = (("interpolation", "Interpolation"),
             ("difference_gradient", "Difference gradient"),
             ("pressure_continuity", "Pressure acceleration"),
             ("constant_pressure_continuity", "Constant-pressure acceleration"))
    panels = map(cases) do (operator, title)
        rows = filter(row -> row.operator == operator, data)
        constant_pressure = startswith(operator, "constant_pressure")
        panel = plot(; title, xlabel="Particles per axis", xscale=:log2,
                     ylabel=constant_pressure ? "RMS acceleration" : "Relative L2 error",
                     yscale=constant_pressure ? :identity : :log10)
        for method in unique(row.method for row in rows)
            series = sort!(filter(row -> row.method == method, rows);
                           by=row -> row.resolution)
            plot!(panel, getproperty.(series, :resolution), getproperty.(series, :l2_error);
                  label=string(method), marker=:circle)
        end
        return panel
    end
    return plot(panels...; layout=(2, 2), size=(1000, 750))
end

figure = plot_correction_results(joinpath(output_directory, "correction_convergence.csv"))
if save_figures
    savefig(figure, joinpath(output_directory, "correction_validation.png"))
else
    display(figure)
end
