using CSV: CSV
using Plots

output_directory = joinpath("out", "slip_wall_2d")
summary_file = joinpath(output_directory, "summary.csv")
save_figures = false

function plot_slip_wall_2d(summary_file)
    rows = collect(CSV.File(summary_file))
    key(r) = (r.solver, r.density_mode, r.gradient,
              hasproperty(r, :wall_gradient) ? r.wall_gradient : r.gradient)
    groups = unique(key.(rows))
    panels = map(((:wall_force_error, "Initial force, wall"),
                  (:interior_force_error, "Initial force, interior"),
                  (:max_tangential, "Peak tangential velocity error, wall"),
                  (:max_normal, "Peak normal velocity error, wall"))) do (metric, title)
        panel = plot(; title, xlabel="Particles per axis", ylabel="Relative L2 error",
                     xscale=:log2, yscale=:log10)
        for group in groups
            solver, density, gradient, wall = group
            data = sort(filter(r -> key(r) == group, rows); by=r -> r.n)
            label = "$(uppercase(solver)) $density $gradient / wall $wall"
            plot!(panel, getproperty.(data, :n), getproperty.(data, metric); marker=:circle,
                  label, linestyle=gradient == "none" ? :dash : :solid)
        end
        return panel
    end
    return plot(panels...; layout=(2, 2), size=(1200, 850), legendfontsize=6)
end

figure = plot_slip_wall_2d(summary_file)
if save_figures
    mkpath(output_directory)
    savefig(figure, joinpath(output_directory, "slip_wall_errors.png"))
else
    display(figure)
end
