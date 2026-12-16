using CSV: CSV
using Plots

output_directory = joinpath("out", "no_slip_2d")
summary_file = joinpath(output_directory, "summary.csv")
save_figures = false

function plot_no_slip(file)
    rows = collect(CSV.File(file))
    panels = map((:wall_error, :interior_error, :momentum_error),
                 ("Wall velocity", "Interior velocity", "Momentum decay")) do key, title
        p = plot(; title, xlabel="Particles per axis", ylabel="Peak error", xscale=:log2)
        for setup in unique((r.solver, r.mode, r.corrected) for r in rows)
            data = sort(filter(r -> (r.solver, r.mode, r.corrected) == setup, rows);
                        by=r -> r.n)
            solver, mode, corrected = setup
            label = "$(uppercase(solver)) $mode $(corrected ? "gradient" : "raw")"
            plot!(p, getproperty.(data, :n), getproperty.(data, key); label, marker=:circle)
        end
        return p
    end
    return plot(panels...; layout=(1, 3), size=(1350, 420), legendfontsize=6)
end

figure = plot_no_slip(summary_file)
if save_figures
    mkpath(output_directory)
    savefig(figure, joinpath(output_directory, "no_slip_errors.png"))
else
    display(figure)
end
