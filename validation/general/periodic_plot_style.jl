# Shared correction/shift styles for the Taylor–Green and shear-wave comparisons.
styles = Dict("none" => ("No correction", "#333333", :solid),
              "shepard" => ("Shepard", "#BC4570", :dot),
              "gradient" => ("Gradient", "#009E73", :dash),
              "shepard_gradient" => ("Shepard + gradient", "#0072B2", :dashdot),
              "mixed" => ("Mixed", "#804998", :solid),
              "shepard_mixed" => ("Shepard + mixed", "#D55E00", :dash),
              "sun_fixed" => ("Sun", "#333333", :solid),
              "strain_c36" => ("Local strain C=3.6", "#0072B2", :dash),
              "separation" => ("Pair separation (auto)", "#D55E00", :solid),
              "tvf" => ("Adami TVF", "#009E73", :dashdot),
              "projection2" => ("Projected Sun (2)", "#BC4570", :dot),
              "projection5" => ("Projected Sun (5)", "#804998", :dash))
markers = Dict("none" => :circle, "shepard" => :star5, "gradient" => :diamond,
               "shepard_gradient" => :utriangle, "mixed" => :rect,
               "shepard_mixed" => :cross,
               "sun_fixed" => :circle, "strain_c36" => :diamond, "separation" => :star5,
               "tvf" => :utriangle, "projection2" => :rect, "projection5" => :cross)

function periodic_key(title_text, heading, methods; reference=nothing, points=false)
    p = plot(; title=title_text, titlefontsize=11, framestyle=:none, grid=false,
             xlims=(0, 1), ylims=(0, 1), ticks=false, legend=:top, legend_title=heading,
             legendfontsize=10, foreground_color_legend=nothing)
    for method in methods
        label, color, linestyle = get(styles, method, (method, "#333333", :solid))
        plot!(p, [NaN], [NaN]; color, linestyle, label, linewidth=2,
              marker=points ? get(markers, method, :circle) : :none)
    end
    if !isnothing(reference)
        label, linestyle = reference
        plot!(p, [NaN], [NaN]; color=:black, linestyle, label)
    end
    return p
end

function share_y_limits!(plots)
    limits = [ylims(p) for p in plots if !isempty(p.series_list)]
    isempty(limits) && return
    common = (minimum(first, limits), maximum(last, limits))
    foreach(p -> ylims!(p, common), plots)
end

panel_layout = (; linewidth=2, titlefontsize=11, tickfontsize=9, guidefontsize=10,
                left_margin=5Plots.mm, right_margin=4Plots.mm,
                top_margin=5Plots.mm, bottom_margin=6Plots.mm)

# Short blocks prevent GR from displacing labels on very tall canvases.
function save_periodic_history(panels, outfile, ncols)
    rows = length(panels) ÷ ncols
    mktempdir() do dir
        images = String[]
        for start in 1:5:rows
            stop = min(rows, start + 4)
            count = stop - start + 1
            block = panels[((start - 1) * ncols + 1):(stop * ncols)]
            img = joinpath(dir, "block-$start.png")
            savefig(plot(block...; panel_layout..., layout=(count, ncols),
                         size=(430 * ncols, 310 * count)), img)
            push!(images, img)
        end
        if length(images) == 1
            cp(only(images), outfile; force=true)
        else
            inputs = reduce(vcat, (["-i", img] for img in images))
            run(`$(Plots.ffmpeg()) -loglevel error -y $inputs -filter_complex vstack=inputs=$(length(images)) -frames:v 1 $outfile`)
        end
    end
end
