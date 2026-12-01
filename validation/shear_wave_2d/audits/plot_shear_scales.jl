# Integrate signed powers over accepted steps. The table retains the individual
# partitions and the second seed; the figure averages only spatial origins, not seeds.
using TrixiParticles, CSV, DataFrames, Plots
using Statistics: mean
include("shear_wave_work.jl")
include("shear_wave_scales.jl")

let
    output = get(ARGS, 1, joinpath("out", "corrections_periodic", "shear_wave_scales"))
    budgets = get(ARGS, 2,
                  joinpath(dirname(output), "shear_wave_work", "cross_stream_work.csv"))
    reference = isfile(budgets) ? CSV.read(budgets, DataFrame) : nothing
    rows = NamedTuple[]
    for (dir, _, files) in walkdir(output), file in files
        startswith(file, "scales_") && endswith(file, ".csv") || continue
        h = CSV.read(joinpath(dir, file), DataFrame)
        for g in
            groupby(h, [:method, :n, :relaxation_seed, :dt_scale, :origin_x, :origin_y])
            sort!(g, :time)
            r = first(g)
            t = g.time
            @assert first(t) == 0 && last(t) == r.t_end && all(>(0), diff(t))
            total = shear_wave_integrals(t, g.total)
            for (prefix, side) in ((:p_, :pressure), (:v_, :motion))
                cols = [Symbol(prefix, b) for b in shear_scale_bands]
                power = [SVector{length(cols)}(Tuple(x[c] for c in cols))
                         for x in eachrow(g)]
                work = shear_wave_integrals(t, power)
                trap = shear_wave_integrals(t, power; quadratic=false)
                for (window, lo, hi) in
                    ((:all, 0.0, last(t)), (:startup, 0.0, 0.1), (:late, 0.25, last(t)))
                    lo < hi <= last(t) || continue
                    i = findfirst(x -> isapprox(x, lo; atol=1e-14), t)
                    j = findfirst(x -> isapprox(x, hi; atol=1e-14), t)
                    isnothing(i) || isnothing(j) ? error("missing window endpoint") :
                    nothing
                    W = work[j] - work[i];
                    Wt = trap[j] - trap[i];
                    net = total[j] - total[i]
                    @assert abs(sum(W)-net) <= 1e-10 * max(sum(abs, W), 1e-20)
                    old = missing
                    if reference !== nothing
                        match = filter(x -> x.method == r.method && x.n == r.n &&
                                            x.seed == r.relaxation_seed &&
                                            x.dt_scale == r.dt_scale &&
                                            x.window == string(window), reference)
                        if nrow(match) == 1
                            old = only(match.pressure)
                            @assert isapprox(net, old; rtol=1e-5, atol=1e-15)
                        end
                    end
                    for (k, b) in enumerate(shear_scale_bands)
                        push!(rows,
                              (; method=r.method, n=r.n, seed=r.relaxation_seed,
                               dt_scale=r.dt_scale,
                               window, side, band=b, origin_x=r.origin_x,
                               origin_y=r.origin_y,
                               work=W[k], net, share=W[k]/net, previous_net=old,
                               quadrature_difference=Wt[k]-W[k]))
                    end
                end
            end
        end
    end
    raw = DataFrame(rows)
    nrow(raw)>0 || error("No scale histories in $output")
    CSV.write(joinpath(output, "band_work_by_origin.csv"), raw)
    keys = [:method, :n, :seed, :dt_scale, :window, :side, :band]
    result = combine(groupby(raw, keys), :net=>first=>:net_work, :work=>mean=>:signed_work,
                     :share=>mean=>:mean_share, :share=>minimum=>:min_share,
                     :share=>maximum=>:max_share, nrow=>:origins)
    @assert all(==(length(shear_scale_origins)), result.origins)
    CSV.write(joinpath(output, "band_work.csv"), result)
    finest = maximum(result.n)
    labels = ["mean", "≥ L/4", "L/4→8Δx", "8→4Δx", "4→2Δx", "2→1Δx", "within Δx"]
    panels = Plots.Plot[]
    for (window, win) in ((:all, "full run"), (:startup, "startup"), (:late, "late")),
        (side, quantity) in
        ((:pressure, "Pressure field"), (:motion, "Velocity–force work"))

        group = filter(r -> r.window==window && r.side==side && r.n==finest &&
                            r.seed==1234 && r.dt_scale==1, result)
        isempty(group) && continue
        panel = plot(; title="$quantity · $win", xticks=(1:7, labels), xrotation=20,
                     ylabel="Signed fraction of net work [%]", legend=:outerright)
        hline!(panel, [0.0]; label=false, color=:grey)
        for (m, col, label) in
            (("sun", :black, "WCSPH Sun"), ("auto", :darkorange, "Pair separation"),
             ("projected", :purple, "Projected (5)"), ("edac", :teal, "EDAC Sun"))
            g = filter(r -> r.method == m, group)
            isempty(g) && continue
            sort!(g, order(:band; by=x -> findfirst(==(x), shear_scale_bands)))
            plot!(panel, 1:7, 100 .* g.mean_share; label, color=col, marker=:circle,
                  yerror=(100 .* (g.mean_share .- g.min_share),
                          100 .* (g.max_share .- g.mean_share)))
        end
        push!(panels, panel)
    end
    common = (minimum(p -> first(ylims(p)), panels), maximum(p -> last(ylims(p)), panels))
    foreach(p -> ylims!(p, common), panels)
    nr=cld(length(panels), 2)
    savefig(plot(panels...; layout=(nr, 2), size=(1400, 320nr), margin=4Plots.mm,
                 plot_title="Transverse pressure work · $(finest)² · nested cell widths"),
            joinpath(output, "shear_work_scales.png"))
end
