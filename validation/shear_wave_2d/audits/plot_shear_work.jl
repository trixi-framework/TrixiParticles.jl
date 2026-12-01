# Plot the accepted-step work histories from audit_shear_wave_work.jl.
using TrixiParticles, CSV, DataFrames, Plots
include("shear_wave_work.jl")

let
    output = get(ARGS, 1, joinpath("out", "corrections_periodic", "shear_wave_work"))
    tables = NamedTuple[]
    histories = Dict()
    for (dir, _, files) in walkdir(output)
        "summary.csv" in files || continue
        for r in CSV.File(joinpath(dir, "summary.csv"))
            key = (String(r.method), r.n, r.relaxation_seed, r.dt_scale)
            haskey(histories, key) && error("duplicate run $key")
            rows = collect(CSV.File(joinpath(dir,
                                             "work_$(r.method)_$(r.n)_$(r.relaxation_seed).csv")))
            t = [s.time for s in rows]
            @assert length(rows) == r.steps + 1 && first(t) == 0 && last(t) == r.t_end &&
                    all(>(0), diff(t))
            @assert shear_wave_work_summary(rows).final_ky ≈ r.final_ky
            rates = [SVector(s.pressure_power, s.viscous_power, s.shift_power)
                     for s in rows]
            W = shear_wave_integrals(t, rates)
            histories[key] = (; t, ky=[s.ky for s in rows], W)
            for (window, lo, hi) in ((:all, 0.0, r.t_end), (:startup, 0.0, 0.1),
                 (:late, 0.25, r.t_end))
                lo < hi <= r.t_end || continue
                i = findfirst(x -> isapprox(x, lo; atol=1e-14), t)
                j = findfirst(x -> isapprox(x, hi; atol=1e-14), t)
                (isnothing(i) || isnothing(j)) && error("missing window endpoint")
                P, V, S = W[j] - W[i]
                delta = rows[j].ky - rows[i].ky
                peak = maximum(s -> s.ky, view(rows, i:j))
                # Unit total mass: <v_y²>_m = 2K_y. The normalized dot product
                # below averages over particles and time, without mean subtraction.
                ts = view(t, i:j)
                interval_integral(y) = last(shear_wave_integrals(ts, y))
                span = view(rows, i:j)
                vel_integral = interval_integral([2s.ky for s in span])
                pa_integral = interval_integral([s.pressure_ay^2 for s in span])
                push!(tables,
                      (; method=r.method, n=r.n, seed=r.relaxation_seed,
                       dt_scale=r.dt_scale,
                       window, start=lo, stop=hi, pressure=P, viscosity=V, shifting=S,
                       delta_ky=delta, peak_ky=peak, closure=delta - (P+V+S),
                       pressure_ay_rms=sqrt(pa_integral / (hi - lo)),
                       velocity_pressure_alignment=P / sqrt(pa_integral * vel_integral),
                       max_run_closure_over_peak=r.max_closure,
                       quadrature_spread_over_peak=r.quadrature_spread))
            end
        end
    end
    CSV.write(joinpath(output, "cross_stream_work.csv"), tables)

    panels = Plots.Plot[]
    for (method, label) in
        (("sun", "WCSPH · standard Sun"), ("auto", "WCSPH · pair separation"),
         ("projected", "WCSPH · projected Sun (5)"), ("edac", "EDAC · Sun"))
        grids = [n
                 for (m, n, seed, dt) in keys(histories)
                 if m == method && seed == 1234 && dt == 1]
        isempty(grids) && continue
        n = maximum(grids)
        h = histories[method, n, 1234, 1.0]
        scale = h.W[end][1]  # signed net pressure work in this particular run
        scale > 0 || error("cannot normalize by nonpositive net pressure work")
        panel = plot(; title="$label · $(n)²", xlabel="Time",
                     ylabel="Fraction of net pressure work",
                     xlims=(0, last(h.t)), legend=:outerright)
        for (i, term, col) in ((1, "Pressure", :darkorange), (2, "Viscosity", :teal),
             (3, "Shifting", :purple))
            plot!(panel, h.t, [w[i] / scale for w in h.W]; label=term, color=col)
        end
        plot!(panel, h.t, (h.ky .- first(h.ky)) ./ scale; label="Measured ΔKᵧ",
              color=:black, ls=:dash)
        push!(panels, panel)
    end
    common = (minimum(p -> first(ylims(p)), panels), maximum(p -> last(ylims(p)), panels))
    foreach(p -> ylims!(p, common), panels)
    primary = filter(r -> r.window === :all && r.seed == 1234 && r.dt_scale == 1, tables)
    levels = sort(unique(r.n for r in primary))
    totals = plot(; title="Integrated transverse pressure work",
                  ylabel="Work [energy units]",
                  xlabel="Particles per axis", yscale=:log10, xscale=:log2,
                  xticks=(levels, string.(levels)), legend=:outerright)
    alignment = plot(; title="Pressure acceleration–velocity alignment",
                     ylabel="Normalized space–time dot product", ylims=(-0.05, 1.05),
                     xlabel="Particles per axis", xscale=:log2,
                     xticks=(levels, string.(levels)),
                     legend=:outerright)
    for (m, col, label) in
        (("sun", :black, "WCSPH · Sun"), ("auto", :darkorange, "Pair separation"),
         ("projected", :purple, "Projected (5)"), ("edac", :teal, "EDAC · Sun"))
        g = sort(filter(r -> r.method == m, primary); by=r -> r.n)
        isempty(g) && continue
        plot!(totals, [r.n for r in g], [r.pressure for r in g]; color=col, label,
              marker=:circle)
        plot!(alignment, [r.n for r in g], [r.velocity_pressure_alignment for r in g];
              color=col, label, marker=:circle)
    end
    push!(panels, totals, alignment)
    nrows = cld(length(panels), 2)
    savefig(plot(panels...; layout=(nrows, 2), size=(1320, 350 * nrows),
                 linewidth=2, margin=4Plots.mm), joinpath(output, "cross_stream_work.png"))
end
