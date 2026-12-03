# Postprocess validation_shear_wave_2d.jl, run either as a sweep or as independent
# cases in subdirectories of the output root. No solver invocation.
using CSV, DataFrames, Plots
if !isdefined(@__MODULE__, :shear_cases)
    include("methods.jl")
end
include(joinpath(@__DIR__, "..", "general", "periodic_plot_style.jl"))

output_directory = get(ARGS, 1, joinpath("out", "shear_wave_2d"))
plot_seed = 1234
plot_dt_scale = 1.0

let output = output_directory
    summaries = DataFrame[]
    probes = DataFrame[]
    history_files = Dict()
    for (dir, _, files) in walkdir(output)
        "summary.csv" in files || continue
        table = CSV.read(joinpath(dir, "summary.csv"), DataFrame)
        push!(summaries, table)
        for r in eachrow(table)
            key = (r.method, r.n, r.relaxation_seed, r.dt_scale)
            history_files[key] = joinpath(dir,
                                          "history_$(r.method)_$(r.n)_$(r.relaxation_seed).csv")
            path = joinpath(dir, "probe_$(r.method)_$(r.n)_$(r.relaxation_seed).csv")
            isfile(path) || continue
            probe = CSV.read(path, DataFrame)
            probe.method = fill(r.method, nrow(probe))
            probe.n = fill(r.n, nrow(probe))
            probe.seed = fill(r.relaxation_seed, nrow(probe))
            probe.dt_scale = fill(r.dt_scale, nrow(probe))
            push!(probes, probe)
        end
    end
    isempty(summaries) &&
        error("No shear-wave summary.csv under $output; run validation_shear_wave_2d.jl first")
    data = sort(vcat(summaries...; cols=:union), [:relaxation_seed, :dt_scale, :method, :n])
    @assert allunique(zip(data.n, data.method, data.relaxation_seed, data.dt_scale))
    all(k -> all(==(first(data[!, k])), data[!, k]),
        (:sound_speed, :nu, :h_over_dx, :t_end)) ||
        error("Use separate output roots for sweeps with different physical parameters or end times")
    @assert all(isapprox.(data.velocity_error .^ 2,
                          data.amplitude_error .^ 2 .+
                          data.cross_stream .^ 2 .+ data.streamwise_residual .^ 2;
                          atol=1e-14))
    @assert all(isapprox.(data.pressure_rms .^ 2,
                          data.pressure_mean .^ 2 .+
                          data.pressure_noise .^ 2; atol=1e-14))
    data.raw_shift_fraction = data.raw_shift ./ data.raw_before
    data.shepard_shift_fraction = data.shepard_shift ./ data.shepard_before
    metrics = [:velocity_error, :amplitude_error, :cross_stream, :pressure_rms]
    for field in metrics
        column = Symbol(field, :_order)
        data[!, column] = Vector{Union{Missing, Float64}}(missing, nrow(data))
        for group in groupby(data, [:method, :relaxation_seed, :dt_scale])
            for i in 2:nrow(group)
                group[i,
                      column] = log(group[i - 1, field] / group[i, field]) /
                                log(group.n[i] / group.n[i - 1])
            end
        end
    end
    CSV.write(joinpath(output, "shear_refinement.csv"), data)

    primary = data[(data.relaxation_seed .== plot_seed) .& (data.dt_scale .== plot_dt_scale),
                   :]
    isempty(primary) &&
        error("No shear-wave history with seed=$plot_seed and dt_scale=$plot_dt_scale")
    levels = sort(unique(primary.n))
    forms = (:edac_summation, :edac_continuity, :wcsph_continuity, :wcsph_summation,
             :shift_options)
    titles = ("EDAC (summation)", "EDAC (continuity)", "WCSPH (continuity)",
              "WCSPH (summation)", "WCSPH (summation)")
    selected = [id for id in keys(shear_cases) if string(id) in primary.method]
    function series_for(group)
        if group === :shift_options
            shifts = [(string(id), string(shift)) for id in selected
                      for (form, corr, shift) in (shear_cases[id],)
                      if form === :wcsph_summation && corr === :shepard_gradient]
            return any(last(s) != "sun_fixed" for s in shifts) ? shifts : empty(shifts)
        end
        return [(string(id), string(corr)) for id in selected
                for (form, corr, shift) in (shear_cases[id],)
                if form === group && shift === :sun_fixed]
    end
    study_title(group,
                title_text) = title_text * " · relaxed\n" *
                              (group === :shift_options ? "Shepard + gradient fixed" :
                               "Sun shifting · speed 1.0")
    heading(group) = group === :shift_options ? "Shifting method" : "Correction"
    end_time = only(unique(primary.t_end))
    history_panels, refinement_panels = Plots.Plot[], Plots.Plot[]
    for n in levels, (group, title_text) in zip(forms, titles)
        series = filter(s -> first(s) in primary.method[primary.n .== n], series_for(group))
        isempty(series) && continue
        key = periodic_key("$(study_title(group,title_text))\n$(n) × $n", heading(group),
                           last.(series);
                           reference=("Exact amplitude", :dash))
        panel(title) = plot(; title, xlabel="Time", xlims=(0, end_time), legend=false)
        plots = panel.(("Shear-mode amplitude", "Amplitude deviation [%]",
                        "Velocity error · relative L₂ [%]",
                        "Cross-stream velocity [%]", "Pressure error · absolute RMS"))
        for (i, (id, sty)) in enumerate(series)
            hist = CSV.read(history_files[(id, n, plot_seed, plot_dt_scale)], DataFrame)
            @assert first(hist.time) == 0 && last(hist.time) == end_time &&
                    issorted(hist.time)
            _, color, linestyle = styles[sty]
            for (p, value) in zip(plots,
                    (hist.amplitude, 100 .* hist.amplitude_error,
                     100 .* hist.velocity_error,
                     100 .* hist.cross_stream, hist.pressure_rms))
                plot!(p, hist.time, value; color, linestyle, label=false)
            end
            i == length(series) &&
                plot!(first(plots), hist.time, hist.exact_amplitude; color=:black, ls=:dash)
        end
        push!(history_panels, key, plots...)
    end
    foreach(i -> share_y_limits!(history_panels[i:6:end]), 2:6)
    save_periodic_history(history_panels, joinpath(output, "shear_decay.png"), 6)

    for (group, title_text) in zip(forms, titles)
        series = series_for(group)
        isempty(series) && continue
        slope = any(count(==(id), primary.method)>1 for (id, _) in series)
        key = periodic_key("$(study_title(group,title_text))\nt = $end_time · time-RMS",
                           heading(group), last.(series);
                           points=true,
                           reference=slope ? ("First order (1/N)", :dot) : nothing)
        push!(refinement_panels, key)
        for (field, name) in zip(metrics,
                ("Velocity error [%]", "Shear amplitude error [%]",
                 "Cross-stream velocity [%]", "Absolute pressure RMS"))
            p = plot(; title=name, xlabel="Particles per axis (N)", legend=false,
                     xticks=(levels, string.(levels)),
                     xlims=(first(levels)/1.05, last(levels)*1.05), xscale=:log2,
                     yscale=:log10)
            guide_drawn = false
            for (id, sty) in series
                g = primary[primary.method .== id, :]
                y = g[!, field] .* (field === :pressure_rms ? 1 : 100)
                _, color, linestyle = styles[sty]
                plot!(p, g.n, y; color, linestyle, marker=markers[sty])
                if !guide_drawn && length(y)>1 && first(y)>0
                    plot!(p, g.n, first(y) .* first(g.n) ./ g.n; color=:black, ls=:dot)
                    guide_drawn = true
                end
            end
            push!(refinement_panels, p)
        end
    end
    foreach(i -> share_y_limits!(refinement_panels[i:5:end]), 2:5)
    nr = length(refinement_panels) ÷ 5
    savefig(plot(refinement_panels...; panel_layout..., layout=(nr, 5), size=(2080, 320nr)),
            joinpath(output, "shear_wave.png"))
    if !isempty(probes)
        frozen = sort(vcat(probes...), [:method, :seed, :dt_scale, :n, :time, :iterations])
        for g in groupby(frozen, [:method, :seed, :dt_scale, :n, :time])
            @assert first(g.iterations) == 0
        end
        CSV.write(joinpath(output, "shear_frozen_rates.csv"), frozen)
    end
    if !isempty(probes) && "projected" in primary.method
        proj = primary[primary.method .== "projected", :]
        select = frozen[(frozen.method .== "projected") .& (frozen.seed .== plot_seed) .& (frozen.dt_scale .== plot_dt_scale) .& (frozen.n .== maximum(proj.n)) .& (frozen.time .== maximum(proj.t_end)),
                        :]
        if !isempty(select)
            p = plot(; title="Shift-induced density rates · projected runs",
                     xlabel="Particles per axis",
                     ylabel="Time-RMS [density / time]", xticks=(levels, string.(levels)),
                     xscale=:log2, yscale=:log10)
            for (f, l, col, ls) in ((:raw_before, "Raw · before", :teal, :dash),
                 (:raw_shift, "Raw · after 5", :teal, :solid),
                 (:shepard_before, "Shepard · before", :purple, :dash),
                 (:shepard_shift, "Shepard · after 5", :purple, :solid))
                plot!(p, proj.n, proj[!, f]; color=col, linestyle=ls, marker=:circle,
                      label=l)
            end
            rates_panel = p
            p = plot(; title="Frozen final state · finest grid",
                     xlabel="Raw-projection iterations",
                     ylabel="RMS / pre-projection RMS", yscale=:log10)
            for (f, l, col) in
                ((:raw, "Raw sum", :teal), (:shepard, "Full Shepard", :purple))
                plot!(p, eachindex(select.iterations), select[!, f] ./ first(select[!, f]);
                      xticks=(eachindex(select.iterations), string.(select.iterations)),
                      color=col, marker=:circle, label=l)
            end
            savefig(plot(rates_panel, p; panel_layout..., layout=(1, 2), size=(1240, 340),
                         legend=:outerright),
                    joinpath(output, "shear_projection.png"))
        end
    end
end
