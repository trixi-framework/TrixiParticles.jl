using CSV: CSV
using DataFrames: DataFrame, groupby
using Plots
using Statistics: median

output_directory = joinpath("out", "corrections_periodic", "tgv_2d")
# Keep the correction sweep and the Shepard + gradient shifting comparison in
# separate panels even when the two studies use the same relaxed particles.
shift_group = "wcsph_summation_shifts"
function plot_input(filename)
    path = joinpath(output_directory, filename)
    isfile(path) || return nothing
    table = CSV.read(path, DataFrame)
    filter!(row -> !(row.method in ("volume_estimator_gradient", "partition_gradient")),
            table)
    shift_path = joinpath(output_directory, "wcsph_shifts", filename)
    if isfile(shift_path)
        shifts = CSV.read(shift_path, DataFrame)
        filter!(r -> r.option != "sun_scaled", shifts)
        isempty(shifts) && return table
        all(r -> r.formulation == "wcsph_summation" && r.method == "shepard_gradient" &&
                 r.initial_distribution == "relaxed" && r.relaxation_seed == 1234,
            eachrow(shifts)) ||
            error("Unexpected WCSPH shifting comparison in $shift_path")
        if filename == "tgv_decay.csv" && 32 in shifts.resolution
            missing_options = setdiff(unique(shifts.option),
                                      shifts.option[shifts.resolution .== 32])
            isempty(missing_options) ||
                error("Missing 32² shifting histories: $missing_options")
        end
        # Show the correction sweep's Shepard + gradient case again as a common
        # reference in the shift panels (only for matching run settings).
        if hasproperty(table, :density_neutral_iterations)
            keys = (:resolution, :initial_distribution, :relaxation_seed, :sound_speed,
                    :kernel, :h_over_dx, :epsilon, :dt_max, :diffusion_delta)
            if filename == "tgv_timings.csv"
                keys = (keys..., :threads, :cpu, :julia_version, :t_end)
            end
            configs = Set(Tuple(r[k] for k in keys) for r in eachrow(shifts))
            baseline = filter(table) do r
                r.formulation == "wcsph_summation" && r.method == "shepard_gradient" &&
                    r.shifting == "sun2019" && isequal(r.shifting_speed, 1.0) &&
                    isequal(r.density_neutral_iterations, 0) &&
                    Tuple(r[k] for k in keys) in configs
            end
            baseline.option = fill("sun_fixed", size(baseline, 1))
            shifts = vcat(shifts, baseline; cols=:union)
        end
        shifts.formulation = fill(shift_group, size(shifts, 1))
        shifts.method = shifts.option
        return vcat(table, shifts; cols=:union)
    end
    return table
end
data = plot_input("tgv_decay.csv")
timings = plot_input("tgv_timings.csv")
summaries = plot_input("tgv_summary.csv")
solver_names = Dict("edac" => "EDAC (summation)", "edac_continuity" => "EDAC (continuity)",
                    "wcsph_summation" => "WCSPH (summation)",
                    "wcsph_continuity" => "WCSPH (continuity)",
                    shift_group => "WCSPH (summation) · relaxed")
if hasproperty(data, :initial_distribution)
    for formulation in unique(data.formulation)
        formulation == shift_group && continue
        layouts = unique(data.initial_distribution[data.formulation .== formulation])
        length(layouts) == 1 || error("Mixed particle layouts for $formulation: $layouts")
        ismissing(only(layouts)) || (solver_names[formulation] *= " · $(only(layouts))")
    end
end
for formulation in unique(data.formulation)
    study = if formulation == shift_group
        "Shepard + gradient fixed"
    else
        history = data[data.formulation .== formulation, :]
        shifts = unique(history.shifting)
        if length(shifts) == 1 && only(shifts) == "sun2019"
            speeds = hasproperty(history, :shifting_speed) ?
                     unique(skipmissing(history.shifting_speed)) : []
            length(speeds) == 1 ? "Sun shifting · speed $(only(speeds))" : "Sun shifting"
        else
            "Shifting: $(join(shifts, ", "))"
        end
    end
    solver_names[formulation] *= "\n$study"
end
legend_heading(formulation) = formulation == shift_group ? "Shifting method" : "Correction"
include(joinpath(@__DIR__, "..", "general", "periodic_plot_style.jl"))
function study_key(formulation, methods, detail; kwargs...)
    periodic_key("$(solver_names[formulation])\n$detail", legend_heading(formulation),
                 methods; kwargs...)
end

panels = Plots.Plot[]
time_range = extrema(data.time)
function has_pressure(series)
    hasproperty(series, :pressure_noise) && all(!ismissing, series.pressure_noise)
end
has_pressure_data = hasproperty(data, :pressure_noise) &&
                    any(!ismissing, data.pressure_noise)
for runs in groupby(data, [:resolution, :formulation]; sort=true)
    n = first(runs.resolution)
    key = study_key(first(runs.formulation), unique(runs.method), "$(n) × $n";
                    reference=("Exact energy", :dash))
    time_panel(title) = plot(; title, xlabel="Time", xlims=time_range, legend=false)
    energy = time_panel("Kinetic energy  K(t)/K(0)")
    residual = time_panel("Energy deviation [%]")
    velocity = time_panel("Velocity error · relative L₂ [%]")
    pressure = time_panel("Pressure error · mean-removed RMS")
    show_pressure = has_pressure_data && any(has_pressure, groupby(runs, :method))
    for series in groupby(runs, :method)
        method = first(series.method)
        label, color, linestyle = get(styles, method, (method, "#333333", :solid))
        plot!(energy, series.time, series.energy_ratio; color, linestyle, label=false)
        plot!(residual, series.time,
              100 .* (series.energy_ratio ./ series.energy_ratio_exact .- 1);
              color, linestyle)
        plot!(velocity, series.time, 100 .* series.velocity_l2_error; color, linestyle,
              label)
        has_pressure(series) &&
            plot!(pressure, series.time, series.pressure_noise; color, linestyle, label)
    end
    ref = first(groupby(runs, :method))
    plot!(energy, ref.time, ref.energy_ratio_exact; color=:black, linestyle=:dash,
          label="Exact (2D)")
    hline!(residual, [0.0]; color=:gray, linewidth=0.8)
    append!(panels, (key, energy, residual, velocity))
    if has_pressure_data
        show_pressure ||
            plot!(pressure; title="Pressure not recorded", axis=false, legend=false)
        push!(panels, pressure)
    end
end
ncols = has_pressure_data ? 5 : 4
rows = length(panels) ÷ ncols
# Apply once across all grids and formulations, before rendering the short blocks.
for col in 2:ncols
    share_y_limits!(panels[col:ncols:end])
end
plot_file = joinpath(output_directory, "tgv_decay.png")
save_periodic_history(panels, plot_file, ncols)
println("Wrote $plot_file")

# Compare the same final time and, within each study, the same saved times across grids. Logarithmic
# axes make a slope of -1 in particles per axis correspond to first order in Δx.
solvers = unique(data.formulation)
function scaling_panel(title, levels; kwargs...)
    xmin, xmax = extrema(levels)
    plot(; title, xlabel="Particles per axis (N)", xscale=:log2,
         xlims=(xmin / 1.05, xmax * 1.05), xticks=(levels, string.(levels)), legend=false,
         kwargs...)
end

times = sort(unique(data.time))
function time_rms_error(series, field)
    # Trapezoidal integral of squared spatial RMS errors using these actual times.
    order = sortperm(series.time)
    t = series.time[order]
    e2 = abs2.(series[!, field][order])
    return sqrt(sum(diff(t) .* (e2[1:(end - 1)] + e2[2:end])) / (2 * (last(t) - first(t))))
end
resolution_panels = Plots.Plot[]
performance_panels = Plots.Plot[]
velocity_error_panels = Plots.Plot[]
pressure_error_panels = Plots.Plot[]
levels = sort(unique(data.resolution))
timed_levels = isnothing(timings) ? Int[] : sort(unique(timings.resolution))
function case_keys(table)
    layout = hasproperty(table, :initial_distribution) ? table.initial_distribution :
             fill(missing, size(table, 1))
    seed = hasproperty(table, :relaxation_seed) ? table.relaxation_seed :
           fill(missing, size(table, 1))
    # Lattice runs do not use an RNG, including older timing rows without a seed.
    effective_seed = map((l, s) -> isequal(l, "lattice") ? missing : s, layout, seed)
    Set(zip(table.formulation, table.method, table.resolution, table.kernel, table.epsilon,
            table.h_over_dx, table.shifting, table.diffusion_delta, layout, effective_seed))
end
if timings !== nothing
    only(unique(timings.t_end)) == last(times) || error("Mismatched benchmark end times")
    issubset(case_keys(timings), case_keys(data)) ||
        error("Timing results must be a subset of the accuracy cases")
end
if summaries !== nothing
    case_keys(data) == case_keys(summaries) || error("Mismatched accuracy summary cases")
end
only(unique(data.kernel)) # one kernel per comparison figure
for formulation in solvers
    history = data[data.formulation .== formulation, :]
    endpoint = scaling_panel("Final velocity error [%]", levels; yscale=:log10)
    saved_times = sort(unique(history.time))
    peak = scaling_panel("Peak velocity error [%]", levels; yscale=:log10)
    rms_panel = scaling_panel("Time-RMS velocity error [%]", levels; yscale=:log10)
    p_panel = scaling_panel("Time-RMS pressure error\n(mean removed, pressure units)",
                            levels; yscale=:log10)
    late_panel = scaling_panel("Last-period mean velocity error [%]", levels; yscale=:log10)
    methods_for_solver = unique(history.method)
    reference_method = "gradient" in methods_for_solver ? "gradient" :
                       first(methods_for_solver)
    for runs in groupby(history, :method)
        method = first(runs.method)
        label, color, linestyle = get(styles, method, (method, "#333333", :solid))
        groups = groupby(runs, :resolution; sort=true)
        ns = [first(s.resolution) for s in groups]
        all(s -> sort(s.time) == saved_times, groups) ||
            error("Mismatched output times for $method")
        final_errors = [100 * s.velocity_l2_error[argmax(s.time)] for s in groups]
        peak_errors = [100 * maximum(s.velocity_l2_error) for s in groups]
        rms_errors = [100 * time_rms_error(s, :velocity_l2_error) for s in groups]
        pressure_groups = filter(has_pressure, collect(groups))
        if !isempty(pressure_groups)
            plot!(p_panel, [first(s.resolution) for s in pressure_groups],
                  [time_rms_error(s, :pressure_noise) for s in pressure_groups];
                  label, color, linestyle, marker=get(markers, method, :circle))
        end
        for (panel, errs) in
            ((endpoint, final_errors), (rms_panel, rms_errors), (peak, peak_errors))
            plot!(panel, ns, errs; label, color, linestyle,
                  marker=get(markers, method, :circle))
            if method == reference_method && length(ns) > 1
                plot!(panel, ns, (first(errs)/2) .* first(ns) ./ ns; color=:gray,
                      linestyle=:dot,
                      label="First order (1/N)")
            end
        end
        if summaries !== nothing
            rows_summary = summaries[(summaries.formulation .== formulation) .& (summaries.method .== method),
                                     :]
            order = sortperm(rows_summary.resolution)
            plot!(late_panel, rows_summary.resolution[order],
                  100 .* rows_summary.late_mean_error[order]; label, color, linestyle,
                  marker=get(markers, method, :circle))
        end
    end
    key = study_key(formulation, methods_for_solver,
                    "t = $(last(times)) · $(length(saved_times)) samples";
                    points=true,
                    reference=length(unique(history.resolution)) > 1 ?
                              ("First order (1/N)", :dot) : nothing)
    append!(resolution_panels, (key, endpoint, rms_panel, peak))
    append!(velocity_error_panels, (endpoint, rms_panel, peak))
    summaries === nothing || push!(resolution_panels, late_panel)
    summaries === nothing || push!(velocity_error_panels, late_panel)
    if has_pressure_data
        isempty(p_panel.series_list) &&
            plot!(p_panel; title="Pressure not recorded", axis=false, legend=false)
        push!(resolution_panels, p_panel)
        push!(pressure_error_panels, p_panel)
    end
    timings === nothing && continue
    trials = timings[timings.formulation .== formulation, :]
    isempty(trials) && continue
    threads = only(unique(trials.threads))
    # When only one grid was timed, avoid placing every marker at the same N.
    if formulation == shift_group && length(unique(trials.resolution)) == 1
        n = only(unique(trials.resolution))
        groups = groupby(trials, :method)
        options = [first(s.method) for s in groups]
        labels = [styles[key][1] for key in options]
        colors = [styles[key][2] for key in options]
        med = [median(s.seconds) for s in groups]
        span = (med .- [minimum(s.seconds) for s in groups],
                [maximum(s.seconds) for s in groups] .- med)
        ref = findfirst(==("sun_fixed"), options)
        attrs = (; xticks=(eachindex(labels), labels), xrotation=20, legend=false,
                 markercolor=colors, markersize=6, xlims=(0.5, length(labels) + 0.5))
        push!(performance_panels,
              study_key(formulation, options, "$(n)² · $threads threads"; points=true),
              scatter(eachindex(med), med; attrs..., yerror=span, yscale=:log10,
                      title="Median solve time [s]"),
              isnothing(ref) ?
              plot(; title="Sun baseline not timed", axis=false, legend=false) :
              scatter(eachindex(med), med ./ med[ref]; attrs..., yscale=:log2,
                      title="Time / Sun time"))
        continue
    end
    baseline_method = formulation == shift_group ? "sun_fixed" : "none"
    baseline = Dict(first(s.resolution) => median(s.seconds)
                    for s in
                        groupby(trials[trials.method .== baseline_method, :], :resolution))
    runtime = scaling_panel("Median solve time [s] · min–max", timed_levels; yscale=:log10)
    relative = scaling_panel(formulation == shift_group ? "Time / Sun time" :
                             "Time / uncorrected time",
                             timed_levels; yscale=:log2, yformatter=:plain)
    for runs in groupby(trials, :method)
        method = first(runs.method)
        label, color, linestyle = get(styles, method, (method, "#333333", :solid))
        groups = groupby(runs, :resolution; sort=true)
        ns = [first(s.resolution) for s in groups]
        med = [median(s.seconds) for s in groups]
        span = (med - [minimum(s.seconds) for s in groups],
                [maximum(s.seconds) for s in groups] - med)
        plot!(runtime, ns, med; yerror=span, label, color, linestyle,
              marker=get(markers, method, :circle))
        ids = findall(n -> haskey(baseline, n), ns)
        isempty(ids) ||
            plot!(relative, ns[ids], med[ids] ./ [baseline[ns[i]] for i in ids];
                  label, color, linestyle, marker=get(markers, method, :circle))
    end
    isempty(baseline) && plot!(relative; title="Baseline not timed", axis=false)
    push!(performance_panels,
          study_key(formulation, unique(trials.method), "$threads threads"; points=true),
          runtime, relative)
end
share_y_limits!(velocity_error_panels)
share_y_limits!(pressure_error_panels)
resolution_plot = joinpath(output_directory, "tgv_error_vs_resolution.png")
nmetrics = length(resolution_panels) ÷ length(solvers)
savefig(plot(resolution_panels...; panel_layout..., layout=(length(solvers), nmetrics),
             size=(400 * nmetrics, 320 * length(solvers))),
        resolution_plot)
println("Wrote $resolution_plot")
if !isempty(performance_panels)
    share_y_limits!(performance_panels[2:3:end]) # absolute solve time
    share_y_limits!(performance_panels[3:3:end]) # relative cost
    performance_plot = joinpath(output_directory, "tgv_performance.png")
    nrows = length(performance_panels) ÷ 3
    savefig(plot(performance_panels...; panel_layout..., layout=(nrows, 3),
                 size=(1380, 320 * nrows)), performance_plot)
    println("Wrote $performance_plot")
end
