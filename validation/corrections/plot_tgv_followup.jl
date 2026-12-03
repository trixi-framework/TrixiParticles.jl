# Postprocess the runs from investigate_tgv_refinement.jl.
using CSV, DataFrames, Plots, TrixiParticles
using Statistics: median

include("tgv_protocol.jl")

let
    output = get(ARGS, 1, joinpath("out", "corrections_periodic", "tgv_2d", "followup"))
    panel_dir = dirname(output)
    history(tag, n) = CSV.read(joinpath(output, "$(tag)_$n", "tgv_decay.csv"), DataFrame)
    summary(tag,
            n) = only(eachrow(CSV.read(joinpath(output, "$(tag)_$n", "tgv_summary.csv"),
                                       DataFrame)))
    avg2(t,
         y) = sum(diff(t) .* (abs2.(y[1:(end - 1)]) .+ abs2.(y[2:end]))) /
              (2 * (last(t) - first(t)))
    rms(t, y) = sqrt(avg2(t, y))
    edac_rows, wc_rows, burst_rows, cost_rows = (NamedTuple[] for _ in 1:4)
    edac_plot = plot(xlabel="Sound speed", ylabel="Time-RMS velocity error [%]",
                     title="EDAC summation · relaxed, no corrections",
                     xticks=([10, 20, 40], ["10", "20", "40"]), xscale=:log2,
                     ylims=(0, 0.10))
    for (n, color) in ((128, :teal), (192, :darkorange)),
        (law, style) in (("fixedalpha", :solid), ("fixeddiff", :dash))
        for c in (10, 20, 40)
            study = "edac_c$(c)_$(c == 10 ? "fixedalpha" : law)"
            h = history(study, n)
            s = summary(study, n)
            @assert s.method == "none" && s.shifting_speed == 1 &&
                    s.initial_mass_sound_speed == 10
            @assert s.sound_speed == c && s.initial_distribution == "relaxed" &&
                    length(h.time) == 401
            @assert s.pressure_diffusivity ≈ (2.5 / n) * (law == "fixedalpha" ? c : 10) / 16
            approx_error = [tgv_compressibility_estimate(t, c, h.nu[1];
                                                         pressure_diffusivity=s.pressure_diffusivity)
                            for t in h.time]
            push!(edac_rows,
                  (; n, c, law, alpha=s.edac_pressure_alpha, nu_p=s.pressure_diffusivity,
                   velocity=s.time_rms_error, pressure=rms(h.time, h.pressure_noise),
                   estimated_curl_free_velocity=rms(h.time, approx_error),
                   energy=s.peak_energy_deviation))
        end
        points = edac_rows[(end - 2):end]
        plot!(edac_plot, [r.c for r in points], [100r.velocity for r in points];
              color, ls=style, marker=:circle,
              label="$n · $(law == "fixedalpha" ? "fixed α" : "fixed νₚ")")
    end

    pressure_plot = plot(xlabel="Particles per axis",
                         ylabel="Pressure RMS [pressure units]",
                         title="WCSPH summation · Shepard + gradient", xticks=[128, 192],
                         ylims=(0, 0.015))
    for (tag, seed, style) in
        (("wc_pressure", 1234, :solid), ("wc_pressure_repeat", 2026, :dash),
         ("wc_pressure_nocorrection", 1234, :solid))
        for n in (128, 192)
            h = history(tag, n)
            @assert h.relaxation_seed[1] == seed && h.pressure_mode_cutoff[1] == 3
            @assert all(isapprox.(h.pressure_noise .^ 2,
                                  h.pressure_low_rms .^ 2 .+ h.pressure_residual_rms .^ 2;
                                  rtol=1e-8, atol=1e-14))
            total = rms(h.time, h.pressure_noise)
            low = rms(h.time, h.pressure_low_rms)
            remainder = rms(h.time, h.pressure_residual_rms)
            push!(wc_rows,
                  (; n, seed, method=h.method[1], total, low, remainder,
                   residual_variance_fraction=(remainder / total)^2,
                   bias_rms=rms(h.time, h.pressure_bias),
                   velocity=summary(tag, n).time_rms_error))
        end
        tag == "wc_pressure_nocorrection" && continue
        points = wc_rows[(end - 1):end]
        for (key, col) in ((:low, :teal), (:remainder, :darkorange))
            plot!(pressure_plot, [r.n for r in points],
                  [getproperty(r, key) for r in points];
                  color=col, ls=style, marker=:circle, label="$key · seed $seed")
        end
    end

    burst_plot = plot(xlabel="Time", ylabel="Relative velocity error [%]",
                      title="Continuity density · lattice, no corrections")
    for (tag, col) in (("edac_burst", :teal), ("wc_burst", :darkorange)),
        (n, style) in ((128, :dash), (192, :solid))
        h = history(tag, n)
        @assert length(h.time) == 201 && h.initial_distribution[1] == "lattice" &&
                h.method[1] == "none"
        e = h.velocity_l2_error;
        t = h.time;
        coarse = 1:10:length(t)
        between(a, b) = findall(x -> a <= x <= b, t)
        windows = map(((0.0, 0.1), (0.1, 0.25), (0.25, 0.5))) do (a, b)
            ids = between(a, b);
            rms(t[ids], e[ids])
        end
        push!(burst_rows,
              (; n, formulation=h.formulation[1], rms_201=rms(t, e),
               rms_21=rms(t[coarse], e[coarse]),
               peak_201=maximum(e), peak_21=maximum(e[coarse]), peak_time=t[argmax(e)],
               early_rms=windows[1], burst_rms=windows[2], late_rms=windows[3]))
        plot!(burst_plot, t, 100 .* e; color=col, ls=style,
              label="$(tag == "edac_burst" ? "EDAC" : "WCSPH") · $n")
    end

    # Compare against the original trials, even after the verified repeats have
    # been promoted to the top-level performance panel.
    function original_timings(name, path)
        archive = joinpath(output, "archived_timings", name)
        return CSV.read(isfile(archive) ? archive : path, DataFrame)
    end
    main = original_timings("corrections.csv", joinpath(panel_dir, "tgv_timings.csv"))
    options = original_timings("shifts.csv",
                               joinpath(panel_dir, "wcsph_shifts", "tgv_timings.csv"))
    old(k,
        n) = k == 0 ?
             main[(main.formulation .== "wcsph_summation") .& (main.method .== "shepard_gradient") .& (main.resolution .== n),
                  :] :
             options[(options.option .== "projection5") .& (options.resolution .== n), :]
    cost_plot = plot(xlabel="Particles per axis", ylabel="Median full solve [s] · min–max",
                     title="Four threads · warmed timing trials", xticks=[32, 64],
                     yscale=:log10)
    for (k, col) in ((0, :teal), (5, :darkorange)),
        (label, style) in (("archived", :dash), ("isolated", :solid))
        for n in (32, 64)
            tt = label == "archived" ? old(k, n) :
                 CSV.read(joinpath(output, "timings_$(n)_k$k", "tgv_timings.csv"),
                          DataFrame)
            @assert all(==(4), tt.threads) && all(==(k), tt.density_neutral_iterations) &&
                    only(unique(tt.t_end)) == 0.5
            @assert nrow(tt) == (label == "archived" ? 3 : 5)
            push!(cost_rows,
                  (; n, iterations=k, protocol=label, trials=nrow(tt),
                   seconds=median(tt.seconds),
                   fastest=minimum(tt.seconds), slowest=maximum(tt.seconds),
                   min_steps=minimum(tt.accepted_steps),
                   max_steps=maximum(tt.accepted_steps)))
        end
        pp=cost_rows[(end - 1):end];
        med=[r.seconds for r in pp]
        plot!(cost_plot, [r.n for r in pp], med; color=col, ls=style, marker=:circle,
              yerror=(med .- [r.fastest for r in pp], [r.slowest for r in pp] .- med),
              label="$(k==0 ? "Sun" : "Projected (5)") · $label")
    end
    for (name, table) in (("edac_sound_speed", edac_rows), ("wc_pressure_scales", wc_rows),
         ("continuity_transient", burst_rows), ("repeat_timings", cost_rows))
        CSV.write(joinpath(output, "$name.csv"), table)
    end
    savefig(plot(edac_plot, pressure_plot, burst_plot, cost_plot; layout=(2, 2),
                 size=(1200, 820),
                 legendfontsize=8, linewidth=2, margin=5Plots.mm),
            joinpath(output, "tgv_followup.png"))
end
