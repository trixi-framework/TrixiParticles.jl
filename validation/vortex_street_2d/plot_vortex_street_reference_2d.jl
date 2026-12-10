using TrixiParticles
using TrixiParticles.JSON: JSON
using Plots

include(joinpath(@__DIR__, "vortex_street_utils.jl"))

# In Tafuni et al. (2018), the resolution factor is `0.01` (d/dx = 100, 5M particles).
# `resolution_factor = 0.02` results in 1.3M particles. The default `0.05` results in
# 200k particles.
resolution_factor = 0.05

# The flow is still developing at the beginning of the simulation, so only analyze the
# signals after the vortex shedding has become periodic.
t_start = 6.0

cylinder_diameter = 0.1
prescribed_velocity = 1.0
reynolds_number = 200
frequency_max = 6.0 # Hz; zoom in on the shedding peak

directory = joinpath(validation_dir(), "vortex_street_2d")
file_prefix = "validation_reference"

# Particle spacing relative to the cylinder diameter, e.g. `20` for a spacing of `d/20`.
particles_per_diameter = round(Int, 1 / resolution_factor)

# ==========================================================================================
# ==== Read and analyze results
result_path = joinpath(directory, "$(file_prefix)_$(particles_per_diameter).json")
result = vortex_street_result(JSON.parsefile(result_path))
analysis = analyze_vortex_street(result; t_start, cylinder_diameter, prescribed_velocity)

@info "Strouhal number from lift" round(analysis.strouhal_lift, digits=3)
@info "Lift peak-band power fraction" round(analysis.lift_band_fraction, digits=3)
@info "Strouhal number from wake velocity" round(analysis.strouhal_wake, digits=3)
@info "Wake velocity peak-band power fraction" round(analysis.wake_band_fraction, digits=3)
@info "Peak C_L in the analysis window" round(analysis.peak_lift, digits=3)
@info "Peak C_D in the analysis window" round(analysis.peak_drag, digits=3)
lift_amplitude = round(analysis.lift_amplitude, digits=3)
@info "C_L amplitude estimate (sqrt(2) * sample standard deviation)" lift_amplitude
@info "Mean C_D in the analysis window" round(analysis.mean_drag, digits=3)

# ==========================================================================================
# ==== Plot the results
# Show the full record, including startup transients excluded from the analysis.
figure_title = "Flow past a cylinder " *
               "(Re = $reynolds_number, Δx = d/$particles_per_diameter)"
time_limits = (first(result.times), last(result.times))
plot_coefficients = plot(result.times, result.lift, xlims=time_limits,
                         label="Lift", color=:red, linewidth=2)
plot!(plot_coefficients, result.times, result.drag,
      label="Drag", color=:blue, linewidth=2, title="Force coefficients", xlabel="t (s)",
      ylabel="Force coefficient", ylims=(-1, 3))
vline!(plot_coefficients, [t_start]; color=:gray, linestyle=:dash, label="Analysis starts")

plot_velocity = plot(result.times, result.wake, xlims=time_limits, legend=false,
                     color=:green, linewidth=2,
                     title="Wake velocity (2d downstream of the cylinder center)",
                     xlabel="t (s)", ylabel="v_y [m/s]")
vline!(plot_velocity, [t_start]; color=:gray, linestyle=:dash)

# The spectra are normalized over all nonzero frequencies, even when the plot is zoomed.
function spectrum_label(name, strouhal, fraction)
    isnan(strouhal) && return "$name: no shedding peak"
    st = round(strouhal, digits=3)
    percent = round(100 * fraction, digits=1)
    return "$name: St ≈ $st, $percent% in peak band"
end

bin_width = round(analysis.frequencies[2], sigdigits=2)
analysis_start, analysis_stop = analysis.time_window
spectrum_title = "Shedding spectra ($(analysis_start)–$analysis_stop s; Δf = $bin_width Hz)"
lift_label = spectrum_label("Lift", analysis.strouhal_lift, analysis.lift_band_fraction)
wake_label = spectrum_label("Wake", analysis.strouhal_wake, analysis.wake_band_fraction)
plot_spectrum = plot(analysis.frequencies[2:end], analysis.lift_power[2:end],
                     color=:red, label=lift_label, linewidth=2, legend=:topright,
                     xlims=(0, frequency_max), xlabel="Frequency (Hz)",
                     ylabel="Power fraction per bin", title=spectrum_title)
plot!(plot_spectrum, analysis.frequencies[2:end], analysis.wake_power[2:end];
      color=:green, linestyle=:dash, label=wake_label, linewidth=2)

p = plot(plot_coefficients, plot_velocity, plot_spectrum,
         plot_title=figure_title, layout=(3, 1), size=(800, 1000), dpi=600,
         top_margin=2Plots.mm, left_margin=5Plots.mm, right_margin=5Plots.mm)
