# Helpers shared by the vortex street plot scripts and the tests.
using Statistics: mean, std

# Read a single time series from the data written by the `PostprocessCallback`.
function vortex_street_series(data, name)
    # The `PostprocessCallback` appends the system name and index, e.g. `_structure_1`.
    keys_matching = filter(startswith(name * "_"), collect(keys(data)))
    length(keys_matching) == 1 || throw(ArgumentError("expected one series for $name"))

    series = data[only(keys_matching)]
    times, values = series["time"], series["values"]
    length(times) == length(values) ||
        throw(ArgumentError("$name has different numbers of timestamps and samples"))

    finite_sample(x) = x isa Real && isfinite(x)
    all(finite_sample, times) && all(finite_sample, values) ||
        throw(ArgumentError("$name contains invalid timestamps or samples"))

    return (; times=Float64.(times), values=Float64.(values))
end

function vortex_street_result(data)
    lift = vortex_street_series(data, "lift_coefficient")
    drag = vortex_street_series(data, "drag_coefficient")
    wake = vortex_street_series(data, "wake_velocity_y")

    # All three series share the same sampling grid and analysis window.
    times = lift.times
    times == drag.times == wake.times ||
        throw(ArgumentError("lift, drag, and wake timestamps must match"))

    return (; times, lift=lift.values, drag=drag.values, wake=wake.values)
end

# Compute the power spectrum of a uniformly sampled signal, normalized such that the power
# over all nonzero frequencies sums to one.
# Return the frequency of the highest peak and the fraction of the power in the bins
# around this peak. A low fraction indicates that the signal is not a clean oscillation.
# Return `NaN` if there is no peak above the lowest nonzero frequency.
function shedding_spectrum(signal, dt)
    n = length(signal)
    samples = 0:(n - 1)

    # The Hann window limits leakage when the window contains a non-integer number of
    # cycles. Subtract the signal mean before applying the window.
    windowed = (signal .- mean(signal)) .* (0.5 .- 0.5 .* cospi.(2 .* samples ./ (n - 1)))

    # Power at the frequencies `k / (n * dt)` for `k = 0, ..., n/2`. Since the signal has
    # no imaginary part, the negative frequencies mirror these and add no information.
    bins = 0:fld(n, 2)
    frequencies = bins / (n * dt)
    power = [abs2(sum(windowed .* cispi.(-2k / n .* samples))) for k in bins]

    # Frequency zero is the mean of the signal, not an oscillation.
    power[1] = 0
    total_power = sum(power)

    # A constant signal has no peak to report.
    if iszero(total_power)
        return (; frequencies, power, peak_frequency=NaN, band_fraction=NaN)
    end
    power ./= total_power

    # The lowest nonzero frequency corresponds to one cycle over the whole window.
    # A peak there indicates a drift or (up to rounding errors) a constant signal,
    # not vortex shedding.
    peak = argmax(power)
    peak == 2 && return (; frequencies, power, peak_frequency=NaN, band_fraction=NaN)

    # Include the peak and its immediate neighbors.
    band = max(2, peak - 1):min(length(power), peak + 1)

    return (; frequencies, power, peak_frequency=frequencies[peak],
            band_fraction=sum(@view power[band]))
end

function analyze_vortex_street(result; t_start=6.0, cylinder_diameter=0.1,
                               prescribed_velocity=1.0)
    (; times, lift, drag, wake) = result

    start = findfirst(>=(t_start), times)
    isnothing(start) && throw(ArgumentError("no samples at or after t_start = $t_start"))
    length(times) - start + 1 >= 4 ||
        throw(ArgumentError("need at least four samples at or after t_start = $t_start"))

    # The DFT assumes uniform sampling.
    steps = diff(times)
    dt = (last(times) - first(times)) / length(steps)
    all(step -> step > 0 && isapprox(step, dt), steps) ||
        throw(ArgumentError("timestamps must have positive, uniform spacing"))

    lift_cut = @view lift[start:end]
    drag_cut = @view drag[start:end]
    wake_cut = @view wake[start:end]

    # Lift and transverse wake velocity oscillate at the shedding frequency.
    # The wake sensor can still resolve that frequency when the forces are noisy.
    lift_spectrum = shedding_spectrum(lift_cut, dt)
    wake_spectrum = shedding_spectrum(wake_cut, dt)
    strouhal_scale = cylinder_diameter / prescribed_velocity

    # Estimate the lift amplitude from the variation about the mean rather than from a
    # single noisy maximum. The factor `sqrt(2)` is exact for a sinusoid.
    return (; time_window=(times[start], last(times)),
            frequencies=lift_spectrum.frequencies,
            lift_power=lift_spectrum.power, wake_power=wake_spectrum.power,
            lift_band_fraction=lift_spectrum.band_fraction,
            wake_band_fraction=wake_spectrum.band_fraction,
            strouhal_lift=(lift_spectrum.peak_frequency * strouhal_scale),
            strouhal_wake=(wake_spectrum.peak_frequency * strouhal_scale),
            mean_drag=mean(drag_cut), peak_drag=maximum(drag_cut),
            peak_lift=maximum(lift_cut),
            lift_amplitude=sqrt(2) * std(lift_cut))
end
