using LinearAlgebra: dot

if !isdefined(@__MODULE__, :relax_periodic_particles!)
    include(joinpath(examples_dir(), "preprocessing", "relax_periodic_particles.jl"))
end
if !isdefined(@__MODULE__, :SunShiftingStudy)
    include(joinpath(validation_dir(), "general", "sun_shifting.jl"))
end

function tgv_initial_condition(n, distribution, seed, c)
    dx = 1.0 / n
    coordinates = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
    if distribution === :relaxed
        box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
        relax_periodic_particles!(coordinates, dx, box; seed)
    elseif distribution !== :lattice
        throw(ArgumentError("initial_distribution must be :relaxed or :lattice"))
    end
    p(x) = -(cospi(4x[1]) + cospi(4x[2])) / 4
    v(x) = SVector(-cospi(2x[1]) * sinpi(2x[2]), sinpi(2x[1]) * cospi(2x[2]))
    return InitialCondition(; coordinates, density=x -> 1 + p(x) / c^2,
                            pressure=p, velocity=v, particle_spacing=dx)
end

# The analytic pressure has wavelength L/2 (L=1). Resolve its acoustic period
# at c with at least ten samples, and use one extra stop at the late window's start.
function tgv_sample_times(t_end, c, n_intervals)
    period = 0.5 / c
    n = isnothing(n_intervals) ? max(1, ceil(Int, 10t_end / period)) : n_intervals
    n >= 1 || throw(ArgumentError("n_intervals must be positive"))
    times = collect(range(0.0, t_end; length=n + 1))
    if isnothing(n_intervals) && t_end > period
        start = t_end - period
        i = searchsortedfirst(times, start)
        if i > 1 && isapprox(times[i - 1], start)
            times[i - 1] = start
        elseif isapprox(times[i], start)
            times[i] = start
        else
            insert!(times, i, start)
        end
    end
    return times
end

# Relative RMS of the quasi-steady O(Ma²) curl-free velocity correction of weakly
# compressible Taylor–Green flow, ∇⋅v₁ = -(1/c²) Dp₀/Dt with the incompressible p₀, v₀.
# With F = exp(-8π²νt), ∂p₀/∂t gives -(πνF²/c²)(sin4πx, sin4πy) and v₀⋅∇p₀ gives
# ∇[F³(sin2πx sin6πy - sin6πx sin2πy)/(80πc²)]. The deviation of a WCSPH solution from
# the incompressible reference also includes acoustic and vortical parts of similar size,
# so this is an order-of-magnitude estimate of the error floor, not a correction.
function tgv_compressibility_estimate(t, c, nu; pressure_diffusivity=0.0)
    F = exp(-8pi^2 * nu * t)
    # EDAC has an additional ν_p Δp in its pressure equation. Since the TGV
    # pressure decays as F² and Δp = -16π² p, only the decay term changes.
    return sqrt(2 * ((pi * (nu - pressure_diffusivity) * F)^2 + (sqrt(20) * F^2 / 80)^2)) /
           c^2
end

# Leading curl-free adjustment at t=0 whose divergence is
# (κ Δp - ∂ₜp - v⋅∇p)/c². This prepares a continuum pressure rate, not the
# exact discrete RHS. κ is the scheme's nominal pressure/density diffusivity.
function tgv_rate_adjustment(x, nu, kappa, c)
    X, Y = 2x[1], 2x[2]
    decay = -pi * (nu - kappa) * SVector(sinpi(2X), sinpi(2Y))
    advection = SVector(cospi(X)*sinpi(3Y) - 3cospi(3X)*sinpi(Y),
                        3sinpi(X)*cospi(3Y) - sinpi(3X)*cospi(Y)) / 40
    return (decay + advection) / c^2
end

function prepare_tgv_rate!(ic, nu, kappa, c)
    for (x, v) in zip(eachcol(ic.coordinates), eachcol(ic.velocity))
        v .+= tgv_rate_adjustment(x, nu, kappa, c)
    end
    return ic
end

function tgv_error_summary(history, c)
    times = [row.time for row in history]
    errors = [row.velocity_l2_error for row in history]
    start = max(first(times), last(times) - 0.5 / c)
    i = min(searchsortedlast(times, start), length(times) - 1)
    # Interpolate at the start of the late window if it was not saved.
    fraction = (start - times[i]) / (times[i + 1] - times[i])
    start_error = (1 - fraction) * errors[i] + fraction * errors[i + 1]
    late_times = [start; times[(i + 1):end]]
    late_errors = [start_error; errors[(i + 1):end]]
    integral(t, f) = sum(diff(t) .* (f[1:(end - 1)] .+ f[2:end])) / 2
    return (; final_error=last(errors), peak_error=maximum(errors),
            time_rms_error=sqrt(integral(times, abs2.(errors)) /
                                (last(times) - first(times))),
            late_mean_error=integral(late_times, late_errors) / (last(times) - start),
            peak_energy_deviation=maximum(row -> abs(row.energy_ratio /
                                                     row.energy_ratio_exact - 1), history))
end

# Diagnostic Fourier coefficients, using the particles as a mass quadrature.
# They are not an exact orthogonal decomposition on a nonuniform cloud.
function tgv_low_modes(coords, errors, mass, ref2, modes)
    longitudinal = transverse = 0.0
    for kx in (-modes):modes, ky in (-modes):modes
        kx == ky == 0 && continue
        k = SVector(kx, ky)
        direction = k / sqrt(dot(k, k))
        fx = fy = 0.0im
        for a in eachindex(mass)
            phase = mass[a] * cispi(-2 * dot(k, coords[a]))
            fx += phase * errors[a][1]
            fy += phase * errors[a][2]
        end
        longitudinal += abs2(direction[1] * fx + direction[2] * fy)
        transverse += abs2(-direction[2] * fx + direction[1] * fy)
    end
    scale = sum(mass) * ref2
    return sqrt(longitudinal / scale), sqrt(transverse / scale)
end

# Least-squares projection of the pressure error in the instantaneous mass metric.
# Remove the mass mean first and include a constant in the fit.
# Thus low_rms² + residual_rms² equals the *mean-removed* pressure error variance,
# even on irregular moving particles (a raw Fourier transform need not obey this).
function tgv_pressure_split(coords, dp, mass, modes)
    n = length(mass)
    k = (2modes + 1)^2
    k < n ||
        throw(ArgumentError("pressure_mode_cutoff needs fewer Fourier modes than particles"))
    weight = sqrt.(mass ./ sum(mass))
    basis = Matrix{Float64}(undef, n, k)
    basis[:, 1] .= weight
    column = 2
    for kx in 0:modes, ky in (-modes):modes
        kx == 0 && ky <= 0 && continue
        for i in eachindex(coords)
            x, y = coords[i]
            s, c = sincospi(2 * (kx * x + ky * y))
            basis[i, column] = weight[i] * c
            basis[i, column + 1] = weight[i] * s
        end
        column += 2
    end
    weighted_dp = weight .* (dp .- dot(mass, dp) / sum(mass))
    fitted = basis * (basis \ weighted_dp)
    return (; pressure_low_rms=sqrt(sum(abs2, fitted)),
            pressure_residual_rms=sqrt(sum(abs2, weighted_dp .- fitted)))
end
