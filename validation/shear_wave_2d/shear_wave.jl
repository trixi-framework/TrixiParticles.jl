# Periodic decaying unidirectional shear. Advective acceleration, physical
# divergence and pressure gradient all vanish, including at finite sound speed.
using LinearAlgebra: dot, norm
using Statistics: quantile

if !isdefined(@__MODULE__, :tgv_relax!)
    include(joinpath(examples_dir(), "preprocessing", "tgv_relaxation.jl"))
end
include(joinpath(validation_dir(), "general", "shepard_transport.jl"))
if !isdefined(@__MODULE__, :shear_cases)
    include("methods.jl")
end

shear_amplitude(t, nu) = exp(-4pi^2 * nu * t)
shear_velocity(x, t, nu) = SVector(shear_amplitude(t, nu) * sinpi(2x[2]), 0.0)

function shear_wave_initial_condition(n, seed, nu)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    dx = 1 / n
    coords = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
    tgv_relax!(coords, dx, seed)
    return InitialCondition(; coordinates=coords, density=1.0, pressure=0.0,
                            particle_spacing=dx,
                            velocity=x -> shear_velocity(x, 0.0, nu))
end

function shear_wave_problem(ic, method, nu, c, stop)
    haskey(shear_cases, method) || throw(ArgumentError("unknown shear-wave method $method"))
    formulation, correction, shift = shear_cases[method]
    density = formulation in (:edac_continuity, :wcsph_continuity) ? ContinuityDensity() :
              SummationDensity()
    dc = correction in (:shepard, :shepard_gradient, :shepard_mixed) ?
         ShepardKernelCorrection() : nothing
    gc = if correction in (:gradient, :shepard_gradient)
        GradientCorrection()
    elseif correction in (:mixed, :shepard_mixed)
        MixedKernelGradientCorrection()
    end
    shifting = if shift === :tvf
        TransportVelocityAdami(background_pressure=c^2)
    elseif shift in (:strain_c36, :separation)
        ConsistentShiftingSun2019(strain_coefficient=shift === :strain_c36 ? 3.6 : :auto)
    else
        iterations = shift === :projection5 ? 5 : shift === :projection2 ? 2 : 0
        ConsistentShiftingSun2019(sound_speed_factor=1/c,
                                  density_neutral_iterations=iterations)
    end
    common = (; smoothing_kernel=WendlandC6Kernel{2}(),
              smoothing_length=2.5 * ic.particle_spacing,
              density_calculator=density, density_correction=dc,
              gradient_correction=gc, shifting_technique=shifting,
              viscosity=ViscosityAdami(; nu, epsilon=0.001),
              pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure)
    sys = if formulation in (:edac_summation, :edac_continuity)
        EntropicallyDampedSPHSystem(ic; sound_speed=c, alpha=0.5, common...)
    else
        eos = StateEquationCole(sound_speed=c, reference_density=1.0, exponent=1,
                                clip_negative_pressure=false)
        diffusion = formulation === :wcsph_continuity ?
                    DensityDiffusionMolteniColagrossi(delta=0.1) : nothing
        WeaklyCompressibleSPHSystem(ic; state_equation=eos, density_diffusion=diffusion,
                                    common...)
    end
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    return semidiscretize(Semidiscretization(sys;
                                             neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box)),
                          (0.0, stop))
end

function shear_wave_options(dx, nu, c, stop, intervals, step_factor)
    times = collect(range(0.0, stop; length=intervals+1))
    dtmax = step_factor * min(2.5dx / (4 * (c + 1)), (2.5dx)^2 / (8nu))
    return times,
           (; abstol=1e-8, reltol=1e-4, dtmax, tstops=times, save_everystep=false,
            callback=UpdateCallback())
end

# Exact material trajectories: y is constant, x integrates the decaying sine.
# No pressure, shift, ODE solver or particle rearrangement enters this control.
function shear_wave_tracers(ic, nu, stop)
    reference = ic.coordinates
    coords = copy(reference)
    h = 2.5 * ic.particle_spacing
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box,
                                       n_points=length(ic.mass))
    TrixiParticles.PointNeighbors.initialize!(search, coords, coords)
    rms(q) = sqrt(dot(ic.mass, abs2.(q)) / sum(ic.mass))
    return map(range(0.0, stop; length=5)) do t
        integral = -expm1(-4pi^2 * nu * t) / (4pi^2 * nu)
        coords[1,
               :] .= view(reference, 1, :) .+ integral .* sinpi.(2 .* view(reference, 2, :))
        TrixiParticles.PointNeighbors.update!(search, coords, coords)
        exact = [shear_velocity(x, t, nu) for x in eachcol(coords)]
        a = shepard_transport(coords, ic.mass, exact, WendlandC6Kernel{2}(), h, search,
                              SerialBackend())
        (; time=t, raw_density_error=rms(a.raw .- 1), shepard_density_error=rms(a.rho .- 1),
         raw_rate=rms(a.raw_rate), shepard_rate=rms(a.rate))
    end
end

function shear_wave_velocity_metrics(coords, velocity, mass, t, nu)
    b = [sinpi(2x[2]) for x in coords]
    vx = first.(velocity)
    A = shear_amplitude(t, nu)
    # Mass projection onto the imposed sine at the *current* particle positions.
    amplitude = dot(mass .* b, vx) / dot(mass, abs2.(b))
    ref2 = A^2 * dot(mass, abs2.(b))
    residual = sqrt(dot(mass, abs2.(vx .- amplitude .* b)) / ref2)
    cross = sqrt(dot(mass, abs2.(last.(velocity))) / ref2)
    amp_error = amplitude / A - 1
    velocity_error = sqrt((dot(mass, abs2.(vx .- A .* b)) +
                           dot(mass, abs2.(last.(velocity)))) / ref2)
    return (; amplitude, exact_amplitude=A, amplitude_error=amp_error, cross_stream=cross,
            streamwise_residual=residual, velocity_error)
end

function shear_wave_state(system, v_ode, u_ode, semi, t, nu, c, method, probe_counts)
    TP = TrixiParticles
    v = TP.wrap_v(v_ode, system, semi)
    u = TP.wrap_u(u_ode, system, semi)
    coords = TP.current_coordinates(u, system)
    mass = system.mass
    coords_vec = [TP.current_coords(u, system, a) for a in eachindex(mass)]
    vel = [TP.current_velocity(v, system, a) for a in eachindex(mass)]
    exact_vel = [shear_velocity(x, t, nu) for x in coords_vec]
    shift() = [TP.delta_v(system, a) for a in eachindex(mass)]
    actual = shift()
    rms(q) = sqrt(dot(mass, abs2.(q)) / sum(mass))
    rates(q) = shepard_transport(coords, mass, q, TP.system_smoothing_kernel(system),
                                 TP.initial_smoothing_length(system),
                                 TP.get_neighborhood_search(system, system, semi),
                                 semi.parallelization_backend)
    s = rates(actual)
    rho = [TP.current_density(v, system, a) for a in eachindex(mass)]
    summation = system.density_calculator isa SummationDensity
    shepard = TP.correction_density(system.correction) isa ShepardKernelCorrection
    if summation
        @assert maximum(abs, rho .- (shepard ? s.rho : s.raw)) < 1e-12
    end
    physical = summation ? rates(vel) : nothing
    ref = summation ? rates(exact_vel) : nothing
    pressure = [TP.current_pressure(v, system, a) for a in eachindex(mass)]
    mean_p = dot(mass, pressure) / sum(mass)

    # Measure the effect of the projection with the underlying cloud, pressure
    # and physical velocity held fixed. Probe only saved states, never the solve.
    unprojected = s
    probes = NamedTuple[]
    if shear_cases[method][3] in (:projection2, :projection5)
        saved = copy(system.cache.delta_v)
        plain = ConsistentShiftingSun2019(sound_speed_factor=1/c)
        try
            TP.update_shifting_inner!(system, plain, v, u, v_ode, u_ode, semi)
            unprojected = rates(shift())
            if !isempty(probe_counts)
                original = copy(system.cache.delta_v)
                for k in probe_counts
                    copyto!(system.cache.delta_v, original)
                    if k > 0
                        model = ConsistentShiftingSun2019(sound_speed_factor=1/c,
                                                          density_neutral_iterations=k)
                        TP.project_summation_density_shift!(system, model, u, v_ode, u_ode,
                                                            semi)
                    end
                    candidate = shift()
                    audit = rates(candidate)
                    push!(probes,
                          (; time=t, iterations=k, raw=rms(audit.raw_rate),
                           shepard=rms(audit.rate), shift_rms=rms(norm.(candidate))))
                end
            end
        finally
            copyto!(system.cache.delta_v, saved)
        end
    end

    metrics = shear_wave_velocity_metrics(coords_vec, vel, mass, t, nu)
    dx = TP.particle_spacing(system, 1)
    fields = (; time=t, metrics..., pressure_rms=rms(pressure), pressure_mean=mean_p,
              pressure_noise=rms(pressure .- mean_p), shift_rms=rms(norm.(actual)),
              raw_shift=summation ? rms(s.raw_rate) : missing,
              shepard_shift=shepard ? rms(s.rate) : missing,
              raw_before=summation ? rms(unprojected.raw_rate) : missing,
              shepard_before=shepard ? rms(unprojected.rate) : missing,
              raw_exact_shear=summation ? rms(ref.raw_rate) : missing,
              shepard_exact_shear=shepard ? rms(ref.rate) : missing,
              raw_physical=summation ? rms(physical.raw_rate) : missing,
              shepard_physical=shepard ? rms(physical.rate) : missing,
              raw_transport=summation ? rms(s.raw_rate .+ physical.raw_rate) : missing,
              shepard_transport=shepard ? rms(s.rate .+ physical.rate) : missing,
              spacing_p01_dx=quantile(s.nearest, 0.01) / dx)
    return fields, probes
end

function shear_wave_summary(rows)
    times = [r.time for r in rows]
    rms(key) = begin
        ismissing(getproperty(first(rows), key)) && return missing
        y = [abs2(getproperty(r, key)) for r in rows]
        sqrt(dot(diff(times), y[1:(end - 1)] .+ y[2:end]) /
             (2 * (last(times) - first(times))))
    end
    keys = (:velocity_error, :amplitude_error, :cross_stream, :streamwise_residual,
            :pressure_rms, :pressure_mean, :pressure_noise, :shift_rms,
            :raw_shift, :shepard_shift, :raw_before, :shepard_before, :raw_exact_shear,
            :shepard_exact_shear, :raw_physical, :shepard_physical, :raw_transport,
            :shepard_transport)
    return (; NamedTuple{keys}(map(rms, keys))...,
            final_amplitude_error=last(rows).amplitude_error,
            min_spacing_p01_dx=minimum(r -> r.spacing_p01_dx, rows))
end

function shear_wave_error_bounds()
    # Envelopes for N ≥ 64 in the documented unit-box benchmark; these are not
    # order-of-convergence assertions. Keep EDAC's much smaller pressure bound.
    wc = (; velocity_error=6e-3, amplitude_error=5e-4, cross_stream=5e-3, pressure_rms=0.03)
    edac = (; velocity_error=1.1e-3, amplitude_error=4e-4, cross_stream=1.5e-4,
            pressure_rms=6e-4)
    return Dict(:sun => wc, :auto => wc, :projected => wc, :edac => edac)
end

function check_shear_wave_errors(row, bounds)
    for (metric, limit) in pairs(bounds[Symbol(row.method)])
        value = row[metric]
        isfinite(value) && 0 <= value <= limit ||
            error("Shear wave ($(row.method), $(row.n)²): $metric = $value is outside [0, $limit]")
    end
    return nothing
end
