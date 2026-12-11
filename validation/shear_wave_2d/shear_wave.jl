using LinearAlgebra: dot

if !isdefined(@__MODULE__, :relax_periodic_particles!)
    include(joinpath(examples_dir(), "preprocessing", "relax_periodic_particles.jl"))
end

# The advective acceleration, divergence and pressure gradient all vanish,
# so the viscous decay is an exact solution even at finite sound speed.
shear_amplitude(t, nu) = exp(-4pi^2 * nu * t)
shear_velocity(x, t, nu) = SVector(shear_amplitude(t, nu) * sinpi(2x[2]), 0.0)

function shear_wave_initial_condition(n, seed, nu, periodic_box)
    dx = 1 / n
    coords = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
    relax_periodic_particles!(coords, dx, periodic_box; seed)
    return InitialCondition(; coordinates=coords, density=1.0, pressure=0.0,
                            particle_spacing=dx,
                            velocity=x -> shear_velocity(x, 0.0, nu))
end

function shear_wave_problem(ic, solver, density_mode, nu, sound_speed, t_end, periodic_box)
    summation = density_mode === :summation
    # All configurations use the same gradient correction and standard Sun shift.
    common = (; smoothing_kernel=WendlandC6Kernel{2}(),
              smoothing_length=2.5 * ic.particle_spacing,
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation ? ShepardKernelCorrection() : nothing,
              gradient_correction=GradientCorrection(),
              shifting_technique=ConsistentShiftingSun2019(sound_speed_factor=1/sound_speed),
              viscosity=ViscosityAdami(; nu, epsilon=0.001),
              pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure)
    system = if solver === :edac
        EntropicallyDampedSPHSystem(ic; sound_speed, alpha=0.5, common...)
    else
        state_equation = StateEquationCole(; sound_speed, reference_density=1.0, exponent=1)
        density_diffusion = summation ? nothing :
                            DensityDiffusionMolteniColagrossi(delta=0.1)
        WeaklyCompressibleSPHSystem(ic; state_equation, density_diffusion, common...)
    end
    search = GridNeighborhoodSearch{2}(; periodic_box)
    return semidiscretize(Semidiscretization(system; neighborhood_search=search),
                          (0.0, t_end))
end

function shear_wave_metrics(system, v_ode, u_ode, semi, time, nu)
    exact_amplitude = shear_amplitude(time, nu)
    mass = system.mass
    # Refresh the system caches at this output time, including the WCSPH pressure.
    TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, time)
    GC.@preserve v_ode u_ode begin
        v = TrixiParticles.wrap_v(v_ode, system, semi)
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        coords = TrixiParticles.current_coordinates(u, system)
        sine = sinpi.(2 .* view(coords, 2, :))
        velocity = [TrixiParticles.current_velocity(v, system, a) for a in eachindex(mass)]
        pressure = [TrixiParticles.current_pressure(v, system, a) for a in eachindex(mass)]
        vx, vy = first.(velocity), last.(velocity)
        # Fit the sine amplitude at the current particle positions.
        sine_norm2 = dot(mass, abs2.(sine))
        amplitude = dot(mass .* sine, vx) / sine_norm2
        ref_norm2 = exact_amplitude^2 * sine_norm2
        cross_stream = sqrt(dot(mass, abs2.(vy)) / ref_norm2)
        velocity_error = sqrt(dot(mass, abs2.(vx .- exact_amplitude .* sine)) / ref_norm2 +
                              cross_stream^2)
        return (; time, amplitude, exact_amplitude,
                amplitude_error=amplitude / exact_amplitude - 1,
                velocity_error, cross_stream,
                pressure_rms=sqrt(dot(mass, abs2.(pressure)) / sum(mass)))
    end
end

const SHEAR_WAVE_METRICS = (:amplitude_error, :velocity_error, :cross_stream, :pressure_rms)

function shear_wave_summary(history)
    times = getproperty.(history, :time)
    # Time RMS using the trapezoidal rule; the time step of the solver is adaptive.
    rms(key) = begin
        values = abs2.(getproperty.(history, key))
        sqrt(dot(diff(times), values[1:(end - 1)] .+ values[2:end]) /
             (2 * (last(times) - first(times))))
    end
    return NamedTuple{SHEAR_WAVE_METRICS}(map(rms, SHEAR_WAVE_METRICS))
end

function check_shear_wave_errors(row, bounds)
    setup = (Symbol(row.solver), Symbol(row.density_mode))
    limits = bounds[setup]
    for metric in SHEAR_WAVE_METRICS
        value, limit = row[metric], limits[metric]
        isfinite(value) && 0 <= value <= limit ||
            error("Shear wave ($(row.solver), $(row.density_mode), $(row.resolution)²): $metric = $value exceeds the allowed range [0, $limit]")
    end
    return nothing
end
