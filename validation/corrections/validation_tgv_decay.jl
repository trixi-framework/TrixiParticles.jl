using TrixiParticles
using OrdinaryDiffEqLowStorageRK
using CSV: CSV
using LinearAlgebra: dot

include("tgv_protocol.jl")
include("tgv_startup_audit.jl")
include("tgv_reference_volumes.jl")
include("tgv_transport_comparison.jl")

# Compare the same moving-particle problem for each correction configuration.
resolutions = (16, 32, 64, 128)
benchmark_kernel = WendlandC6Kernel{2}()
smoothing_length_factor = benchmark_kernel isa WendlandC6Kernel{2} ? 2.5 : nothing
initial_distribution = :relaxed
relaxation_seed = 1234
benchmark_sound_speed = 10.0
# Optional controls to separate sound speed from EDAC pressure diffusivity and
# from the density used to prescribe the initial particle masses.
edac_alpha = 0.5
mass_initialization_speed = nothing
# c(N) = benchmark_sound_speed * (N / sound_speed_reference_resolution)^sound_speed_exponent.
# The default keeps c fixed. An exponent of 1/2 makes the O(Ma²) deviation from the
# incompressible reference decrease at first order.
sound_speed_exponent = 0.0
sound_speed_reference_resolution = 64
shifting_speed = 1.0
# If set to an integer N₀, the shifting speed at resolution N is shifting_speed * N₀ / N,
# so the shifting relaxation rate stays constant under refinement.
shifting_reference_resolution = nothing
shift_model = :sun2019 # :strain and :adami are matched WCSPH summation controls
strain_coefficient = 10.0
transport_pressure_ratio = 1.0 # TVF background pressure divided by ρ_ref c²
audit_shepard_transport = false
fit_startup_mass = false # fit masses once, using the configured raw or Shepard density map
rate_prepared = false # prepare the initial velocity for the continuum pressure rate
reference_fit_order = nothing # validation-only replacement for the Shepard denominator
reference_fit_direction = :inverse
reference_fit_adaptive = false
# Passed to `ConsistentShiftingSun2019`: remove the part of the shifting velocity that
# changes a summed density with this many CG iterations (0 = standard shifting).
density_neutral_iterations = 0
audit_pressure_force = false # compare exact and EOS pressure on the same states
audit_shifting = false # relate the velocity error to the shifting velocity
epsilon_visc = 0.001
reynolds_number = 100.0
t_end = 0.5
n_intervals = nothing # default: resolve the acoustic oscillations
spectral_modes = 0   # set to 4 to enable the low-wavenumber diagnostic
pressure_modes = 0   # optional mass-orthogonal Fourier split of pressure error
timing_repeats = 3
timing_resolutions = (128,)
dt_scale = 1.0
output_directory = joinpath("out", "corrections_periodic", "tgv_2d")
formulations = (:edac, :edac_continuity, :wcsph_summation, :wcsph_continuity)
cases = ((:none, nothing, nothing), (:shepard, ShepardKernelCorrection(), nothing),
         (:gradient, nothing, GradientCorrection()),
         (:shepard_gradient, ShepardKernelCorrection(), GradientCorrection()),
         (:mixed, nothing, MixedKernelGradientCorrection()),
         (:shepard_mixed, ShepardKernelCorrection(), MixedKernelGradientCorrection()))

function tgv_setup(formulation)
    if formulation in (:edac, :edac_continuity, :wcsph_summation)
        density = formulation == :edac_continuity ? ContinuityDensity() : SummationDensity()
        return (; wcsph=(formulation == :wcsph_summation), density,
                diffusion=nothing)
    elseif formulation == :wcsph_continuity
        return (; wcsph=true, density=ContinuityDensity(),
                diffusion=DensityDiffusionMolteniColagrossi(delta=0.1))
    end
    throw(ArgumentError("unknown TGV formulation: $formulation"))
end

function tgv_diagnostics(sol, analytical_velocity, analytical_pressure, nu, config, modes,
                         audit_force, reference_cache, audit_shift=false,
                         audit_transport=false,
                         p_modes=0)
    semi = sol.prob.p.semi
    system = only(semi.systems)
    energies = map(sol.u, sol.t) do state, t
        v_ode, u_ode = state.x
        return TrixiParticles.kinetic_energy(system, nothing, nothing, v_ode, u_ode, semi,
                                             t)
    end
    return map(eachindex(sol.t)) do i
        t = sol.t[i]
        v_ode, u_ode = sol.u[i].x
        diagnostics = GC.@preserve v_ode u_ode begin
            if isnothing(reference_cache)
                TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, t)
            else
                tgv_reference_update!(reference_cache, v_ode, u_ode, semi, t)
            end
            v = TrixiParticles.wrap_v(v_ode, system, semi)
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            err2 = ref2 = pressure_error = pressure_error2 = volume = 0.0
            coords = SVector{2, Float64}[]
            errors = SVector{2, Float64}[]
            dp_samples = Float64[]
            for a in TrixiParticles.eachparticle(system)
                x = TrixiParticles.current_coords(u, system, a)
                exact = analytical_velocity(x, t)
                delta = TrixiParticles.current_velocity(v, system, a) - exact
                m = system.mass[a]
                err2 += m * dot(delta, delta)
                ref2 += m * dot(exact, exact)
                dp = TrixiParticles.current_pressure(v, system, a) -
                     analytical_pressure(x, t)
                pressure_error += m * dp
                pressure_error2 += m * dp^2
                volume += m / TrixiParticles.current_density(v, system, a)
                if modes > 0 || p_modes > 0
                    push!(coords, x)
                end
                modes > 0 && push!(errors, delta)
                p_modes > 0 && push!(dp_samples, dp)
            end
            mass = sum(system.mass)
            bias = pressure_error / mass
            longitudinal,
            transverse = modes > 0 ?
                         tgv_low_modes(coords, errors, system.mass, ref2, modes) :
                         (missing, missing)
            force_errors = audit_force ?
                           tgv_pressure_force_errors(system, v, u, semi,
                                                     analytical_pressure,
                                                     t, nu, config.sound_speed) : (;)
            fit_stats = isnothing(reference_cache) ? (;) :
                        (reference_lower_order_fraction=count(d -> 0 < d <
                                                                   fit_order(reference_cache.order),
                                                              reference_cache.fit_degree) /
                                                        length(system.mass),
                         reference_fallback_fraction=count(iszero,
                                                           reference_cache.fit_degree) /
                                                     length(system.mass))
            shift_stats = audit_shift ?
                          tgv_shifting_audit(system, v, u, semi, analytical_velocity, t,
                                             modes) : (;)
            transport_stats = audit_transport ?
                              tgv_transport_audit(system, u, semi, t, nu,
                                                  config.sound_speed) : (;)
            p_stats = p_modes > 0 ?
                      tgv_pressure_split(coords, dp_samples, system.mass, p_modes) : (;)
            (; velocity_l2_error=sqrt(err2 / ref2), particle_volume=volume,
             pressure_bias=bias,
             pressure_noise=sqrt(max(0.0, pressure_error2 / mass - bias^2)),
             low_mode_longitudinal=longitudinal, low_mode_transverse=transverse,
             force_errors..., fit_stats..., shift_stats..., transport_stats..., p_stats...)
        end
        energy_ratio = energies[i] / first(energies)
        # On the unit square the velocity amplitude decays as exp(-8π²νt).
        energy_ratio_exact = exp(-16pi^2 * nu * t)
        return (; config..., nu, time=t,
                kinetic_energy=energies[i], energy_ratio, energy_ratio_exact,
                diagnostics...)
    end
end

function tgv_solve_sample(semi, tspan, options, reference_cache)
    # Reconstruct the same initial problem (including mutable caches) outside the timer.
    problem = semidiscretize(deepcopy(semi), tspan)
    if !isnothing(reference_cache)
        problem = tgv_reference_problem(problem, reference_cache)
    end
    opts = deepcopy(options)
    GC.gc()
    seconds = @elapsed solution = solve(problem, RDPK3SpFSAL49(); opts...)
    solution.retcode == ReturnCode.Success && solution.t ≈ opts.saveat ||
        error("Incomplete timed Taylor–Green run: $(solution.retcode)")
    return solution, seconds
end

timing_repeats >= 0 || throw(ArgumentError("timing_repeats must be nonnegative"))
t_end > 0 && isfinite(t_end) || throw(ArgumentError("t_end must be finite and positive"))
benchmark_sound_speed > 0 && isfinite(benchmark_sound_speed) ||
    throw(ArgumentError("benchmark_sound_speed must be finite and positive"))
isfinite(edac_alpha) && edac_alpha >= 0 ||
    throw(ArgumentError("edac_alpha must be finite and nonnegative"))
isnothing(mass_initialization_speed) ||
    (isfinite(mass_initialization_speed) && mass_initialization_speed > 0) ||
    throw(ArgumentError("mass_initialization_speed must be finite and positive"))
pressure_modes isa Integer && pressure_modes >= 0 ||
    throw(ArgumentError("pressure_modes must be a nonnegative integer"))
shifting_speed >= 0 && isfinite(shifting_speed) ||
    throw(ArgumentError("shifting_speed must be finite and nonnegative"))
isnothing(shifting_reference_resolution) || shifting_reference_resolution > 0 ||
    throw(ArgumentError("shifting_reference_resolution must be positive"))
isfinite(sound_speed_exponent) && sound_speed_reference_resolution > 0 ||
    throw(ArgumentError("require a finite sound_speed_exponent and a positive reference"))
function resolution_sound_speed(n)
    benchmark_sound_speed *
    (n / sound_speed_reference_resolution)^sound_speed_exponent
end
function resolution_shifting_speed(n)
    isnothing(shifting_reference_resolution) ? shifting_speed :
    shifting_speed * shifting_reference_resolution / n
end
shift_model in (:sun2019, :strain, :adami) || throw(ArgumentError("unknown shift_model"))
if shift_model != :sun2019 || audit_shepard_transport
    all(==(:wcsph_summation), formulations) && isnothing(reference_fit_order) &&
    all(case -> case[2] isa ShepardKernelCorrection && case[3] isa GradientCorrection,
        cases) ||
        throw(ArgumentError("transport study requires standard Shepard and gradient-corrected WCSPH summation"))
end
if shift_model != :sun2019
    density_neutral_iterations == 0 && isnothing(shifting_reference_resolution) &&
    shifting_speed == 1 ||
        throw(ArgumentError("Sun speed and projection settings do not apply to the alternative shift models"))
end
strain_coefficient === :auto ||
    (strain_coefficient isa Real && isfinite(strain_coefficient) && strain_coefficient > 0) ||
    throw(ArgumentError("strain_coefficient must be :auto or a finite positive number"))
isfinite(transport_pressure_ratio) && transport_pressure_ratio > 0 ||
    throw(ArgumentError("transport_pressure_ratio must be positive and finite"))
if fit_startup_mass && !all(==(:wcsph_summation), formulations)
    throw(ArgumentError("startup mass fitting requires WCSPH summation density"))
end
if rate_prepared && !all(f -> f in (:edac_continuity, :wcsph_continuity), formulations)
    throw(ArgumentError("pressure-rate preparation requires continuity density"))
end
if !isnothing(reference_fit_order) &&
   (fit_startup_mass || !all(==(:wcsph_summation), formulations) ||
    !all(case -> isnothing(case[2]) && case[3] isa GradientCorrection, cases))
    throw(ArgumentError("reference fit requires WCSPH summation with gradient correction, without another density correction or a startup mass fit"))
end
if audit_pressure_force &&
   !all(f -> f in (:wcsph_summation, :wcsph_continuity), formulations)
    throw(ArgumentError("pressure force auditing requires WCSPH"))
end
0 < dt_scale <= 1 || throw(ArgumentError("require 0 < dt_scale ≤ 1"))
smoothing_length_factor === nothing &&
    throw(ArgumentError("set smoothing_length_factor explicitly for $(typeof(benchmark_kernel)); 2.5 is the Wendland C6 default"))
isfinite(smoothing_length_factor) && smoothing_length_factor > 0 ||
    throw(ArgumentError("smoothing_length_factor must be positive"))
decay_results = NamedTuple[]
timing_results = NamedTuple[]
summaries = NamedTuple[]
initial_conditions = Dict(n => tgv_initial_condition(n, initial_distribution,
                                                     relaxation_seed,
                                                     something(mass_initialization_speed,
                                                               resolution_sound_speed(n)))
                          for n in resolutions)
# When comparing raw and normalized sums, each map needs its own fitted masses.
startup_fits = Dict{Tuple{Int, Bool}, Tuple{InitialCondition, Float64}}()
mkpath(output_directory)
decay_csv = joinpath(output_directory, "tgv_decay.csv")
timing_csv = joinpath(output_directory, "tgv_timings.csv")
summary_csv = joinpath(output_directory, "tgv_summary.csv")
rm(timing_csv; force=true) # do not leave timings from an earlier study in an accuracy-only run
ratio = smoothing_length_factor
for formulation in formulations, n in sort(collect(resolutions)), (method, dc, gc) in cases
    setup = tgv_setup(formulation)
    setup.density isa ContinuityDensity && !isnothing(dc) && continue
    # The periodic grid search needs at least three support radii per axis.
    n >= 3 * TrixiParticles.compact_support(benchmark_kernel, ratio) ||
        throw(ArgumentError("too few particles per axis for the chosen kernel support"))
    h = ratio / n
    prepared_ic,
    mass_change = if fit_startup_mass
        shepard = dc isa ShepardKernelCorrection
        get!(startup_fits, (n, shepard)) do
            prepared = deepcopy(initial_conditions[n])
            prepared, tgv_fit_startup_mass!(prepared, benchmark_kernel, h; shepard)
        end
    else
        initial_conditions[n], 0.0
    end
    c = resolution_sound_speed(n)
    case_ic = deepcopy(prepared_ic)
    if rate_prepared
        kappa = (setup.wcsph ? setup.diffusion.delta : edac_alpha / 8) * h * c
        prepare_tgv_rate!(case_ic, 1 / reynolds_number, kappa, c)
    end
    applied_shifting_speed = resolution_shifting_speed(n)
    shifting = if shift_model == :strain
        ConsistentShiftingSun2019(; strain_coefficient)
    elseif shift_model == :adami
        TransportVelocityAdami(background_pressure=transport_pressure_ratio * c^2)
    elseif !iszero(applied_shifting_speed)
        ConsistentShiftingSun2019(; sound_speed_factor=applied_shifting_speed / c,
                                  density_neutral_iterations)
    end
    sample_times = tgv_sample_times(t_end, c, n_intervals)
    dt_cap = dt_scale * min(h / (4 * (c + 1)), h^2 * reynolds_number / 8)
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl");
                  wcsph=setup.wcsph, density_calculator=setup.density,
                  density_diffusion=setup.diffusion,
                  shifting_technique=shifting,
                  sound_speed=c, edac_alpha=edac_alpha,
                  fluid=case_ic,
                  particle_spacing=1.0 / n, particle_layout=initial_distribution,
                  smoothing_kernel=benchmark_kernel,
                  smoothing_length=h, dt_max=dt_cap,
                  density_correction=dc, gradient_correction=gc, reynolds_number,
                  viscosity=ViscosityAdami(nu=1.0 / reynolds_number, epsilon=epsilon_visc),
                  tspan=(0.0, t_end), saveat=sample_times,
                  info_callback=nothing, saving_callback=nothing, ode=nothing, sol=nothing)
    # Use the first solve for accuracy; exclude its compilation cost from timing trials.
    reference_cache = isnothing(reference_fit_order) ? nothing :
                      reference_volume_cache(initial_conditions[n].coordinates,
                                             reference_fit_order;
                                             direction=reference_fit_direction,
                                             adaptive=reference_fit_adaptive)
    solution, seconds = tgv_solve_sample(semi, tspan, solve_options, reference_cache)
    config = (; formulation, method, resolution=n, kernel=nameof(typeof(benchmark_kernel)),
              h, h_over_dx=ratio,
              initial_distribution, relaxation_seed, sound_speed=c,
              initial_mass_sound_speed=something(mass_initialization_speed, c),
              edac_pressure_alpha=setup.wcsph ? missing : edac_alpha,
              pressure_diffusivity=setup.wcsph ? missing :
                                   only(solution.prob.p.semi.systems).nu_edac,
              pressure_mode_cutoff=pressure_modes,
              fit_startup_mass, rate_prepared,
              reference_fit_order=something(reference_fit_order, missing),
              reference_fit_direction, reference_fit_adaptive,
              density_neutral_iterations=isnothing(shifting) ? 0 :
                                         density_neutral_iterations,
              max_relative_mass_change=mass_change,
              dt_max=dt_cap, shifting=isnothing(shifting) ? :none : shift_model,
              shifting_speed=shift_model == :sun2019 ? applied_shifting_speed : missing,
              local_strain_coefficient=shift_model == :strain ? strain_coefficient :
                                       missing,
              tvf_pressure_ratio=shift_model == :adami ? transport_pressure_ratio : missing,
              diffusion_delta=isnothing(setup.diffusion) ? 0.0 : setup.diffusion.delta,
              epsilon=epsilon_visc)
    history = tgv_diagnostics(solution, velocity_function, pressure_function, nu, config,
                              spectral_modes, audit_pressure_force, reference_cache,
                              audit_shifting, audit_shepard_transport, pressure_modes)
    append!(decay_results, history)
    summary = tgv_error_summary(history, c)
    transport_summary = audit_shepard_transport ? tgv_transport_summary(history) : (;)
    estimates = [tgv_compressibility_estimate(row.time, c, nu;
                                              pressure_diffusivity=coalesce(config.pressure_diffusivity,
                                                                            0.0))
                 for row in history]
    times = [row.time for row in history]
    compressibility_estimate = sqrt(sum(diff(times) .*
                                        (abs2.(estimates[1:(end - 1)]) .+
                                         abs2.(estimates[2:end]))) / 2 /
                                    (last(times) - first(times)))
    reference_summary = isnothing(reference_cache) ? (;) :
                        (max_reference_fallback_fraction=maximum(row -> row.reference_fallback_fraction,
                                                                 history),
                         max_reference_lower_order_fraction=maximum(row -> row.reference_lower_order_fraction,
                                                                    history))
    previous = findlast(row -> row.formulation == formulation && row.method == method,
                        summaries)
    time_rms_order,
    late_mean_order = if previous === nothing
        (missing, missing)
    else
        row = summaries[previous]
        scale = log(n / row.resolution)
        (log(row.time_rms_error / summary.time_rms_error) / scale,
         log(row.late_mean_error / summary.late_mean_error) / scale)
    end
    push!(summaries,
          (; config..., summary..., reference_summary..., transport_summary...,
           time_rms_order, late_mean_order,
           compressibility_estimate,
           first_solve_seconds=seconds, accepted_steps=solution.stats.naccept,
           threads=Threads.nthreads()))
    # Keep completed accuracy cases available even during long sweeps.
    CSV.write(decay_csv, decay_results)
    CSV.write(summary_csv, summaries)
    println(last(summaries))
    n in timing_resolutions || continue
    for trial in 1:timing_repeats
        timed_solution,
        seconds = tgv_solve_sample(semi, tspan, solve_options, reference_cache)
        push!(timing_results,
              (; config..., t_end, trial, seconds,
               accepted_steps=timed_solution.stats.naccept, threads=Threads.nthreads(),
               cpu=Sys.CPU_NAME, julia_version=string(VERSION)))
    end
    isempty(timing_results) || CSV.write(timing_csv, timing_results)
end
println("Wrote $decay_csv and $summary_csv")
isempty(timing_results) || println("Wrote $timing_csv")
