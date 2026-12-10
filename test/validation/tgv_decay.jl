@trixi_testset "Taylor–Green refinement protocol" begin
    include(joinpath(validation_dir(), "corrections", "tgv_protocol.jl"))

    ic = tgv_initial_condition(16, :relaxed, 1234, 10.0)
    @test ic.coordinates == tgv_initial_condition(16, :relaxed, 1234, 10.0).coordinates
    @test ic.coordinates != tgv_initial_condition(16, :lattice, 1234, 10.0).coordinates
    coords = SVector{2}.(eachcol(ic.coordinates))
    minimum_distance = minimum(norm((a - b) - round.(a - b))
                               for (i, a) in enumerate(coords) for b in coords[1:(i - 1)])
    @test minimum_distance > 0.6 / 16

    # Both standalone solvers must use the same relaxed start as the study when
    # summation density is requested, with fields sampled on the final positions.
    for use_wcsph in (false, true)
        trixi_include(@__MODULE__,
                      joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl");
                      wcsph=use_wcsph, density_calculator=SummationDensity(),
                      particle_spacing=1 / 16, initialize_density_from_pressure=true,
                      ode=nothing, sol=nothing)
        @test particle_layout === :relaxed
        @test fluid.coordinates == ic.coordinates
        @test fluid.velocity ≈ ic.velocity
        @test fluid.mass ≈ ic.mass
    end

    # The O(Ma²) estimate at t = 0 and its 1/c² scaling.
    @test tgv_compressibility_estimate(0.0, 10.0, 0.01) ≈ 9.07e-4 rtol=1e-3
    @test tgv_compressibility_estimate(0.2, 20.0, 0.01) ≈
          tgv_compressibility_estimate(0.2, 10.0, 0.01) / 4
    # When EDAC pressure diffusivity equals the physical viscosity, diffusion
    # supplies the pressure decay of the TGV; only the advective part remains.
    @test tgv_compressibility_estimate(0.0, 10.0, 0.01; pressure_diffusivity=0.01) ≈
          sqrt(40) / (80 * 10^2)

    # Independently differentiate the prepared velocity and compare with the
    # material derivative of the prescribed pressure, including diffusion.
    for x in (SVector(0.13, 0.27), SVector(0.41, 0.08)), κ in (0.0, 0.03)
        nu, c, δ = 0.01, 10.0, 1e-6
        v = SVector(-cospi(2x[1])*sinpi(2x[2]), sinpi(2x[1])*cospi(2x[2]))
        p(z, t) = -exp(-16pi^2*nu*t)*(cospi(4z[1])+cospi(4z[2]))/4
        Dp = (p(x+δ*v, δ)-p(x-δ*v, -δ))/(2δ)
        u(z) = tgv_rate_adjustment(z, nu, κ, c)
        div = sum((u(x+δ*e)[i]-u(x-δ*e)[i])/(2δ)
                  for (i, e) in enumerate((SVector(1, 0), SVector(0, 1))))
        @test c^2 * div ≈ -16pi^2*κ*p(x, 0)-Dp atol=1e-8
    end

    c = 20.0
    times = tgv_sample_times(0.51, c, nothing)
    @test maximum(diff(times)) <= 0.5 / (10c) + eps(Float64)
    @test 0.51 - 0.5 / c in times
    history = [(; time=t, velocity_l2_error=t, energy_ratio=1.0, energy_ratio_exact=1.0)
               for t in times]
    summary = tgv_error_summary(history, c)
    @test summary.late_mean_error ≈ 0.51 - 0.25 / c
    @test summary.time_rms_error ≈ 0.51 / sqrt(3) rtol=1e-4

    # The mass-quadrature Fourier coefficients are exact for these modes on a lattice.
    coords = SVector{2}.(eachcol(RectangularShape(1 / 16, (16, 16), (0.0, 0.0);
                                                  density=1.0).coordinates))
    masses = fill(1 / 16^2, length(coords))
    amplitude = [sinpi(4x[1]) for x in coords]
    ref2 = sum(masses .* abs2.(amplitude))
    for (direction, expected) in ((SVector(1, 0), [1.0, 0.0]), (SVector(0, 1), [0.0, 1.0]))
        errors = [a * direction for a in amplitude]
        @test collect(tgv_low_modes(coords, errors, masses, ref2, 2)) ≈ expected
    end

    # Known Fourier content on a lattice: discard a constant bias, recover the
    # included and excluded modes separately. On a relaxed cloud the split is
    # still orthogonal in the mass norm, even with nonuniform masses.
    dp = [7 + 2sinpi(4x[1]) + cospi(10x[2]) for x in coords]
    split = tgv_pressure_split(coords, dp, masses, 2)
    @test split.pressure_low_rms ≈ sqrt(2)
    @test split.pressure_residual_rms ≈ inv(sqrt(2))
    irregular = SVector{2}.(eachcol(ic.coordinates))
    split = tgv_pressure_split(irregular, dp, ic.mass, 2)
    centered = dp .- dot(ic.mass, dp) / sum(ic.mass)
    @test split.pressure_low_rms^2 + split.pressure_residual_rms^2 ≈
          dot(ic.mass, abs2.(centered)) / sum(ic.mass)
end

@trixi_testset "Taylor–Green startup and pressure audit" begin
    include(joinpath(validation_dir(), "corrections", "tgv_protocol.jl"))
    include(joinpath(validation_dir(), "corrections", "tgv_startup_audit.jl"))

    # Check the derivative of the actual normalized density map along a perturbation
    # that leaves total mass unchanged.
    weights = [0.6 0.2 0.18; 0.2 0.6 0.21; 0.18 0.21 0.6]
    nominal = [1.0, 1.002, 0.998]
    mass = [1.001, 1.003, 0.996]
    direction = [1.0, -0.25, -0.75]
    loss(q) = (sum(abs2, first(tgv_shepard_density(weights, q)) .- nominal) +
               1e-5 * sum(abs2, q .- nominal)) / 2
    δ = 1e-5
    derivative = (loss(mass .+ δ .* direction) - loss(mass .- δ .* direction)) / (2δ)
    @test derivative ≈ dot(tgv_startup_gradient(weights, mass, nominal, nominal, 1e-5),
              direction) atol=1e-10

    TP = TrixiParticles
    n = 16
    h = 2.5 / n
    kernel = WendlandC6Kernel{2}()
    ic = tgv_initial_condition(n, :relaxed, 1234, 10.0)
    fitted = deepcopy(ic)
    @test 0 < tgv_fit_startup_mass!(fitted, kernel, h) < 0.03
    @test sum(fitted.mass) ≈ sum(ic.mass) atol=1e-14
    @test fitted.coordinates == ic.coordinates

    function evaluate(ic; dc=ShepardKernelCorrection())
        eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
        fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos, smoothing_kernel=kernel,
                                            smoothing_length=h,
                                            density_calculator=SummationDensity(),
                                            density_correction=dc,
                                            gradient_correction=GradientCorrection(),
                                            pressure_acceleration=TP.inter_particle_averaged_pressure)
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        semi = Semidiscretization(fluid; parallelization_backend=SerialBackend(),
                                  neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                periodic_box=box))
        problem = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
        semi = problem.p.semi
        system = only(semi.systems)
        v, u = problem.u0.x
        dv = similar(v)
        TP.kick!(dv, v, u, problem.p, 0.0)
        pressure_error = maximum(abs, system.pressure .- ic.pressure)
        pressure(x, t) = -(cospi(4x[1]) + cospi(4x[2])) / 4
        audit = GC.@preserve v u begin
            tgv_pressure_force_errors(system, TP.wrap_v(v, system, semi),
                                      TP.wrap_u(u, system, semi), semi,
                                      pressure, 0.0, 0.01, 10.0)
        end
        # Independently measure the pressure-value error by running the actual
        # interaction after swapping in analytical pressure on the same state.
        system.pressure .= ic.pressure
        dv_exact = zero(dv)
        TP.system_interaction!(dv_exact, v, u, semi)
        df = reshape(dv .- dv_exact, 2, :)
        ref2 = sum(eachindex(ic.mass)) do a
            x = view(ic.coordinates, :, a)
            ic.mass[a] * pi^2 * (sinpi(4x[1])^2 + sinpi(4x[2])^2) / ic.density[a]^2
        end
        @test audit.force_pressure_value_error ≈ sqrt(sum(abs2.(df) * ic.mass) / ref2)
        return pressure_error
    end

    @test evaluate(fitted) < 0.1 * evaluate(ic)
    raw_fit = deepcopy(ic)
    tgv_fit_startup_mass!(raw_fit, kernel, h; shepard=false)
    @test sum(raw_fit.mass) ≈ sum(ic.mass)
    @test minimum(raw_fit.mass) > 0 && raw_fit.velocity == ic.velocity
    @test evaluate(raw_fit; dc=nothing) < 0.1 * evaluate(ic; dc=nothing)
end

@trixi_testset "Taylor–Green shifting audit" begin
    include(joinpath(validation_dir(), "corrections", "tgv_protocol.jl"))
    include(joinpath(validation_dir(), "corrections", "tgv_startup_audit.jl"))

    TP = TrixiParticles
    n = 16
    ic = tgv_initial_condition(n, :relaxed, 1234, 10.0)
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
    fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                        smoothing_kernel=WendlandC6Kernel{2}(),
                                        smoothing_length=2.5 / n,
                                        density_calculator=SummationDensity(),
                                        density_correction=ShepardKernelCorrection(),
                                        gradient_correction=GradientCorrection(),
                                        shifting_technique=ConsistentShiftingSun2019())
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    semi = Semidiscretization(fluid; parallelization_backend=SerialBackend(),
                              neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                            periodic_box=box))
    problem = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    semi = problem.p.semi
    system = only(semi.systems)
    v_ode, u_ode = problem.u0.x
    TP.kick!(similar(v_ode), v_ode, u_ode, problem.p, 0.0)
    velocity(x, t) = SVector(-cospi(2x[1]) * sinpi(2x[2]), sinpi(2x[1]) * cospi(2x[2]))

    # The audit must use the shifting velocity that actually advects the particles.
    du_ode = similar(u_ode)
    TP.drift!(du_ode, v_ode, u_ode, problem.p, 0.0)
    v = TP.wrap_v(v_ode, system, semi)
    u = TP.wrap_u(u_ode, system, semi)
    du = TP.wrap_u(du_ode, system, semi)
    shift = [TP.delta_v(system, a) for a in TP.eachparticle(system)]
    @test maximum(norm, shift) > 0
    @test all(a -> du[:, a] ≈ v[:, a] .+ shift[a], TP.eachparticle(system))

    # A velocity error equal to minus the shifting velocity gives an exact
    # transport velocity and perfect anticorrelation of fields and divergences.
    for a in TP.eachparticle(system)
        v[:, a] .= velocity(TP.current_coords(u, system, a), 0.0) - shift[a]
    end
    audit = tgv_shifting_audit(system, v, u, semi, velocity, 0.0, 2)
    @test audit.transport_l2 < 1e-14
    @test audit.shift_error_correlation ≈ 1
    @test audit.shift_divergence_correlation ≈ 1
    @test audit.error_divergence ≈ audit.shift_divergence
    @test audit.transport_divergence < 1e-8 * audit.shift_divergence
    @test audit.transport_low_longitudinal < 1e-14

    # With the exact velocity there is no error to correlate with.
    for a in TP.eachparticle(system)
        v[:, a] .= velocity(TP.current_coords(u, system, a), 0.0)
    end
    audit = tgv_shifting_audit(system, v, u, semi, velocity, 0.0, 0)
    @test ismissing(audit.shift_error_correlation)
    @test audit.transport_l2 ≈ audit.shift_l2
end

@trixi_testset "Taylor–Green fixed-support operator floors" begin
    # The summed density on a stretched lattice depends on the stretch, not on Δx,
    # and its leading Poisson term is the transform at the shortest reciprocal vector.
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "corrections",
                                              "audit_stretched_lattice.jl");
                                     stretches=(1.0, 2.0))
    unstretched, stretched = stretched_results
    @test unstretched.error_64 ≈ unstretched.error_128 rtol=1e-10
    @test stretched.error_64 ≈ stretched.error_128 rtol=1e-10
    @test stretched.error_128 > 100 * unstretched.error_128
    @test stretched.leading_term ≈ stretched.error_128 rtol=0.01

    # The viscous bias converges at second order at fixed h/Δx. The regularization
    # only bounds the distance of near-coincident pairs, so it does not change the
    # operator on a relaxed cloud (an additive ε h² gave a fixed -2.4% for ε = 0.01).
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "corrections",
                                              "audit_viscous_operator.jl");
                                     resolutions=(), output_directory=mktempdir())
    bias(n, epsilon) = viscous_audit(n, :relaxed; epsilon).effective_viscosity_bias
    @test 3.5 < bias(32, 0.01) / bias(64, 0.01) < 4.5
    @test bias(64, 0.01) == bias(64, 1e-8)
end

@trixi_testset "Reference-volume translation across the periodic seam" begin
    include(joinpath(validation_dir(), "corrections", "tgv_protocol.jl"))
    include(joinpath(validation_dir(), "corrections", "tgv_reference_volumes.jl"))

    dx = 1 / 16
    h = 2.5dx
    reference = tgv_initial_condition(16, :relaxed, 1234, 10.0).coordinates
    # Keep the advected coordinates unwrapped, as in the periodic ODE state.
    moved = reference .+ SVector(0.27, -0.16)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box,
                                       n_points=size(reference, 2))
    TrixiParticles.PointNeighbors.initialize!(search, moved, moved)
    kernel = WendlandC6Kernel{2}()
    for direction in (:inverse, :forward)
        cache = reference_volume_cache(reference, 3; direction)
        volume = reconstruct_reference_volumes!(cache, moved, search, SerialBackend(),
                                                kernel, h, dx)
        @test maximum(v -> abs(v / dx^2 - 1), volume) < 1e-12
    end

    # A rank-one stencil cannot resolve a 2D Jacobian. The adaptive fit must
    # use the Shepard volume here, rather than assigning an invented stretch.
    line = [reshape(dx .* (0.5:15.5), 1, :); fill(0.5, 1, 16)]
    line_search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box,
                                            n_points=size(line, 2))
    TrixiParticles.PointNeighbors.initialize!(line_search, line, line)
    cache = reference_volume_cache(line, 3; direction=:forward, adaptive=true)
    mass = fill(dx^2, size(line, 2))
    rho = reference_volume_density!(cache, line, line_search, SerialBackend(), mass, kernel,
                                    h, dx)
    # Periodic line with equal masses has identical raw sums; Shepard leaves them unchanged.
    expected = sum(i -> dx^2 * TrixiParticles.kernel(kernel, abs(i) * dx, h), -4:4)
    @test all(iszero, cache.fit_degree)
    @test all(r -> isapprox(r, expected; atol=1e-12), rho)

    # A full-rank least-squares problem can still fit a nearly collapsed map.
    # Its determinant stays positive, but cannot be used to infer a volume.
    moment = TrixiParticles.SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0)
    rhs = TrixiParticles.SMatrix{2, 2}(0.0, 0.0, 0.0, -1 + 1e-12)
    @test deformation_determinant(moment, rhs, false) > 0
    @test isnan(deformation_determinant(moment, rhs, true))
end

@trixi_testset "Taylor–Green resolution-dependent settings" begin
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "corrections",
                                              "validation_tgv_decay.jl");
                                     resolutions=(16, 32), formulations=(:wcsph_summation,),
                                     cases=((:shepard_gradient, ShepardKernelCorrection(),
                                             GradientCorrection()),),
                                     t_end=0.01, n_intervals=1, timing_repeats=0,
                                     shifting_reference_resolution=16,
                                     sound_speed_exponent=0.5,
                                     sound_speed_reference_resolution=16,
                                     density_neutral_iterations=2,
                                     output_directory=mktempdir()) [
        r"WARNING: Method definition pressure_function.*\n",
        r"WARNING: Method definition initial_pressure_function.*\n",
        r"WARNING: Method definition velocity_function.*\n",
        r"WARNING: Method definition initial_velocity_function.*\n"
    ]
    summary = CSV.read(summary_csv, DataFrame)
    @test summary.sound_speed ≈ [10.0, 10sqrt(2)]
    @test summary.shifting_speed ≈ [1.0, 0.5]
    @test summary.density_neutral_iterations == [2, 2]
    @test summary.compressibility_estimate[2] < summary.compressibility_estimate[1]
    @test fluid_system.shifting_technique isa ProjectedSunStudy.ProjectedSun
    @test fluid_system.shifting_technique.iterations == 2
    # The solver uses the resolution's sound speed in the initial density and time step.
    @test fluid_system.state_equation.sound_speed ≈ 10sqrt(2)
    @test dt_max * (10sqrt(2) + 1) / smoothing_length <= 0.25 + eps()
end

@trixi_testset "Taylor–Green pressure-rate preparation" begin
    trixi_include(@__MODULE__,
                  joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl");
                  resolutions=(16,), formulations=(:edac_continuity, :wcsph_continuity),
                  cases=((:mixed, nothing, MixedKernelGradientCorrection()),),
                  rate_prepared=true, edac_alpha=0.25, smoothing_length_factor=2.0,
                  benchmark_sound_speed=12.0, t_end=0.005, n_intervals=1,
                  timing_repeats=0, output_directory=mktempdir())
    base = tgv_initial_condition(16, :relaxed, 1234, 12.0)
    @test fluid.coordinates == base.coordinates && fluid.mass == base.mass
    @test fluid.density == base.density && fluid.pressure == base.pressure
    # Both starts must be scored against the original vortex, using the
    # diffusivity of the actual solver at this (non-default) h, α and c.
    starts = filter(r -> iszero(r.time), decay_results)
    @test length(starts) == 2 && all(r -> r.rate_prepared, starts)
    for row in starts
        kappa = coalesce(row.pressure_diffusivity,
                         row.diffusion_delta * row.h * row.sound_speed)
        delta2 = [sum(abs2, tgv_rate_adjustment(x, row.nu, kappa, row.sound_speed))
                  for x in eachcol(base.coordinates)]
        ref2 = [sum(abs2, v) for v in eachcol(base.velocity)]
        @test row.velocity_l2_error ≈ sqrt(dot(base.mass, delta2) / dot(base.mass, ref2))
    end
end

@trixi_testset "Taylor–Green correction decay" begin
    # A half-life makes the energy check independent of the runner's reference values.
    half_life = log(2) * 100 / (16pi^2)
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "corrections",
                                              "validation_tgv_decay.jl");
                                     resolutions=(32,), t_end=half_life, n_intervals=2,
                                     timing_resolutions=(32,),
                                     timing_repeats=1, output_directory=mktempdir()) [
        r"WARNING: Method definition pressure_function.*\n",
        r"WARNING: Method definition initial_pressure_function.*\n",
        r"WARNING: Method definition velocity_function.*\n",
        r"WARNING: Method definition initial_velocity_function.*\n"
    ]
    history = CSV.read(decay_csv, DataFrame)
    timings = CSV.read(timing_csv, DataFrame)
    @test Set(zip(timings.formulation, timings.method)) ==
          Set(zip(history.formulation, history.method))
    @test all(>(0), timings.seconds)
    initial = filter(row -> row.time == 0, history)
    final = filter(row -> row.time == half_life, history)
    gradients = Set(["none", "gradient", "mixed"])
    with_shepard = union(gradients,
                         [
                             "shepard",
                             "shepard_gradient",
                             "shepard_mixed"
                         ])
    @test Set(final.formulation) ==
          Set(["edac", "edac_continuity", "wcsph_summation", "wcsph_continuity"])
    @test all(==("relaxed"), final.initial_distribution)
    for solver in unique(final.formulation)
        last_rows = final[final.formulation .== solver, :]
        expected = endswith(solver, "continuity") ? gradients : with_shepard
        @test Set(last_rows.method) == expected
        @test all(e -> 0 < e < 0.25, last_rows.velocity_l2_error)
        for row in eachrow(last_rows)
            @test abs(row.energy_ratio - 0.5) < 0.04
        end
    end
    ic = initial_conditions[32]
    discrete_energy = sum(a -> ic.mass[a] *
                               sum(abs2, velocity_function(ic.coordinates[:, a], 0)),
                          eachindex(ic.mass)) / 2
    @test all(e -> e ≈ discrete_energy, initial.kinetic_energy)
    @test maximum(initial.velocity_l2_error) < 1e-12
    @test all(e -> e ≈ 0.5, final.energy_ratio_exact)

    # The final configuration uses continuity density. Verify the actual pressure seen
    # by the WCSPH RHS at startup and the acoustic timestep bound.
    @test fluid_system.density_calculator isa ContinuityDensity
    @test fluid_system.density_diffusion == DensityDiffusionMolteniColagrossi(delta=0.1)
    @test fluid_system.shifting_technique ==
          ConsistentShiftingSun2019(sound_speed_factor=0.1)
    for solver in ("wcsph_continuity", "edac_continuity")
        corrected = filter(row -> row.formulation == solver && row.method == "gradient",
                           history)
        @test first(corrected.particle_volume) ≈ 1
        @test maximum(abs, corrected.particle_volume .- 1) < 0.005
    end
    problem = semidiscretize(semi, tspan)
    v0, u0 = problem.u0.x
    TrixiParticles.kick!(similar(v0), v0, u0, problem.p, 0.0)
    @test only(problem.p.semi.systems).pressure ≈ fluid.pressure
    @test dt_max * (sound_speed + U) / smoothing_length <= 0.25
    @test only(unique(history.h_over_dx)) == only(unique(timings.h_over_dx)) == 2.5
    @test smoothing_length / particle_spacing == 2.5
end
