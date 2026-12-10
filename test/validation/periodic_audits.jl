@trixi_testset "Local strain scale and Shepard transport rate" begin
    include(joinpath(validation_dir(), "general", "sun_shifting.jl"))
    include(joinpath(validation_dir(), "corrections", "tgv_transport_comparison.jl"))
    TP = TrixiParticles
    n = 16
    dx = 1 / n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
    ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=x -> 1.0 + 0.05cospi(2x[1]))
    ic.coordinates .+= 0.2dx .* (rand(Random.MersenneTwister(42), 2, n^2) .- 0.5)
    # Rigid rotation and uniform simple shear should give zero and |γ|,
    # respectively, without requiring the analytical velocity in the shift.
    function affine_shift(G, model)
        data = deepcopy(ic)
        data.velocity .= G * data.coordinates
        system = WeaklyCompressibleSPHSystem(data; state_equation=eos,
                                             smoothing_kernel=kernel,
                                             smoothing_length=h,
                                             density_calculator=SummationDensity(),
                                             density_correction=ShepardKernelCorrection(),
                                             gradient_correction=GradientCorrection(),
                                             shifting_technique=model)
        semi = Semidiscretization(system; neighborhood_search=GridNeighborhoodSearch{2}(),
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
        v, u = ode.u0.x
        TP.update_systems_and_nhs(v, u, ode.p.semi, 0.0)
        return only(ode.p.semi.systems).cache.delta_v
    end
    local_shift = SunShiftingStudy.local_sun(3.6, 10.0)
    @test maximum(abs, affine_shift([0 -1; 1 0], local_shift)) < 1e-12
    unit = affine_shift([0 3; 0 0], ConsistentShiftingSun2019(sound_speed_factor=0.1))
    @test norm(unit) > 1e-3
    @test affine_shift([0 3; 0 0], local_shift) ≈ (3 * 3.6dx) .* unit

    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    x = ic.coordinates
    search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box, n_points=n^2)
    TP.PointNeighbors.initialize!(search, x, x)
    s = [SVector(sinpi(2y[2]), cospi(4y[1])) for y in eachcol(x)]
    diag = shepard_transport(x, ic.mass, s, kernel, h, search, SerialBackend())
    function raw_and_shepard(y)
        weights(a, b) = (d=a - b; TP.kernel(kernel, norm(d - round.(d)), h))
        W = [weights(a, b) for a in eachcol(y), b in eachcol(y)]
        raw = W * ic.mass
        return raw, raw ./ (W * (ic.mass ./ raw))
    end
    δ = 1e-6
    field = reduce(hcat, s)
    _, shepard = raw_and_shepard(x)
    raw_plus, shepard_plus = raw_and_shepard(x .+ δ .* field)
    raw_minus, shepard_minus = raw_and_shepard(x .- δ .* field)
    @test diag.rho ≈ shepard
    @test diag.raw_rate ≈ (raw_plus .- raw_minus) ./ (2δ) rtol=1e-6
    @test diag.rate ≈ (shepard_plus .- shepard_minus) ./ (2δ) rtol=1e-6
end

@trixi_testset "Rotating-core transfer benchmark" begin
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "corrections",
                                              "validate_rotating_core.jl");
                                     resolutions=(32,), methods=(:strain,), turns=0.01,
                                     output_directory=mktempdir())
    c = 10.0
    reference(x) = rotating_core_reference(x, c)
    # Verify the finite-sound-speed steady Euler solution independently of the
    # analytical pressure gradient: (v⋅∇)v = -∇p/ρ, and ∇⋅(ρv) = 0.
    for x in (SVector(0.55, 0.54), SVector(0.63, 0.67), SVector(0.97, 0.32))
        exact = reference(x)
        e1, e2 = SVector(1.0, 0.0), SVector(0.0, 1.0)
        δ = 1e-6
        derivative(f, e) = (f(x + δ * e) - f(x - δ * e)) / (2δ)
        pressure(y) = reference(y).pressure
        mass_flux(y) = reference(y).density * reference(y).velocity
        grad_p = SVector(derivative(pressure, e1), derivative(pressure, e2))
        @test grad_p ≈ c^2 * exact.density_gradient atol=1e-8
        @test norm(derivative(y -> reference(y).velocity, exact.velocity) +
                   grad_p / exact.density) < 1e-8
        @test abs(derivative(mass_flux, e1)[1] + derivative(mass_flux, e2)[2]) < 1e-8
        @test c^2 * (exact.density - 1) ≈ exact.pressure atol=1e-12
        @test reference(x + e1).velocity ≈ exact.velocity
    end
    row = only(summaries)
    @test 0 < row.core_shift_rms < row.ring_shift_rms
    @test isfinite(row.velocity_rms) && row.worst_min_spacing > 0
end

@trixi_testset "Shear-wave transverse work balance" begin
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "shear_wave_2d", "audits",
                                              "audit_shear_wave_work.jl");
                                     methods=(:projected, :edac), resolutions=(16,),
                                     t_end=0.05, n_intervals=20,
                                     output_directory=mktempdir())
    # Unequally spaced samples of a known quadratic have an exact integral at
    # the end of each two-step interval (including a short step at a tstop).
    t = [0.0, 0.05, 0.3, 0.32, 0.5]
    @test shear_wave_integrals(t, t .^ 2)[1:2:end] ≈ t[1:2:end] .^ 3 ./ 3
    for r in summaries
        history = collect(CSV.File(joinpath(output_directory,
                                            "work_$(r.method)_16_1234.csv")))
        # Initially v_y = 0, so no term does transverse work. For a WCSPH
        # summed density pressure need not be zero even at that instant.
        initial = first(history)
        @test iszero(initial.ky) && iszero(initial.viscous_ay) && iszero(initial.shift_ay)
        @test (r.method === :projected ? initial.pressure_ay > 0 :
               iszero(initial.pressure_ay))
        @test r.steps + 1 == length(history)
        @test 0 < r.final_ky <= r.peak_ky
        @test r.max_closure < 0.002
    end
end

@trixi_testset "Spatial scales of signed shear-wave work" begin
    include(joinpath(validation_dir(), "shear_wave_2d", "shear_wave.jl"))
    include(joinpath(validation_dir(), "shear_wave_2d", "audits", "shear_wave_scales.jl"))

    # Unequal masses in the same finest cell. A zero-mean covariance can be
    # strictly negative; constant fields contribute to the mean band only.
    mass = [1.0, 2.0]
    coords = [0.100 0.102; 0.111 0.112]
    fields = [SVector(2.0, -6.0, 1.0, -4.0), SVector(-1.0, 3.0, 1.0, -4.0)]
    cache = shear_scale_cache(64, 2)
    source, receiver = shear_cell_budget!(cache, coords, mass, fields, (0.0, 0.0))
    @test source ≈ SVector(0, 0, 0, 0, 0, 0, -18)
    @test receiver ≈ SVector(-12, 0, 0, 0, 0, 0, 0)
    @test shear_cell_budget!(cache, coords .+ 1, mass, fields, (0.0, 0.0)) ==
          (source, receiver)

    # Check the sensitivity for an independent pressure perturbation against the
    # production momentum operator on a nonuniform-mass, nonzero-v_y state.
    TP = TrixiParticles
    ic = shear_wave_initial_condition(32, 1234, 0.01)
    ic.mass .*= 1 .+ 0.03 .* sinpi.(2 .* ic.coordinates[1, :])
    ic.velocity[2, :] .= sinpi.(2 .* ic.coordinates[2, :])
    prob = shear_wave_problem(ic, :sun, 0.01, 10.0, 0.5)
    v, u = prob.u0.x
    semi = prob.p.semi
    sys = only(semi.systems)
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    cache = shear_scale_cache(32, length(sys.mass))
    shear_scale_fields!(cache, sys, TP.wrap_v(v, sys, semi), TP.wrap_u(u, sys, semi), semi)
    function momentum_y()
        dv = zero(v)
        TP.system_interaction!(dv, v, u, semi)
        return copy(TP.wrap_v(dv, sys, semi)[2, :])
    end
    p = copy(sys.pressure)
    a = momentum_y()
    sys.pressure .= 0
    base = momentum_y()
    @test cache.ay ≈ a .- base
    dp = [0.3 + sinpi(8x[1]) * cospi(6x[2]) for x in eachcol(ic.coordinates)]
    sys.pressure .= dp
    @test dot(sys.mass .* cache.vy, momentum_y() .- base) ≈ dot(sys.mass .* cache.z, dp)
    sys.pressure .= p
end
