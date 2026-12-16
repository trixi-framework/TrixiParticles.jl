using Test, TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :SlipWallStudy)
    include(joinpath(validation_dir(), "slip_wall_2d", "study.jl"))
end

@testset "Frozen stencil, pressure replay and matched controls" begin
    S = SlipWallStudy
    V = S.Vortex
    k = S.settings(:core, 16, :wcsph, :summation, :gradient)
    ode = S.problem(k; frozen=true)
    original = V.measure_force(ode)
    metrics,
    layers = S.frozen_measurements(ode, S.problem(k; frozen=true, constant_pressure=1.0), k)
    getval(region, name,
           stat) = only(r.value
                        for r in metrics
                        if
                        (r.region, r.metric, r.statistic) == (region, name, stat))
    @test getval(:wall, :force_native, :relative_l2) ≈ original.wall_force_error
    @test getval(:interior, :force_native, :relative_l2) ≈ original.interior_force_error
    @test getval(:wall, :force_exact_both, :relative_l2) < original.wall_force_error / 2
    @test getval(:wall, :affine, :maximum) < 1e-12
    @test getval(:whole, :fallbacks, :count) == 0
    @test all(r -> r.count == 2k.n, filter(r -> r.system === :dummy, layers))
    @test V.measure_force(ode) == original

    # Matched coordinates with either EOS, across density modes, and with/without walls.
    jitter = S.settings(:jitter, 16, :edac, :continuity, :none; seed=1234)
    ic(ode) = first(ode.p.semi.systems).initial_condition
    cloud = ic(S.problem(jitter)).coordinates
    @test cloud ==
          ic(S.problem(merge(jitter, (; solver=:wcsph, density_mode=:summation)))).coordinates
    @test 0 < maximum(abs, cloud - ic(ode).coordinates) <= 0.1 / k.n
    periodic = S.problem(merge(k, (; geometry=:periodic)))
    @test length(periodic.p.semi.systems) == 1
    @test ic(periodic).coordinates == ic(ode).coordinates
    @test ic(periodic).mass == ic(ode).mass

    stokes = S.settings(:stokes, 16, :edac, :continuity, :none)
    @test 0.96 < S.stokes_drag(S.problem(stokes), stokes.nu) < 1.0
    @test abs(S.stokes_drag(S.problem(stokes; wall_viscosity=nothing), stokes.nu)) < 1e-12
end

@testset "Study schedule and saved flow measurements" begin
    S = SlipWallStudy
    jobs = S.schedule((:core, :benchmark))
    @test count(r -> r.protocol === :core, jobs) == 32
    @test count(r -> r.protocol === :benchmark, jobs) == 160
    @test allunique(r.path for r in jobs)
    @test all(count(r -> r.n == 32 && r.rep == i, jobs) == 8 for i in 1:5)
    @test S.settings(:mach_fixed_diffusion, 32, :edac, :summation, :gradient).alpha == 0.25
    @test S.settings(:quadrature, 128, :edac, :continuity, :gradient).h_over_dx > 2.5

    out = mktempdir()
    S.run_study(out, (:core,); resolutions=(16,), solvers=(:edac,),
                density_modes=(:summation,), gradients=(:gradient,), t_end=0.002,
                n_intervals=2)
    job = only(CSV.File(joinpath(out, "planned.csv")))
    dir = joinpath(out, job.path)
    @test only(CSV.File(joinpath(dir, "outcome.csv"))).status == "ok"
    history = collect(CSV.File(joinpath(dir, "history.csv")))
    wall = filter(r -> r.region == "wall", history)
    @test getproperty.(wall, :time) == [0.0, 0.001, 0.002]
    @test first(wall).count == 160
    @test only(r.count for r in history if r.region == "strip" && r.time == 0) == 64
    @test first(wall).pressure < 1e-12 && first(wall).velocity == 0
    metrics = collect(CSV.File(joinpath(dir, "metrics.csv")))
    result = only(r
                  for r in metrics
                  if (r.region, r.metric, r.statistic) == ("wall", "normal", "time_rms"))
    @test result.value ≈ sqrt((wall[1].normal^2 + 2wall[2].normal^2 + wall[3].normal^2) / 4)
    @test only(CSV.File(joinpath(dir, "solve.csv"))).naccept > 0
    @test_throws ArgumentError S.run_study(out, (:core,))
end
