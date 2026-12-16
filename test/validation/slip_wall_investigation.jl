# Offline verification for the manufactured operators and frozen substitutions.
using TrixiParticles, Test
include(joinpath(validation_dir(), "slip_wall_2d", "investigation", "experiments.jl"))
using .SlipWallExperiments: SlipWallExperiments as E

@testset "Continuity and isolated transport" begin
    periodic(n, g,
             seed=0) = only(r
                            for r in E.manufactured(n, :edac, g, :periodic, 1.6, seed)
                            if r.region === :whole)
    raw = periodic(32, :none, 1234)
    for g in (:gradient, :mixed)
        probe = periodic(32, g, 1234)
        @test probe.constant_rms == 0
        @test probe.affine_max < 1e-12
        @test probe.compression < raw.compression
    end
    a, b = periodic(32, :gradient), periodic(64, :gradient)
    @test 3.9 < a.compression/b.compression < 4.1
    @test 3.9 < a.visc_vortex/b.visc_vortex < 4.1
    @test a.solenoidal_rms < 1e-12
    for solver in (:wcsph, :edac)
        ode = E.setup(32, solver, :gradient; uniform=true, analytic_viscosity=true)
        coords = first(ode.p.semi.systems).initial_condition.coordinates
        ref = [-8pi^2 * 0.01 * E.V.velocity(x, 0.0, 0.01) for x in eachcol(coords)]
        @test E.rates(ode, x -> E.V.velocity(x, 0.0, 0.01)).a ≈ ref
        off = E.rates(E.setup(32, solver, :gradient; diffusion=false))
        @test all(iszero, solver===:edac ? off.dp : off.drho)
    end
end

@testset "Wall moment and density attribution" begin
    thin = E.pressure_test(32, :edac, :gradient, :gradient)
    deep = E.pressure_test(32, :edac, :gradient, :gradient; depth=2)
    @test thin.constant_rms > 1e-4
    @test deep.constant_rms < 1e-12
    @test deep.exact ≈ deep.difference
    @test max(thin.balance, deep.balance) < 1e-12
    baseline = E.density_test(64, :baseline)
    reconstruct = E.density_test(64, :reconstruction_only)
    force = E.density_test(64, :force_only)
    @test force.density_rms == baseline.density_rms
    @test reconstruct.density_rms < baseline.density_rms / 5
    @test baseline.pressure_rms ≈ 100baseline.density_rms
    @test E.density_test(64, :reset_fluid).force_wall ≈
          E.V.measure_force(E.setup(64, :wcsph, :gradient)).wall_force_error
end
