using Test, TrixiParticles
include(joinpath(validation_dir(), "slip_wall_2d", "phase4", "run.jl"))
using .SlipWallPhase4: SlipWallPhase4 as P4

@testset "Phase 4 matched Mach controls" begin
    TP = TrixiParticles
    for solver in P4.SOLVERS
        base = P4.settings(64, solver, :wall, :fixed)
        high = P4.settings(64, solver, :wall, :matched_shift)
        standard = P4.settings(64, solver, :wall, :standard)
        @test high.c == 20 && high.h == base.h && high.cap < base.cap
        @test high.diffusion ≈ base.diffusion
        @test standard.diffusion ≈ 2base.diffusion
        a = first(P4.problem(base).p.semi.systems)
        b = first(P4.problem(high).p.semi.systems)
        @test a.initial_condition.coordinates == b.initial_condition.coordinates
        @test TP.shifting_technique(a).v_factor * base.c ≈
              TP.shifting_technique(b).v_factor * high.c
        @test TP.system_sound_speed(b) == high.c
        if solver === :edac
            @test b.nu_edac ≈ a.nu_edac
        else
            @test maximum(abs, b.initial_condition.density .- 1) ≈
                  maximum(abs, a.initial_condition.density .- 1) / 4
            @test b.mass ≈ b.initial_condition.density ./ 64^2
            @test b.density_diffusion.delta * high.h * high.c ≈ base.diffusion
        end
    end
    for geom in P4.GEOMETRIES
        k = P4.settings(32, :edac, geom, :exact_viscosity)
        fluid = first(P4.problem(k).p.semi.systems)
        @test isnothing(fluid.viscosity)
        x = SVector(0.17, 0.255)
        @test fluid.source_terms(x, zero(x), 1.0, 0.0, 0.02) ≈
              -8pi^2 * 0.01 * P4.V.velocity(x, 0.02, 0.01)
    end
end
