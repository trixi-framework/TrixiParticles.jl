using Test, TrixiParticles
using LinearAlgebra: norm

if !isdefined(@__MODULE__, :SlipWallPhase3)
    include(joinpath(validation_dir(), "slip_wall_2d", "phase3", "run.jl"))
end
using .SlipWallPhase3: SlipWallPhase3 as P3

@testset "Pressure reconstruction and wall acceleration" begin
    TP = TrixiParticles
    @test_throws ArgumentError AdamiPressureExtrapolation(reconstruction_order=2)
    for (solver, condition) in ((:edac, :affine), (:edac, :gravity), (:edac, :accelerating))
        affine, exact, displacement, _ = P3.column(16, solver, 1, condition)
        adami, _, _, _ = P3.column(16, solver, 0, condition)
        t = condition === :accelerating ? 0.02 : 0.0
        function extrapolate(ode)
            v, u = ode.u0.x
            TP.update_systems_and_nhs(v, u, ode.p.semi, t)
            return last(ode.p.semi.systems)
        end
        for ode in (affine, adami)
            u = ode.u0.x[2]
            fluid = first(ode.p.semi.systems)
            GC.@preserve u TP.wrap_u(u, fluid, ode.p.semi)[2, :] .+= displacement(t)
        end
        wall = extrapolate(affine)
        baseline = extrapolate(adami).boundary_model
        model = wall.boundary_model
        supported = model.cache.volume .> eps()
        fit = model.cache.pressure_affine_used
        @test any(fit) && any(supported .& .!fit) && any(.!supported)
        @test model.pressure[.!fit] == baseline.pressure[.!fit]
        if condition === :affine
            fit_interior = fit .& (0.32 .< wall.coordinates[1, :] .< 0.68)
            @test any(fit_interior)
            @test model.pressure[fit_interior] ≈
                  [exact(x, t) for x in eachcol(wall.coordinates[:, fit_interior])] atol=1e-12
        else
            # With constant density the acceleration term makes every adjusted
            # pressure sample equal the exact pressure at the dummy point.
            @test model.pressure[supported] ≈
                  [exact(x, t) for x in eachcol(wall.coordinates[:, supported])] atol=1e-12
        end
        first_pressure = copy(model.pressure)
        fill!(model.cache.pressure_cross_moment, NaN)
        extrapolate(affine)
        @test model.pressure == first_pressure
    end
end

@testset "Mirrored density uses the periodic density stencil" begin
    V = P3.V
    TP = TrixiParticles
    @test_throws ArgumentError PlanarFreeSlip(axis=2, lower=0, upper=1,
                                              dynamic_mass=true, reflect_summation=true)
    @test_throws ArgumentError V.problem(16, :edac, :summation, :gradient, 0.01, 10.0, 0.1;
                                         reflect_summation=true)
    for normalize in (false, true)
        args = (32, :wcsph, :summation, :gradient, 0.01, 10.0, 0.1)
        wall = V.problem(args...; frozen=true, shepard=normalize, reflect_summation=true)
        periodic = V.problem(args...; frozen=true, shepard=normalize, geometry=:periodic)
        function density(ode)
            v, u = ode.u0.x
            TP.update_systems_and_nhs(v, u, ode.p.semi, 0.0)
            return copy(first(ode.p.semi.systems).cache.density)
        end
        original = density(wall)
        @test original ≈ density(periodic) atol=1e-13
        f, w = wall.p.semi.systems
        initial = copy(w.boundary_model.hydrodynamic_mass)
        w.boundary_model.hydrodynamic_mass .*= 1.1
        @test density(wall) == original
        copyto!(w.boundary_model.hydrodynamic_mass, initial)
        u = wall.u0.x[2]
        saved = copy(u)
        GC.@preserve u TP.wrap_u(u, f, wall.p.semi)[2, :] .+= 0.002
        @test norm(density(wall) - original) > 1e-6
        copyto!(u, saved)
        @test density(wall) == original
        @test minimum(f.cache.density) > 0
        @test minimum(w.boundary_model.cache.density) > 0
    end
end
