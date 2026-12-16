using Test, TrixiParticles

if !isdefined(@__MODULE__, :SlipWallStudy)
    include(joinpath(validation_dir(), "slip_wall_2d", "study.jl"))
end

@testset "Free-slip images reproduce a periodic extension" begin
    S = SlipWallStudy
    V = S.Vortex
    TP = TrixiParticles
    function viscous_rhs(ode, field)
        semi = ode.p.semi
        fluid = first(semi.systems)
        v, u = ode.u0.x
        dv = zero(v)
        GC.@preserve v begin
            vf = TP.wrap_v(v, fluid, semi)
            for (i, x) in enumerate(eachcol(fluid.initial_condition.coordinates))
                vf[1:2, i] .= field(x)
            end
        end
        TP.kick!(dv, v, u, ode.p, 0.0)
        return S.accelerations(dv, fluid, semi)
    end

    vortex(x) = V.velocity(x, 0.0, 0.01)
    shear(x) = SVector(cospi(2x[2]), 0.0)
    for solver in (:wcsph, :edac), n in (16, 32)
        params = (n, solver, :continuity, :gradient, 0.01, 10.0, 0.1)
        options = (; constant_pressure=0.0, shifting=false)
        periodic = V.problem(params...; options..., geometry=:periodic)
        slip = V.problem(params...; options..., reflect_viscosity=true, wall_gradient=:none)
        for field in (vortex, shear)
            @test viscous_rhs(slip, field) ≈ viscous_rhs(periodic, field) atol=1e-11
        end
        @test all(iszero, viscous_rhs(slip, _ -> SVector(1.0, 0.0)))
    end
end

@testset "Dynamic mass uses the current stage" begin
    V = SlipWallVortex
    params = (64, :wcsph, :summation, :gradient, 0.01, 10.0, 0.1)
    ode = V.problem(params...; frozen=true, dynamic_mass=true)
    f, w = ode.p.semi.systems
    mass = w.boundary_model.hydrodynamic_mass
    @test mass !== w.initial_condition.mass
    initial = copy(w.initial_condition.mass)
    ref = V.measure_force(ode)
    @test ref.wall_force_error <
          V.measure_force(V.problem(params...; frozen=true)).wall_force_error/4
    first_stage = copy(mass)
    v, u = ode.u0.x
    original = copy(u)
    # A trial normal displacement changes the quadrature. Reject the trial stage
    # and check that both forces and masses return to the original values.
    GC.@preserve u begin
        x = TrixiParticles.wrap_u(u, f, ode.p.semi)
        x[2, :] .+= 0.001
    end
    V.measure_force(ode)
    @test maximum(abs, mass-first_stage)>1e-7
    copyto!(u, original)
    fill!(mass, NaN)
    @test V.measure_force(ode)==ref
    @test mass==first_stage
    @test w.initial_condition.mass==initial
    @test all(isfinite, mass)
end

@testset "Planar configuration and correction endpoints" begin
    V = SlipWallVortex
    @test_throws ArgumentError PlanarFreeSlip(axis=0, lower=0, upper=1)
    @test_throws ArgumentError PlanarFreeSlip(axis=1, lower=1, upper=1)
    p = (32, :edac, :continuity, :gradient, 0.01, 10.0, 0.1)
    @test_throws ArgumentError V.problem(p...; dynamic_mass=true)
    @test_throws ArgumentError V.problem(p...; reflect_viscosity=true,
                                         wall_viscosity=ViscosityAdami(nu=0.01))
    @test_throws ArgumentError V.problem(p...; geometry=:periodic, reflect_viscosity=true)
    @test_throws ArgumentError V.problem(p...; wall_depth=0)
    @test_throws ArgumentError V.problem(p...; wall_gradient=:unknown)
    f, w = V.problem(p...; wall_depth=2, wall_gradient=:none).p.semi.systems
    @test nparticles(w)==2*10*32
    @test TrixiParticles.system_correction(f) isa GradientCorrection
    @test isnothing(TrixiParticles.system_correction(w))
end
