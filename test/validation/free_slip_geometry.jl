using Test, TrixiParticles
using LinearAlgebra: norm, transpose

include(joinpath(validation_dir(), "slip_wall_2d", "phase5", "run.jl"))
using .SlipWallPhase5: SlipWallPhase5 as P5

@testset "Rotating the channel rotates the RHS" begin
    for (solver, dim, n) in ((:edac, 2, 32), (:wcsph, 2, 32), (:edac, 3, 12))
        aligned, _, _, _, _ = P5.vortex_setup(n, solver, :planar, dim, 10.0)
        geometry, _, _, _, _ = P5.vortex_setup(n, solver, :geometry, dim, 10.0)
        rotated, Q, _, _, _ = P5.vortex_setup(n, solver, :rotated, dim, 10.0)
        ref = P5.rhs(aligned)
        @test P5.rhs(geometry) ≈ ref atol=1e-10
        r = P5.rhs(rotated)
        @test transpose(Q)*r[1:dim, :] ≈ ref[1:dim, :] atol=1e-10
        @test r[(dim + 1):end, :] ≈ ref[(dim + 1):end, :] atol=1e-10
    end
end

@testset "Radial stencil covers inner-wall images" begin
    TP = TrixiParticles
    ode, g, _, _, _ = P5.shell_setup(24, :geometry, true; frozen=true)
    fluid, wall = ode.p.semi.systems
    slip = wall.cache.free_slip
    x = fluid.initial_condition.coordinates
    R = TP.compact_support(fluid, fluid)
    outside_real_band = 0
    target_ids = findall(z -> z < g.inner + R, norm.(eachcol(x)))
    for a in target_ids[1:11:end]
        target = TP.image_target(slip, x, a, fluid)
        found = Set{Int}()
        search = wall.cache.image_search
        TP.foreach_neighbor(x, x, search, SerialBackend(), a) do i, b, d, r
            image = TP.image_pair(slip, target, x, b, d, R)
            if !isnothing(image) && image.distance < R
                push!(found, b)
                outside_real_band += r >= R
            end
        end
        # Brute-force geometric reflection, independent of the solver's search.
        ref = Set{Int}()
        cutoff_candidates = Set{Int}()
        xa = SVector{2}(x[:, a])
        tol = 32eps(eltype(x))
        for b in axes(x, 2)
            xb = SVector{2}(x[:, b])
            rb = norm(xb)
            rwall = rb-g.inner < g.outer-rb ? g.inner : g.outer
            clearance = abs(rwall-rb)
            distance = norm(xa - (2rwall/rb-1)*xb)
            if max(clearance, distance) < R-tol
                push!(ref, b)
            elseif max(clearance, distance) <= R+tol
                push!(cutoff_candidates, b)
            end
        end
        # A pair exactly on the kernel cutoff has zero weight; the two
        # displacement formulas can round to opposite sides of the cutoff.
        @test ref ⊆ found && found ⊆ union(ref, cutoff_candidates)
    end
    @test outside_real_band > 0
end

@testset "Wall queries follow prescribed translation" begin
    TP = TrixiParticles
    ode, d, u, _, _ = P5.wave_setup(32, :edac, :geometry, true)
    f, w = ode.p.semi.systems
    t = 0.03125
    rates, _ = ode.u0.x
    GC.@preserve rates begin
        vf = TP.wrap_v(rates, f, ode.p.semi)
        vf[2, :] .= u(t)
    end
    # Uniform flow matching wall velocity has no acoustic compression even
    # when the prescribed walls have nonzero acceleration.
    data = P5.rhs(ode, t)
    @test maximum(abs, data[3:4, :]) < 1e-11
    state = wall_state(w.cache.free_slip.geometry, SVector(0.25, 0.1))
    @test state.point ≈ SVector(0.25, d(t))
    @test state.velocity ≈ SVector(0.0, u(t))
    @test state.acceleration ≈ SVector(0.0, P5.ACCELERATION*cos(P5.OMEGA*t))
    @test state.distance ≈ 0.1-d(t)
    @test_throws ArgumentError ParallelPlanes((0.0, 0.0), 0, 1)
    @test_throws ArgumentError RadialShell((0.0, 0.0), 1; inner=1.1)
end
