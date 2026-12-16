using Test, TrixiParticles
using LinearAlgebra: dot, norm

include(joinpath(validation_dir(), "slip_wall_2d", "phase5", "ellipse.jl"))
using .SlipWallEllipse: SlipWallEllipse as E

@testset "Mesh normals and signed-distance convention" begin
    wall = E.sample_wall(192, 1 / 96)
    q = E.ellipse_point(0.61)
    n = E.outward_normal(q)
    x = q - 0.04n
    state = wall_state(wall, x)
    @test state.distance ≈ 0.04 atol=0.001
    @test abs(norm(state.normal) - 1) < 1e-14
    @test dot(state.normal, n) < -0.999
    @test norm(state.point - q) < 0.002
    @test wall_state(wall, q + 0.04n).distance < 0
    @test isnothing(wall_state(wall, SVector(0.0, 0.0)))
    reversed = wall_state(SampledWall(wall.sdf; fluid_inside=false), x)
    @test reversed.distance == -state.distance
    @test reversed.normal == -state.normal
    @test reversed.point == state.point
    @test_throws ArgumentError FreeSlip(wall; reflect_viscosity=true)
    narrow = E.sample_wall(96, 1 / 128; band=0.15)
    @test_throws ArgumentError E.setup(24, narrow)
end

@testset "Vertex interpolation preserves 3D mesh distances" begin
    mesh = load_geometry(pkgdir(TrixiParticles, "examples", "preprocessing", "data",
                                "sphere.stl"))
    faces = mesh.face_vertices[1:19:end]
    points = [0.2a + 0.3b + 0.5c for (a, b, c) in faces]
    dx = norm(mesh.max_corner - mesh.min_corner) / 64
    raw = SignedDistanceField(mesh, dx; points)
    smooth = SignedDistanceField(mesh, dx; points, smooth_normals=true)
    @test raw.positions == smooth.positions == points
    @test raw.distances == smooth.distances
    @test any(a -> raw.normals[a] != smooth.normals[a], eachindex(points))
    @test all(n -> norm(n) ≈ 1, smooth.normals)
    s = wall_state(SampledWall(smooth), first(points))
    @test !isnothing(s) && norm(s.normal) ≈ 1
end

@testset "Sampled normals in the pressure and density rates" begin
    wall = E.sample_wall(192, 1 / 128)
    raw_wall = E.sample_wall(192, 1 / 128; smooth_normals=false)
    analytic, sampled, ordinary,
    faceted = (E.setup(24, g) for g in
                                  (E.AnalyticEllipse(), wall, nothing, raw_wall))
    a, b, d, raw = (E.P5.rhs(ode) for ode in (analytic, sampled, ordinary, faceted))
    @test b[1:2, :] ≈ d[1:2, :]
    @test b[3, :] ≈ 100 .* b[4, :]
    @test norm(b[4, :] - a[4, :]) < 0.2norm(raw[4, :] - a[4, :])

    semi = sampled.p.semi
    fluid, boundary = semi.systems
    g = boundary.cache.free_slip.geometry
    @test any(isinf, g.distances)
    expected = copy(g.distances)
    u = sampled.u0.x[2]
    original = copy(u)
    GC.@preserve u E.TP.wrap_u(u, fluid, semi)[1, :] .+= 0.002
    E.P5.rhs(sampled)
    @test g.distances != expected
    copyto!(u, original)
    @test E.P5.rhs(sampled) ≈ b atol=1e-12
    @test g.distances == expected
end
