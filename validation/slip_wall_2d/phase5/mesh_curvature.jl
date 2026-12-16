module SlipWallMeshCurvature

using TrixiParticles, CSV
using LinearAlgebra: I, cross, dot, norm, normalize, tr
using Statistics: mean
include("ellipse.jl")
const E = SlipWallEllipse
const P5 = E.P5
const TP = TrixiParticles
const FD = TP.ForwardDiff

struct CurvedEllipse <: TP.AbstractNormalWall{2} end
TP.has_wall_curvature(::CurvedEllipse) = true

function TP.wall_state(::CurvedEllipse, x)
    state = wall_state(E.AnalyticEllipse(), x)
    isnothing(state) && return nothing
    (; point, distance, normal) = state
    a, b = E.A, E.B
    k = a*b / ((a*point[2]/b)^2 + (b*point[1]/a)^2)^(3/2)
    B = -k / (1 - distance*k) * (I - normal * permutedims(normal))
    return (; state..., curvature=B)
end

function ellipse_mesh(facets, ds)
    mesh = TP.Polygon(stack([E.ellipse_point(2pi*i/facets) for i in 0:(facets - 1)]))
    sdf = SignedDistanceField(mesh, ds; max_signed_distance=0.37, smooth_normals=true)
    return SampledWall(sdf; curvature=true, smoothing_length=2.5ds)
end

function sphere_mesh(m; axes=SVector(1.0, 1.0, 1.0))
    faces = NTuple{3, SVector{3, Float64}}[]
    normals = SVector{3, Float64}[]
    for axis in 1:3, side in (-1.0, 1.0)
        function point(i, j)
            v = SVector(side, 2i/m-1, 2j/m-1)
            x = SVector(v[mod1(2-axis, 3)], v[mod1(3-axis, 3)], v[mod1(4-axis, 3)])
            return axes .* (x/norm(x))
        end
        for i in 0:(m - 1), j in 0:(m - 1)
            a, b, c, d = point(i, j), point(i+1, j), point(i+1, j+1), point(i, j+1)
            for (p, q, r) in ((a, b, c), (a, c, d))
                n = cross(q-p, r-p)
                if dot(n, p)<0
                    push!(faces, (p, r, q));
                    push!(normals, -n/norm(n))
                else
                    push!(faces, (p, q, r));
                    push!(normals, n/norm(n))
                end
            end
        end
    end
    # The mesh constructor assembles shared-edge and vertex normals.
    return TP.TriangleMesh(faces, normals, reduce(vcat, collect.(faces)))
end

function sampled_sphere(m, ds; axes=SVector(1.0, 1.0, 1.0), fluid_inside=true)
    sdf = SignedDistanceField(sphere_mesh(m; axes), ds; max_signed_distance=0.53,
                              smooth_normals=true)
    return SampledWall(sdf; curvature=true, smoothing_length=2.5ds, fluid_inside)
end

function curvature_error(exact, sampled, points)
    data = map(points) do x
        a = wall_state(exact, x)
        b = wall_state(sampled, x)
        isnothing(b) && error("missing geometry query")
        reference = hasproperty(a, :curvature) ? a.curvature :
                    -(I - a.normal*permutedims(a.normal))/norm(x)
        J = TP.reflection_tangent_map(reference, a.distance)
        K = TP.reflection_tangent_map(b.curvature, b.distance)
        return (b.distance-a.distance, norm(b.normal-a.normal), norm(b.curvature-reference),
                TP.det(K)-TP.det(J))
    end
    return (; distance=sqrt(mean(r->r[1]^2, data)), normal=sqrt(mean(r->r[2]^2, data)),
            curvature=sqrt(mean(r->r[3]^2, data)), volume=sqrt(mean(r->r[4]^2, data)))
end

# The streamfunction is constant on the ellipse. Its derivatives satisfy
# ∂ₙ(v⋅τ) = κ_in (v⋅τ) at the wall, so the exact strain traction vanishes.
function stream(x)
    H = SVector(1/E.A^2, 1/E.B^2)
    phi = 1 - dot(H, abs2.(x))
    grad = -2 .* H .* x
    g = dot(grad, grad)
    k = -g*sum(H) + 10dot(H, abs2.(grad))
    return (phi*g^2 + phi^2*k)/32
end
turn(x) = SVector(-x[2], x[1])
ellipse_velocity(x) = turn(FD.gradient(stream, x))
ellipse_viscosity(x) = P5.NU * turn(FD.gradient(z -> tr(FD.hessian(stream, z)), x))

function ellipse_problem(n, geom; viscous_operator=:adami)
    dx = 1/n
    scale = TP.SMatrix{2, 2}(E.A, 0.0, 0.0, E.B)
    x, area = P5.polar_cloud(n, 0.0, 1.0)
    dummies, wall_area = P5.polar_cloud(n, 1.0, 1+6dx)
    ic = InitialCondition(; coordinates=scale*x, density=1.0, mass=E.A*E.B .* area,
                          velocity=ellipse_velocity, particle_spacing=dx)
    boundary = InitialCondition(; coordinates=scale*dummies, density=1.0,
                                mass=E.A*E.B .* wall_area, particle_spacing=dx)
    f = P5.fluid(:edac, ic, WendlandC6Kernel{2}(), 2dx, 10.0;
                 viscosity=ViscosityAdami(nu=P5.NU))
    slip = isnothing(geom) ? nothing :
           FreeSlip(geom; reflect_continuity=true, reflect_edac=true, viscous_operator)
    return P5.problem(f, boundary, slip, 0.1)
end

sphere_velocity(x) = 0.7SVector(-x[2], x[1], 0.0)
sphere_force(x, v, rho, p, t) = -0.49SVector(x[1], x[2], 0.0)

function sphere_problem(n, geom; moving=false, viscous_operator=:adami)
    dx = 1/n
    endpoints = (-n - 5):(n + 4)
    cloud = [dx*SVector(i+0.5, j+0.5, k+0.5)
             for i in endpoints, j in endpoints, k in endpoints]
    # Keep even the coarsest faceted SDF on the fluid side of the frozen cloud.
    margin = moving ? 0.2dx : 0.5dx
    coords = stack([x for x in cloud if norm(x) < 1-margin])
    dummies = stack([x for x in cloud if 1 <= norm(x) < 1+4dx])
    ic = InitialCondition(; coordinates=coords, density=1.0, velocity=sphere_velocity,
                          particle_spacing=dx)
    boundary = InitialCondition(; coordinates=dummies, density=1.0, particle_spacing=dx)
    f = P5.fluid(:edac, ic, WendlandC6Kernel{3}(), 1.6dx, 10.0;
                 viscosity=ViscosityAdami(nu=P5.NU),
                 source_terms=moving ? sphere_force : nothing)
    slip = isnothing(geom) ? nothing :
           FreeSlip(geom; reflect_continuity=true, reflect_edac=true, viscous_operator)
    return P5.problem(f, boundary, slip, 0.05)
end

function operators(ode, geometry, exact_viscosity)
    f = first(ode.p.semi.systems)
    x = [SVector{ndims(f)}(p) for p in eachcol(f.initial_condition.coordinates)]
    data = P5.rhs(ode)
    acceleration = [SVector{ndims(f)}(view(data, 1:ndims(f), i)) for i in eachindex(x)]
    reference = exact_viscosity.(x)
    R = TP.compact_support(f, f)
    band = map(x) do p
        s = wall_state(geometry, p)
        return !isnothing(s) && 0 <= s.distance < R
    end
    residual = P5.rms(norm.(acceleration-reference)[band], f.mass[band])
    ref_viscosity = P5.rms(norm.(reference)[band], f.mass[band])
    divergence = P5.rms(data[end, band], f.mass[band])
    return (; residual, ref_viscosity, divergence, fluid_particles=length(x))
end

function moving_sphere(n, geometry; tight=false, viscous_operator=:adami)
    ode = sphere_problem(n, geometry; moving=true, viscous_operator)
    sol, stats = P5.flow(ode, 0.05, 10.0; tight)
    semi = ode.p.semi
    f = first(semi.systems)
    m = f.mass
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        GC.@preserve v u begin
            vf = TP.wrap_v(v, f, semi)
            x = [SVector{3}(z) for z in eachcol(TP.wrap_u(u, f, semi))]
            p = [TP.current_pressure(vf, f, i) for i in eachindex(x)]
            p .-= dot(m, p)/sum(m)
            vel = [TP.current_velocity(vf, f, i) for i in eachindex(x)]
            ref = sphere_velocity.(x)
            err = vel-ref
            band = norm.(x) .> 1-TP.compact_support(f, f)
            radial = [dot(err[i], x[i])/norm(x[i]) for i in findall(band)]
            return (; t, velocity=P5.rms(norm.(err), m)/P5.rms(norm.(ref), m),
                    normal=P5.rms(radial, m[band])/P5.rms(norm.(ref)[band], m[band]),
                    pressure=P5.rms(p[band], m[band])/0.49,
                    clearance=(1-maximum(norm, x))*n)
        end
    end
    clearance = minimum(r->r.clearance, rows)
    clearance>=0 || error("sampled sphere wall crossing")
    return (; n, tight, stats..., clearance,
            velocity=P5.time_rms([r.velocity for r in rows]),
            normal=maximum(r->r.normal, rows), pressure=maximum(r->r.pressure, rows)), rows
end

function run(out, phase)
    mkpath(out)
    path = joinpath(out, "$phase.csv")
    ispath(path) && error("use a fresh directory")
    if phase === :ellipse
        exact = CurvedEllipse()
        points = [q-0.07E.outward_normal(q)
                  for q in E.ellipse_point.(range(0, 2pi; length=257)[1:(end - 1)])]
        rows, queries = NamedTuple[], NamedTuple[]
        for (facets, sample_n) in ((96, 128), (192, 128), (384, 128), (384, 64), (384, 256))
            sampled = ellipse_mesh(facets, 1/sample_n)
            push!(queries, (; facets, sample_n, curvature_error(exact, sampled, points)...))
            if sample_n==128 || facets==384
                for n in (24, 32, 48)
                    ode = ellipse_problem(n, sampled)
                    push!(rows,
                          (; kind=:sampled, facets, sample_n, n,
                           operators(ode, exact, ellipse_viscosity)...))
                end
            end
        end
        for n in (24, 32, 48), (kind, geom) in ((:analytic, exact), (:ordinary, nothing))
            push!(rows,
                  (; kind, facets=0, sample_n=0, n,
                   operators(ellipse_problem(n, geom), exact, ellipse_viscosity)...))
        end
        CSV.write(path, rows)
        CSV.write(joinpath(out, "ellipse_curvature.csv"), queries)
    elseif phase in (:sphere, :moving)
        exact = RadialShell((0.0, 0.0, 0.0), 1.0)
        rows, queries = NamedTuple[], NamedTuple[]
        if phase===:sphere
            points = [0.88normalize(x)
                      for x in (SVector(i, j, k) for i in -3:3, j in -3:3, k in -3:3)
                      if !iszero(x)]
            for (m, sample_n) in ((8, 20), (16, 20), (16, 28))
                sampled = sampled_sphere(m, 1/sample_n)
                push!(queries, (; m, sample_n, curvature_error(exact, sampled, points)...))
                for n in (12, 16, 20)
                    push!(rows,
                          (; kind=:sampled, m, sample_n, n,
                           operators(sphere_problem(n, sampled), exact, zero)...))
                end
            end
            for n in (12, 16, 20),
                (kind, geom) in ((:analytic, exact), (:ordinary, nothing))
                push!(rows,
                      (; kind, m=0, sample_n=0, n,
                       operators(sphere_problem(n, geom), exact, zero)...))
            end
            CSV.write(joinpath(out, "sphere_curvature.csv"), queries)
        else
            sampled = sampled_sphere(16, 1/28)
            histories = NamedTuple[]
            for n in (12, 16),
                (kind, g) in
                ((:ordinary, nothing), (:analytic, exact), (:sampled, sampled)),
                tight in (false, true)

                tight && (n!=16 || kind===:ordinary) && continue
                r, h = moving_sphere(n, g; tight)
                push!(rows, (; kind, r...))
                append!(histories, [(; kind, n, tight, x...) for x in h])
                CSV.write(path, rows)
            end
            CSV.write(joinpath(out, "moving_history.csv"), histories)
        end
        CSV.write(path, rows)
    else
        error("expected ellipse, sphere or moving")
    end
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 ||
        error("usage: mesh_curvature.jl output_directory ellipse|sphere|moving")
    SlipWallMeshCurvature.run(ARGS[1], Symbol(ARGS[2]))
end
