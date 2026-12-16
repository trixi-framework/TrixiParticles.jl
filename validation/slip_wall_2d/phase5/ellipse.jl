module SlipWallEllipse

using TrixiParticles, CSV
using LinearAlgebra: dot, norm
using Statistics: mean
include("run.jl")
const P5 = SlipWallPhase5
const TP = TrixiParticles
const A = 1.0
const B = 0.75
const OMEGA = 0.7
const END_TIME = 0.1

struct AnalyticEllipse <: TP.AbstractNormalWall{2} end

ellipse_level(x) = (x[1] / A)^2 + (x[2] / B)^2
ellipse_point(t) = SVector(A * cos(t), B * sin(t))
outward_normal(x) = (n=SVector(x[1] / A^2, x[2] / B^2); n / norm(n))

function TP.wall_state(::AnalyticEllipse, x)
    # The closest-point projection is unique in this band (the minimum
    # radius of curvature is B^2/A). No image query is needed in the core.
    level = ellipse_level(x)
    B * abs(sqrt(level) - 1) < 0.4 || return nothing
    u, v = abs.(x)
    lo, hi = 0.0, pi / 2
    # The derivative of half the squared distance to (A cos(t), B sin(t)).
    for _ in 1:55
        t = (lo + hi) / 2
        s, c = sincos(t)
        g = (B^2 - A^2) * s * c + A * u * s - B * v * c
        if g > 0
            hi = t
        else
            lo = t
        end
    end
    q = copysign.(ellipse_point((lo + hi) / 2), x)
    normal = -outward_normal(q)
    distance = level <= 1 ? norm(x - q) : -norm(x - q)
    return (; point=q, normal, distance, velocity=zero(normal), acceleration=zero(normal))
end

function sample_wall(facets, spacing; band=0.25, smooth_normals=true)
    vertices = stack([ellipse_point(2pi * i / facets) for i in 0:(facets - 1)])
    mesh = TP.Polygon(vertices)
    sdf = SignedDistanceField(mesh, spacing; max_signed_distance=band, smooth_normals)
    return SampledWall(sdf)
end

function query_errors(wall)
    rows = NamedTuple[]
    for offset in (-0.08, -0.035, 0.0, 0.035, 0.08)
        errors = map(0:255) do i
            q = ellipse_point(2pi * (i + 0.371) / 256)
            outward = outward_normal(q)
            x = q - offset * outward
            s = wall_state(wall, x)
            isnothing(s) && error("missing query in the ellipse test band")
            return (s.distance - offset, norm(s.point - q), norm(s.normal + outward))
        end
        push!(rows,
              (; offset, distance_rms=sqrt(mean(r -> r[1]^2, errors)),
               projection_rms=sqrt(mean(r -> r[2]^2, errors)),
               normal_rms=sqrt(mean(r -> r[3]^2, errors))))
    end
    return rows
end

# Steady inviscid manufactured flow. Its elliptical streamlines are tangent to
# the wall, ∇⋅v=0 and v⋅∇v=−Ω²x. A prescribed body force balances this acceleration
# so that exact EDAC pressure and density are constants. This isolates the wall
# velocity extension from curved-wall viscosity and pressure reconstruction.
velocity(x) = OMEGA * SVector(-A / B * x[2], B / A * x[1])
force(x, v, rho, p, t) = -OMEGA^2 * x

function setup(n, geometry)
    dx = 1 / n
    scale = TP.SMatrix{2, 2}(A, 0.0, 0.0, B)
    x, area = P5.polar_cloud(n, 0.0, 1.0)
    b, area_b = P5.polar_cloud(n, 1.0, 1 + 6dx)
    ic = InitialCondition(; coordinates=scale * x, density=1.0, mass=A * B .* area,
                          velocity, particle_spacing=dx)
    wall = InitialCondition(; coordinates=scale * b, density=1.0, mass=A * B .* area_b,
                            particle_spacing=dx)
    fluid = P5.fluid(:edac, ic, WendlandC6Kernel{2}(), 2dx, 10.0; source_terms=force)
    slip = isnothing(geometry) ? nothing :
           FreeSlip(geometry; reflect_continuity=true,
                    reflect_edac=true)
    return P5.problem(fluid, wall, slip, END_TIME)
end

function experiment(n, geom; tight=false)
    ode = setup(n, geom)
    semi = ode.p.semi
    f = first(semi.systems)
    exact = AnalyticEllipse()
    S = TP.compact_support(f, f)
    # The analytical projection is evaluated independently of the interpolated
    # wall, including for the clearance and velocity-error normal in each row.
    truth(x) = wall_state(exact, x)
    function near(x)
        s = truth(x)
        return !isnothing(s) && s.distance < S
    end
    x0 = [SVector{2}(z) for z in eachcol(f.initial_condition.coordinates)]
    band = near.(x0)
    rate = P5.rhs(ode)[end, :]
    divergence = P5.rms(rate[band], f.mass[band])
    if !isnothing(geom)
        any(z -> isnothing(wall_state(geom, z)), x0[band]) &&
            error("wall-query band misses fluid particles")
    end
    sol, stats = P5.flow(ode, END_TIME, 10.0; tight)
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        GC.@preserve v u begin
            vf = TP.wrap_v(v, f, semi)
            x = [SVector{2}(z) for z in eachcol(TP.wrap_u(u, f, semi))]
            s = truth.(x)
            d = [isnothing(q) ? Inf : q.distance for q in s]
            mask = d .< S
            m = f.mass
            reference = velocity.(x)
            err = [TP.current_velocity(vf, f, i) - reference[i] for i in eachindex(x)]
            normal = [dot(err[i], s[i].normal) for i in findall(mask)]
            p = [TP.current_pressure(vf, f, i) for i in eachindex(x)]
            p .-= dot(m, p) / sum(m)
            return (; t, velocity=P5.rms(norm.(err), m) / P5.rms(norm.(reference), m),
                    normal=P5.rms(normal, m[mask]) /
                           P5.rms(norm.(reference[mask]), m[mask]),
                    pressure=P5.rms(p[mask], m[mask]) / OMEGA^2,
                    clearance=n * minimum(d))
        end
    end
    clearance = minimum(r -> r.clearance, rows)
    clearance >= 0 || error("sampled crossing of the reference ellipse")
    return (; n, tight, divergence, stats...,
            velocity=P5.time_rms([r.velocity for r in rows]),
            normal=maximum(r -> r.normal, rows), pressure=maximum(r -> r.pressure, rows),
            clearance), rows
end

function campaign(out, mode)
    mkpath(out)
    if mode === :queries
        path = joinpath(out, "queries.csv")
        ispath(path) && error("use a fresh directory")
        rows = [(; path=:analytic, facets=0, spacing=0.0, smooth=false, row...)
                for row in query_errors(AnalyticEllipse())]
        for (route, facets, spacing) in
            vcat([(:facets, m, 1/256) for m in (32, 64, 128, 256)],
                 [(:samples, 256, 1/n) for n in (32, 64, 128, 256)]),
            smooth in (false, true)

            wall = sample_wall(facets, spacing; smooth_normals=smooth)
            append!(rows,
                    [(; path=route, facets, spacing, smooth, row...)
                     for row in query_errors(wall)])
        end
        CSV.write(path, rows)
    else
        mode in (:ordinary, :analytic, :mesh48, :mesh96, :mesh192, :raw192) ||
            error("invalid comparison mode")
        facets = mode === :mesh48 ? 48 :
                 mode === :mesh96 ? 96 : mode in (:mesh192, :raw192) ? 192 : 0
        path = joinpath(out, "$mode.csv")
        history_path = joinpath(out, "$(mode)_history.csv")
        (ispath(path) || ispath(history_path)) && error("use a fresh directory")
        geom = mode === :ordinary ? nothing :
               mode === :analytic ? AnalyticEllipse() :
               sample_wall(facets, 1/128; smooth_normals=mode !== :raw192)
        for n in (24, 32, 48), tight in (false, true)
            tight && !(mode in (:analytic, :mesh192) && n >= 32) && continue
            row, history = experiment(n, geom; tight)
            CSV.write(path, [(; mode, facets, row...)]; append=isfile(path))
            CSV.write(history_path,
                      [(; mode, facets, n, tight, h...) for h in history];
                      append=isfile(history_path))
        end
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        error("usage: ellipse.jl output_directory queries|ordinary|analytic|mesh48|mesh96|mesh192|raw192")
    SlipWallEllipse.campaign(ARGS[1], Symbol(ARGS[2]))
end
