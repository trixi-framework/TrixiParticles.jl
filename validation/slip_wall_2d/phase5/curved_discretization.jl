module CurvedWallDiscretization

using TrixiParticles, CSV
using LinearAlgebra: dot, norm
include("mesh_curvature.jl")
const C = SlipWallMeshCurvature
const P5 = C.P5
const TP = TrixiParticles

function pressure_replay(n, swirl; curvature_pressure=false, wall_geometry=nothing)
    ode, geometry, pressure, velocity,
    _ = P5.shell_setup(n, :geometry, swirl;
                       viscosity=false, curvature_pressure, wall_geometry)
    semi = ode.p.semi
    f, wall = semi.systems
    v, u = ode.u0.x
    dv = zero(v)
    GC.@preserve v u dv begin
        TP.update_systems_and_nhs(v, u, semi, 0.0)
        x = [SVector{2}(z) for z in eachcol(f.initial_condition.coordinates)]
        radial = x ./ norm.(x)
        ref = -sum.(abs2, velocity.(x)) ./ norm.(x)
        band = [wall_state(geometry, z).distance < TP.compact_support(f, f) for z in x]
        rows = NamedTuple[]
        for replay in (curvature_pressure ? (:centrifugal,) : (:native, :exact_wall))
            if replay === :exact_wall
                wall.boundary_model.pressure .= pressure.(eachcol(wall.coordinates))
            end
            fill!(dv, 0)
            TP.system_interaction!(dv, v, u, semi)
            rate = TP.wrap_v(dv, f, semi)
            a = [SVector(rate[1, i], rate[2, i]) for i in eachindex(x)]
            value = dot.(a, radial)
            kind = isnothing(wall_geometry) ? :analytic : :sampled
            push!(rows,
                  (; n, swirl, kind, replay,
                   radial=P5.rel(value[band], ref[band], f.mass[band]),
                   tangent=P5.rms(norm.(a[band] - value[band] .* radial[band]),
                                  f.mass[band]) /
                           P5.rms(ref[band], f.mass[band])))
        end
        return rows
    end
end

function pressure_campaign(path)
    ispath(path) && error("use a new path: $path")
    rows = NamedTuple[]
    for (swirl, ns) in ((false, (16, 24, 32)), (true, (24, 32, 48))), n in ns
        append!(rows, pressure_replay(n, swirl))
        append!(rows, pressure_replay(n, swirl; curvature_pressure=true))
    end
    points = stack([SVector(cospi(2i/384), sinpi(2i/384)) for i in 0:383])
    sdf = SignedDistanceField(TP.Polygon(points), 1/128; max_signed_distance=0.32,
                              smooth_normals=true)
    wall_geometry = SampledWall(sdf; curvature=true, smoothing_length=2.5/128)
    for n in (16, 24, 32)
        append!(rows, pressure_replay(n, false; wall_geometry))
        append!(rows, pressure_replay(n, false; wall_geometry, curvature_pressure=true))
    end
    CSV.write(path, rows)
end

function swirl_campaign(path)
    ispath(path) && error("use a new path: $path")
    rows = NamedTuple[]
    for (swirl, ns) in ((false, (16, 24, 32)), (true, (24, 32, 48))), n in ns,
        (viscous_operator, correction) in
        ((:adami, false), (:adami, true), (:quadratic, true))

        row,
        _ = P5.curved(n, :geometry, swirl; viscous_operator, curvature_pressure=correction)
        push!(rows, (; row..., viscous_operator, curvature_pressure=correction))
        CSV.write(path, rows)
    end
end

function viscosity_campaign(path, shape)
    ispath(path) && error("use a new path: $path")
    ellipse = shape === :ellipse
    geom = ellipse ? C.CurvedEllipse() : RadialShell((0.0, 0.0, 0.0), 1.0)
    mesh = ellipse ? C.ellipse_mesh(384, 1/256) : C.sampled_sphere(16, 1/28)
    setup = ellipse ? C.ellipse_problem : C.sphere_problem
    reference = ellipse ? C.ellipse_viscosity : zero
    rows = NamedTuple[]
    for (kind, g) in ((:analytic, geom), (:sampled, mesh)),
        n in (ellipse ? (24, 32, 48) : (12, 16, 20)),
        viscous_operator in (:adami, :quadratic)
        ode = setup(n, g; viscous_operator)
        push!(rows,
              (; shape, n, kind, viscous_operator, C.operators(ode, geom, reference)...))
    end
    CSV.write(path, rows)
end

function sphere_joint_campaign(path)
    ispath(path) && error("use a new path: $path")
    exact = RadialShell((0.0, 0.0, 0.0), 1.0)
    rows = NamedTuple[]
    # Refine the geometry alongside the fluid, and also hold N=16 fixed
    # while making the same geometry changes.
    for (n, facets, sample_n) in ((12, 16, 28), (16, 24, 36), (20, 32, 48))
        g = C.sampled_sphere(facets, 1/sample_n)
        for grid in unique((n, 16))
            ode = C.sphere_problem(grid, g; viscous_operator=:quadratic)
            push!(rows, (; n=grid, facets, sample_n, C.operators(ode, exact, zero)...))
            CSV.write(path, rows)
        end
    end
end

function moving_campaign(path, kind)
    ispath(path) && error("use a new path: $path")
    geometry = kind === :analytic ? RadialShell((0.0, 0.0, 0.0), 1.0) :
               C.sampled_sphere(16, 1/28)
    for n in (12, 16), tight in (false, true)
        tight && n==12 && continue
        row, _ = C.moving_sphere(n, geometry; tight, viscous_operator=:quadratic)
        CSV.write(path, [(; kind, row...)]; append=isfile(path))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        error("usage: curved_discretization.jl new_output.csv pressure|ellipse|sphere|analytic|sampled|swirl|sphere_joint")
    path, phase = ARGS
    if phase == "pressure"
        CurvedWallDiscretization.pressure_campaign(path)
    elseif phase in ("ellipse", "sphere")
        CurvedWallDiscretization.viscosity_campaign(path, Symbol(phase))
    elseif phase in ("analytic", "sampled")
        CurvedWallDiscretization.moving_campaign(path, Symbol(phase))
    elseif phase == "swirl"
        CurvedWallDiscretization.swirl_campaign(path)
    elseif phase == "sphere_joint"
        CurvedWallDiscretization.sphere_joint_campaign(path)
    else
        error("unknown phase: $phase")
    end
end
