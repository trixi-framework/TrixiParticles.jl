# Export current particle positions and physical state from the validation cases.
# No VTK dependency, and no interpolation of the fields before writing the CSVs.
module AccuracySnapshots

using TrixiParticles, CSV
using LinearAlgebra: dot, norm, transpose
using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49

include("../phase6/run.jl")
include("../phase3/compare_extrapolation.jl")
include("../phase4/run.jl")
include("../phase5/mesh_curvature.jl")

const P6 = SlipWallPhase6
const P5 = P6.P5
const P4 = SlipWallPhase4
const E = SlipWallExtrapolation
const M = SlipWallMeshCurvature
const TP = TrixiParticles
const V = P5.V

function capture(out, id, n, sol; frame=identity, slice=nothing, gauge=true)
    t = last(sol.t)
    v, u = last(sol.u).x
    semi = sol.prob.p.semi
    TP.update_systems_and_nhs(v, u, semi, t)
    rows = NamedTuple[]
    GC.@preserve v u begin
        for system in semi.systems
            coords = TP.current_coordinates(TP.wrap_u(u, system, semi), system)
            if system isa TP.AbstractFluidSystem
                vf = TP.wrap_v(v, system, semi)
                p = [TP.current_pressure(vf, system, i) for i in axes(coords, 2)]
                gauge && (p .-= dot(system.mass, p) / sum(system.mass))
                for i in axes(coords, 2)
                    x = frame(SVector{ndims(system)}(view(coords, :, i)))
                    isnothing(slice) || abs(x[3] - slice) < 0.5/n || continue
                    w = frame(TP.current_velocity(vf, system, i))
                    rho = TP.current_density(vf, system, i)
                    push!(rows,
                          (; role=:fluid, x=x[1], y=x[2], ux=w[1], uy=w[2],
                           speed=norm(w), pressure=p[i], rho, displacement=missing))
                end
            elseif system isa Union{TotalLagrangianSPHSystem, RigidBodySystem}
                for i in axes(coords, 2)
                    displ = norm(view(coords, :, i) -
                                 view(system.initial_condition.coordinates, :, i))
                    push!(rows,
                          (; role=:solid, x=coords[1, i], y=coords[2, i], ux=missing,
                           uy=missing, speed=missing, pressure=missing, rho=missing,
                           displacement=displ))
                end
            end
        end
    end
    isempty(rows) && error("empty snapshot $id")
    all(r -> all(z -> ismissing(z) || z isa Symbol || isfinite(z), r), rows) ||
        error("nonfinite snapshot $id")
    CSV.write(joinpath(out, "$id.csv"), [(; n, t, row...) for row in rows])
end

function save_flow(out, id, n, ode, end_time; viscosity=0.01, c=10.0, samples=11, kwargs...)
    @info "Exporting flow field" id n end_time
    times = range(0.0, end_time; length=samples)
    sol = V.integrate(ode, viscosity, c, times)
    TP.SciMLBase.successful_retcode(sol) && sol.t ≈ times ||
        error("incomplete snapshot: $id")
    capture(out, id, n, sol; kwargs...)
end

function export_group(out, group)
    mkpath(out)
    if group in (:edac, :wcsph)
        n = 64
        for density in (:continuity, :summation), gradient in (:none, :gradient)
            id = "vortex_$(group)_$(density)_$(gradient)"
            ode = V.problem(n, group, density, gradient, 0.01, 10.0, 0.1)
            save_flow(out, id, n, ode, 0.1)
        end
        for (c, variant) in ((10, :fixed), (20, :matched_shift))
            for geom in (:wall, :periodic)
                k = P4.settings(n, group, geom, variant)
                save_flow(out, "mach_$(group)_$(geom)_$c", n, P4.problem(k), 0.1;
                          c=Float64(c))
            end
        end
    elseif group === :reconstruction
        n = 64
        for (method, density) in
            ((:adami, :fixed_sum), (:affine, :fixed_sum), (:marrone, :fixed_sum),
             (:adami, :reflected_sum), (:affine, :reflected_sum),
             (:marrone, :reflected_sum),
             (:adami, :continuity))
            save_flow(out, "recon_$(density)_$method", n, E.problem(n, method, density),
                      0.1)
        end
        save_flow(out, "recon_dynamic", n, E.P3.problem(n, :dynamic), 0.1)
    elseif group === :geometry
        for (n, dim) in ((48, 2), (16, 3)), kind in (:planar, :rotated)
            ode, Q, _, _, end_time = P5.vortex_setup(n, :edac, kind, dim, 10.0)
            # Keep the 2D oblique geometry in global coordinates. Show a
            # central spanwise cross-section in local coordinates for 3D.
            save_flow(out, "geometry_$(dim)_$kind", n, ode, end_time;
                      frame=dim==2 ? identity : x->transpose(Q)*x,
                      slice=dim==3 ? 2.0 : nothing)
        end
        for (case, n) in ((:disk, 32), (:swirl, 32)),
            (kind, corrected) in
            ((:ordinary, false), (:geometry, false), (:geometry, true))

            ode, _, _, _,
            _ = P5.shell_setup(n, kind, case===:swirl; curvature_pressure=corrected)
            save_flow(out, "$(case)_$(kind)_$corrected", n, ode, 0.1)
        end
    elseif group === :mesh
        n = 48
        for (name, geom) in ((:analytic, M.E.AnalyticEllipse()),
             (:raw, M.E.sample_wall(192, 1/128; smooth_normals=false)),
             (:smooth, M.E.sample_wall(192, 1/128; smooth_normals=true)))
            save_flow(out, "ellipse_$name", n, M.E.setup(n, geom), 0.1)
        end
        n = 16
        analytic = RadialShell((0.0, 0.0, 0.0), 1.0)
        sampled = M.sampled_sphere(16, 1/28)
        for (name, g, op) in
            ((:ordinary, nothing, :adami), (:analytic, analytic, :quadratic),
             (:sampled, sampled, :quadratic))
            ode = M.sphere_problem(n, g; moving=true, viscous_operator=op)
            save_flow(out, "sphere_$name", n, ode, 0.05; slice=0.018)
        end
    elseif group === :acoustics
        n = 64
        # A non-nodal phase has both a pressure field and a velocity field.
        for solver in (:edac, :wcsph), motion in (false, true),
            kind in (:ordinary, :geometry)
            t = motion ? 0.375 : 0.575
            ode, _, _, _, c = P5.wave_setup(n, solver, kind, motion; end_time=t)
            save_flow(out, "$(motion ? "cavity" : "acoustic")_$(solver)_$kind", n, ode, t;
                      c, samples=121)
        end
    elseif group === :loads
        for kind in (:adami, :image, :image_pressure, :zero)
            save_flow(out, "couette_$kind", 48, P6.couette_setup(48, kind), 0.1)
        end
        for kind in (:adami, :image, :zero)
            P6.stokes(32, :edac, kind; capture=sol->capture(out, "stokes_$kind", 32, sol))
        end
        P6.rigid_case(32; capture=sol->capture(out, "rigid", 32, sol; gauge=false))
        P6.rigid_case(64; capture=sol->capture(out, "rigid_fine", 64, sol; gauge=false))
    elseif group === :rigid_fine
        P6.rigid_case(64; capture=sol->capture(out, "rigid_fine", 64, sol; gauge=false))
    else
        throw(ArgumentError("unknown group $group"))
    end
end

end # module SlipWallSnapshots

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        error("usage: snapshots.jl output_directory edac|wcsph|reconstruction|geometry|mesh|acoustics|loads|rigid_fine")
    AccuracySnapshots.export_group(ARGS[1], Symbol(ARGS[2]))
end
