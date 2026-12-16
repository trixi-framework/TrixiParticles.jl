module SlipWallExtrapolation

using TrixiParticles, CSV
using LinearAlgebra: dot, norm
using Statistics: mean
include("run.jl")
const P3 = SlipWallPhase3
const TP = TrixiParticles
const V = P3.V
const S = P3.S
const PRESSURE = (:adami, :affine, :marrone)
const DENSITY = (:fixed_sum, :reflected_sum, :continuity)
include("marrone_pressure.jl")

function problem(n, method, density; t_end=0.1, kwargs...)
    method in PRESSURE && density in DENSITY ||
        throw(ArgumentError("unknown comparison case"))
    return V.problem(n, :wcsph, density === :continuity ? :continuity : :summation,
                     :gradient, 0.01, 10.0, t_end; wall_gradient=:none,
                     reflect_viscosity=true, reflect_continuity=density === :continuity,
                     reflect_summation=density === :reflected_sum,
                     pressure_order=method === :affine ? 1 : 0,
                     prepare_wall_model=method === :marrone ? prepare_marrone : nothing,
                     kwargs...)
end

function prepare(ode)
    v, u = ode.u0.x
    TP.update_systems_and_nhs(v, u, ode.p.semi, 0.0)
    return ode.p.semi.systems
end

function reconstruct!(ode, p, rho)
    semi = ode.p.semi
    f, w = semi.systems
    v, u = ode.u0.x
    GC.@preserve v u begin
        vf = TP.wrap_v(v, f, semi)
        copyto!(f.pressure, p)
        density = TP.current_density(vf, f)
        for i in eachindex(rho)
            density[i] = rho[i]
        end
        vw, uw = TP.wrap_v(v, w, semi), TP.wrap_u(u, w, semi)
        TP.update_boundary_interpolation!(w, vw, uw, v, u, semi, 0.0)
        TP.foreach_system_wrapped(semi, v, u) do system, vs, us
            TP.update_gradient_correction!(system, vs, us, v, u, semi, 0.0)
        end
    end
end

function frozen(n, density)
    baseline = problem(n, :adami, density; frozen=true)
    fluid, _ = prepare(baseline)
    p = copy(fluid.pressure)
    v = baseline.u0.x[1]
    rho = GC.@preserve v begin
        vf = TP.wrap_v(v, fluid, baseline.p.semi)
        [TP.current_density(vf, fluid, i) for i in eachindex(p)]
    end
    exact = [V.pressure(x, 0.0, 0.01) for x in eachcol(fluid.initial_condition.coordinates)]
    force_ref = V.pressure_force.(eachcol(fluid.initial_condition.coordinates))
    d = V.distance_to_wall.(fluid.initial_condition.coordinates[2, :])
    masks = V.region_masks(d, fluid)
    layer_rows, force_rows = NamedTuple[], NamedTuple[]
    for method in PRESSURE
        ode = problem(n, method, density; frozen=true)
        f, wall = prepare(ode)
        model = wall.boundary_model
        v, u = ode.u0.x
        dv = zero(v)
        wall_exact = [V.pressure(x, 0.0, 0.01) for x in eachcol(wall.coordinates)]
        layers = floor.(Int, n .* abs.(V.distance_to_wall.(wall.coordinates[2, :]))) .+ 1
        for input in (:native, :shared_eos, :exact)
            if input !== :native
                reconstruct!(ode, input === :exact ? exact : p, rho)
            end
            all(z -> isfinite(z) && z > 0, model.cache.density) ||
                error("invalid wall density at $n/$density/$method/$input: $(extrema(model.cache.density))")
            all(isfinite, model.pressure) || error("invalid wall pressure")
            err = model.pressure - wall_exact
            support = model.cache.volume .> eps()
            affine = method === :marrone ? model.cache.ghosts.affine :
                     get(model.cache, :pressure_affine_used, nothing)
            for layer in sort(unique(layers))
                mask = layers .== layer
                push!(layer_rows,
                      (; n, density, method, input, layer, count=count(mask),
                       pressure_rms=sqrt(mean(abs2, err[mask])),
                       pressure_max=maximum(abs, err[mask]),
                       unsupported=count(mask .& .!support),
                       affine=isnothing(affine) ? missing : count(mask .& affine),
                       fallback=isnothing(affine) ? missing :
                                count(mask .& support .& .!affine)))
            end
            fill!(dv, 0)
            TP.system_interaction!(dv, v, u, ode.p.semi)
            a = S.accelerations(dv, f, ode.p.semi)
            for (region, mask) in pairs(masks)
                push!(force_rows,
                      (; n, density, method, input, region,
                       force=S.rel_error(a, force_ref, f.mass, mask)))
            end
        end
    end
    return layer_rows, force_rows
end

function run(path, phase, densities, grids)
    ispath(path) && error("use a new path: $path")
    force_path = replace(path, r"\.csv$" => "_force.csv")
    phase === :frozen && (force_path == path || ispath(force_path)) &&
        error("use a new .csv path")
    for density in densities, n in grids
        if phase === :frozen
            layers, force = frozen(n, density)
            CSV.write(path, layers; append=isfile(path))
            CSV.write(force_path, force; append=isfile(force_path))
        else
            phase in (:moving, :tight, :stress) || error("unknown phase: $phase")
            setup(n, method; kwargs...) = problem(n, method, density; kwargs...)
            for method in PRESSURE
                @info "Phase 3 extrapolation" phase density method n
                row = P3.moving(n, method; setup, tight=phase === :tight,
                                seed=phase === :stress ? 1234 : nothing,
                                t_end=phase === :stress ? 0.3 : 0.1)
                CSV.write(path, [(; density, row...)]; append=isfile(path))
            end
        end
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 4 ||
        error("usage: compare_extrapolation.jl path.csv phase density|all N [N ...]")
    densities = ARGS[3] == "all" ? SlipWallExtrapolation.DENSITY : (Symbol(ARGS[3]),)
    SlipWallExtrapolation.run(ARGS[1], Symbol(ARGS[2]), densities, parse.(Int, ARGS[4:end]))
end
