# Frozen manufactured checks of the operators on the production particle clouds.
include("run.jl")
using TrixiParticles, CSV
using LinearAlgebra: dot

const P4 = SlipWallPhase4
const TP = TrixiParticles
const V = P4.V

function rhs!(ode, velocity)
    semi = ode.p.semi
    fluid = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    GC.@preserve v dv begin
        vf = TP.wrap_v(v, fluid, semi)
        for (i, x) in enumerate(eachcol(fluid.initial_condition.coordinates))
            vf[1:2, i] .= velocity(x)
        end
        TP.kick!(dv, v, u, ode.p, 0.0)
        return Array(TP.wrap_v(dv, fluid, semi))
    end
end

function manufactured(k)
    wall = k.geometry === :wall
    sim = (; k.geometry, h_over_dx=k.ratio, wall_gradient=:none,
           reflect_continuity=wall, reflect_edac=wall && k.solver === :edac,
           shifting=false)
    args = (k.n, k.solver, :continuity, :gradient, P4.NU, k.c, k.end_time)
    ode = V.problem(args...; sim..., constant_pressure=0.0, alpha=0.0, delta=0.0,
                    reflect_viscosity=wall)
    f = first(ode.p.semi.systems)
    coords = f.initial_condition.coordinates
    x = eachcol(coords)
    masks = V.region_masks(V.distance_to_wall.(coords[2, :]), f)
    compression(z) = SVector(sinpi(2z[1]), 0.5sinpi(2z[2]))
    vortex(z) = V.velocity(z, 0.0, P4.NU)
    manufactured_rate = [-2pi*(cospi(2z[1]) + 0.5cospi(2z[2])) for z in x]
    rho_rate = rhs!(ode, compression)[end, :]
    vort = rhs!(ode, vortex)
    v_ref = (-8pi^2 * P4.NU) .* vortex.(x)
    acceleration = [SVector(vort[1, i], vort[2, i]) for i in eachindex(x)]

    diffusion = V.problem(args...; sim..., alpha=k.alpha, delta=k.delta, frozen=true)
    df = first(diffusion.p.semi.systems)
    dp = rhs!(diffusion, _ -> SVector(0.0, 0.0))
    pressure_ref = V.pressure_force.(x)
    pressure_discrete = [SVector(dp[1, i], dp[2, i]) for i in eachindex(x)]
    scalar_ref = [-16pi^2*k.diffusion*V.pressure(z, 0.0, P4.NU) /
                  (k.solver === :edac ? 1 : k.c^2) for z in x]
    # Pressure and density diffusion occupy row 3 in their respective solvers.
    for (region, mask) in pairs(masks)
        rel(a, b) = V.relative_l2(abs2.(a-b), abs2.(b), f.mass, mask)
        relvec(a, b) = V.relative_l2(sum.(abs2, a-b), sum.(abs2, b), f.mass, mask)
        vol = f.mass[mask]
        div_rms = sqrt(dot(vol, abs2.(vort[end, mask]))/sum(vol))
        eos_ref = pressure_ref ./ df.initial_condition.density
        yield = (; k.n, k.solver, k.geometry, k.variant, k.c, k.h, k.ratio, k.seed, region,
                 compression=rel(rho_rate, manufactured_rate), divergence_rms=div_rms,
                 viscosity=relvec(acceleration, v_ref),
                 diffusion=rel(dp[3, :], scalar_ref),
                 force=relvec(pressure_discrete, pressure_ref),
                 force_eos=relvec(pressure_discrete, eos_ref))
        any(z -> z isa AbstractFloat && !isfinite(z), yield) && error("nonfinite probe")
        push!(RESULTS, yield)
    end
end

const RESULTS = NamedTuple[]
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: probes.jl fresh_output.csv")
    ispath(only(ARGS)) && error("use a new path")
    for n in (32, 64, 128, 256), solver in P4.SOLVERS, geom in P4.GEOMETRIES,
        variant in (:fixed, :matched, :growing)
        variant === :matched && n == 32 && continue
        manufactured(P4.settings(n, solver, geom, variant))
    end
    for n in (64, 128), solver in P4.SOLVERS, seed in (1234, 5678, 9012),
        variant in (:fixed, :growing)
        manufactured(P4.settings(n, solver, :wall, variant; seed))
    end
    CSV.write(only(ARGS), RESULTS)
end
