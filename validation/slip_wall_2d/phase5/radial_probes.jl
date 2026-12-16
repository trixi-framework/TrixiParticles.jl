# Separate the initial radial pressure-gradient error from viscous shear.
include("run.jl")
using TrixiParticles, CSV
using LinearAlgebra: dot, norm
const P5 = SlipWallPhase5
const TP = TrixiParticles

function pressure_probe(n, kind, swirl)
    ode, geometry, _, velocity, _ = P5.shell_setup(n, kind, swirl)
    semi = ode.p.semi
    f = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    GC.@preserve v begin
        vf = TP.wrap_v(v, f, semi)
        vf[1:2, :] .= 0.0
    end
    # This evaluates pressure with a motionless velocity field and omits the
    # azimuthal source term used to maintain the annular manufactured solution.
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    TP.system_interaction!(dv, v, u, semi)
    x = [SVector{2}(z) for z in eachcol(f.initial_condition.coordinates)]
    r = norm.(x)
    radial = x ./ r
    ref = -sum.(abs2, velocity.(x)) ./ r
    actual = GC.@preserve dv begin
        df = TP.wrap_v(dv, f, semi)
        [SVector(df[1, a], df[2, a]) for a in eachindex(x)]
    end
    measured = dot.(actual, radial)
    band = [wall_state(geometry, z).distance < TP.compact_support(f, f) for z in x]
    return [(; n, kind, swirl, region,
             radial=P5.rel(measured[mask], ref[mask], f.mass[mask]),
             tangent=P5.rms(norm.(actual[mask] .- measured[mask] .* radial[mask]),
                            f.mass[mask]) /
                     P5.rms(ref[mask], f.mass[mask]),
             fluid_force=norm(sum(f.mass .* actual)))
            for (region, mask) in ((:wall, band), (:core, .!band))]
end

length(ARGS)==1 || error("usage: radial_probes.jl output.csv")
ispath(only(ARGS)) && error("use a fresh path")
rows = NamedTuple[]
for swirl in (false, true), n in (swirl ? (24, 32, 48) : (16, 24, 32)),
    kind in (swirl ? (:ordinary, :geometry) : (:ordinary, :geometry, :sampled))
    append!(rows, pressure_probe(n, kind, swirl))
end
CSV.write(only(ARGS), rows)
