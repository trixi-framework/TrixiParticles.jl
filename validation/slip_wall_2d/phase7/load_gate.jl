# Re-evaluate the known Phase 6 load and work diagnostics on the current solver.
include("../phase6/run.jl")
using .SlipWallPhase6: SlipWallPhase6 as P6
using CSV

function from_csv(table, predicate)
    return only(r
                for r in
                    CSV.File(joinpath(@__DIR__, "..", "phase6", "results", "$table.csv"))
                if predicate(r))
end

function load_gate(path)
    ispath(path) && error("use a new path: $path")
    rows = NamedTuple[]
    function check(case, measured, archived, fields)
        measured.clearance > 0 && measured.rejected == archived.rejected ||
            error("changed stability for $case")
        for field in fields
            m, a = getproperty(measured, field), getproperty(archived, field)
            push!(rows,
                  (; case, field, measured=m, archived=a,
                   passed=isapprox(m, a; rtol=1e-6, atol=1e-12)))
        end
    end

    row, _ = P6.couette(48, :image_pressure)
    ref = from_csv("couette", r -> r.n == 48 && r.kind == "image_pressure" && !r.tight)
    check(:couette48, row, ref,
          (:pair_inner, :pair_outer, :inner_error, :outer_error,
           :work, :velocity, :pressure, :clearance))

    row, _ = P6.stokes(64, :edac, :image)
    ref = from_csv("stokes",
                   r -> r.n == 64 && r.solver == "edac" && r.kind == "image" && !r.tight)
    check(:stokes64, row, ref, (:drag_ratio, :velocity, :momentum_error, :clearance))

    row, _ = P6.cavity_work(64, :edac, :geometry)
    ref = from_csv("cavity",
                   r -> r.n == 64 && r.solver == "edac" && r.kind == "geometry" && !r.tight)
    check(:cavity64, row, ref, (:work, :energy_change, :force_error, :clearance))

    row, _ = P6.rigid_case(64)
    ref = from_csv("rigid", r -> r.n == 64 && !r.tight)
    check(:rigid64, row, ref,
          (:closure, :torque_residual, :peak_body_torque, :body_work,
           :fluid_work, :body_energy_change, :initial_buoyancy_ratio, :clearance))
    CSV.write(path, rows)
    all(r -> r.passed, rows) || error("Phase 6 load/work regression; see $path")
    println("Matched $(length(rows)) Phase 6 load, work and flow measurements.")
end

length(ARGS) == 1 || error("usage: load_gate.jl fresh_output.csv")
load_gate(only(ARGS))
