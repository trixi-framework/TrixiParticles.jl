module PlateCorrections

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using LinearAlgebra: norm, dot
using Statistics: mean

const TP = TrixiParticles

# Compare the forces actually assembled in the two directions (not a pair force
# and its negative). Include clamped particles, whose reactions are not ODE rows.
function interface_load(vf, uf, vs, us, fluid, plate, semi)
    df = zeros(eltype(vf), TP.v_nvariables(fluid), nparticles(fluid))
    ds = zeros(eltype(vs), TP.v_nvariables(plate), nparticles(plate))
    TP.interact!(df, vf, uf, vs, us, fluid, plate, semi)
    TP.interact!(ds, vs, us, vf, uf, plate, fluid, semi;
                 eachparticle=TP.eachparticle(plate))
    fluid_force = view(df, 1:2, :) * fluid.mass
    plate_force = view(ds, 1:2, :) * plate.mass
    scale = norm(fluid_force) + norm(plate_force)
    scale > 0 || error("zero load at the fluid–plate interface")
    clamps = (plate.n_integrated_particles + 1):nparticles(plate)
    clamp_load = -dot(view(ds, 2, clamps), view(plate.mass, clamps))
    return (; plate_load=(-plate_force[2]), clamp_load,
            residual=norm(fluid_force + plate_force) / scale)
end

function measure(v, u, semi, t, height, gravity, density, sensor)
    fluid = only(filter(s -> s isa TP.AbstractFluidSystem, semi.systems))
    plate = only(filter(s -> s isa TotalLagrangianSPHSystem, semi.systems))
    TP.update_systems_and_nhs(v, u, semi, t)
    GC.@preserve v u begin
        vf, uf = TP.wrap_v(v, fluid, semi), TP.wrap_u(u, fluid, semi)
        vs, us = TP.wrap_v(v, plate, semi), TP.wrap_u(u, plate, semi)
        load = interface_load(vf, uf, vs, us, fluid, plate, semi)
        y = view(TP.current_coordinates(uf, fluid), 2, :)
        depth = max.(height .- y, 0.0)
        if fluid isa WeaklyCompressibleSPHSystem
            eos = fluid.state_equation
            # Integrate dp/d(depth) = ρ(p)g for the example's Cole EOS (exponent 7).
            log_ratio = log1p.((eos.exponent-1) * gravity .* depth / eos.sound_speed^2) /
                        (eos.exponent-1)
            rho_ref = density .* exp.(log_ratio)
            p_ref = (density * eos.sound_speed^2 / eos.exponent) .*
                    expm1.(eos.exponent .* log_ratio)
        else
            rho_ref = fill(density, length(y))
            p_ref = density * gravity .* depth
        end
        rho = TP.current_density(vf, fluid)
        p = TP.current_pressure(vf, fluid)
        deflection = TP.current_coords(us, plate, sensor)[2] -
                     plate.initial_coordinates[2, sensor]
        eos_error = if fluid isa WeaklyCompressibleSPHSystem
            maximum(abs, p - fluid.state_equation.(rho)) / (density*gravity*height)
        else
            missing
        end
        minimum(rho) > 0 || error("nonpositive fluid density at t=$t")
        return (; t, deflection, mean_density=mean(rho), mean_pressure=mean(p), eos_error,
                density_error=norm(rho-rho_ref)/norm(rho_ref),
                pressure_error=norm(p-p_ref)/norm(p_ref), load...)
    end
end

function run_case(fluid, plate, wall, nhs, split; reversed, height, gravity,
                  density, plate_size, dt_sample, t_end, analytical)
    systems = reversed ? (fluid, plate, wall) : (plate, fluid, wall)
    semi = Semidiscretization(systems...; neighborhood_search=nhs,
                              parallelization_backend=SerialBackend())
    ode = semidiscretize(semi, (0.0, t_end); reset_threads=false)
    semi = ode.p.semi
    plate = only(filter(s -> s isa TotalLagrangianSPHSystem, semi.systems))
    # Identify the same material point after system or particle ordering changes.
    center = SVector(plate_size[1]/2, -plate_size[2]/2)
    sensor = argmin(a -> norm(TP.current_coords(plate, a) - center),
                    TP.each_integrated_particle(plate))
    times = collect(0.0:dt_sample:t_end)
    isapprox(last(times), t_end) || push!(times, t_end)
    times[end] = t_end
    # A common fluid time grid also makes the reversed-order control meaningful.
    dt_cap = TP.initial_smoothing_length(fluid)/(4TP.system_sound_speed(fluid))
    dt = dt_sample/ceil(Int, dt_sample/dt_cap)
    sol = solve(ode, RDPK3SpFSAL49(); adaptive=false, dt, callback=split,
                tstops=times, saveat=times, save_everystep=false)
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete plate solve: $(sol.retcode)")
    history = [measure(state.x..., semi, t, height, gravity, density, sensor)
               for (state, t) in zip(sol.u, sol.t)]
    # Compare like time windows even for runs longer than the reference protocol.
    late = filter(r -> 0.25 <= r.t <= 0.30, history)
    late_error = if length(late) >= 2 && first(late).t ≈ 0.25 && last(late).t ≈ 0.30
        abs(mean(r.deflection for r in late)/analytical - 1)
    else
        missing
    end
    eos_error = ismissing(first(history).eos_error) ? missing :
                maximum(r -> r.eos_error, history)
    all(r -> all(isfinite,
                 (r.deflection, r.pressure_error, r.density_error, r.plate_load,
                  r.clamp_load, r.residual)), history) ||
        error("nonfinite plate history")
    nominal_load = density * gravity * height * plate_size[1]
    summary = (; max_residual=maximum(r -> r.residual, history),
               final_pressure_error=last(history).pressure_error,
               final_density_error=last(history).density_error,
               final_deflection=last(history).deflection, late_deflection_error=late_error,
               eos_error, initial_load_ratio=(first(history).plate_load / nominal_load))
    return summary, history
end

function compare_order(forward, reverse, analytical, pressure_scale, density)
    getproperty.(forward, :t) == getproperty.(reverse, :t) ||
        error("unmatched time samples")
    difference(field) = maximum(abs(getproperty(a, field) - getproperty(b, field))
                                for (a, b) in zip(forward, reverse))
    return (; order_deflection=difference(:deflection) / abs(analytical),
            order_pressure=difference(:mean_pressure) / pressure_scale,
            order_density=difference(:mean_density) / density)
end

end # module PlateCorrections
