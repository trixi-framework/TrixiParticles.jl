# Signed work on the transverse (y) velocity for the source-free, single-fluid
# periodic shear wave. No boundary, external, surface or body forces are present.
function shear_wave_work_state!(ay, dv, state, semi, t; verify=false)
    TP = TrixiParticles
    system = only(semi.systems)
    v_ode, u_ode = state.x
    TP.update_systems_and_nhs(v_ode, u_ode, semi, t)
    GC.@preserve v_ode u_ode begin
        v = TP.wrap_v(v_ode, system, semi)
        u = TP.wrap_u(u_ode, system, semi)
        coords = TP.current_coordinates(u, system)
        corr = TP.system_correction(system)
        mode = TP.zero_distance_gradient_mode(system, system)
        threshold = TP.almostzero(TP.initial_smoothing_length(system))
        shift = TP.shifting_technique(system)
        c = TP.system_sound_speed(system)
        m = system.mass
        fill!(ay, zero(eltype(ay)))
        TP.foreach_point_neighbor(system, system, coords, coords, semi) do a, b, d, r
            TP.skip_zero_distance(mode, r, threshold) && return
            grad = TP.local_smoothing_kernel_grad_unsafe(mode, system, d, r, a, threshold)
            va = TP.current_velocity(v, system, a)
            vb = TP.current_velocity(v, system, b)
            ra, rb = TP.current_density(v, system, a), TP.current_density(v, system, b)
            offset = TP.pair_pressure_offset(system, system, a, b)
            pa,
            pb = TP.current_pressure(v, system, a) - offset,
                 TP.current_pressure(v, system, b) - offset
            visc_factor, pressure_factor,
            _ = TP.interaction_force_correction(system, ra, rb)
            p = TP.pressure_acceleration(system, system, a, b, m[a], m[b], pa, pb,
                                         ra, rb, d, r, grad, corr) * pressure_factor
            visc = TP.add_dv_viscosity(zero(va), system, system, v, v, a, b, d, r, c,
                                       m[a], m[b], ra, rb, va, vb, grad, visc_factor)
            s = TP.add_dv_shifting(zero(va), shift, system, system, v, v, a, b,
                                   m[a], m[b], ra, rb, va, vb, d, r, grad, corr)
            ay[a] += SVector(p[2], visc[2], s[2])
        end
        if verify
            # Independent total from the production interaction, on identical caches.
            fill!(dv, 0)
            TP.system_interaction!(dv, v_ode, u_ode, semi)
            production = view(TP.wrap_v(dv, system, semi), 2, :)
            @assert maximum(a -> abs(sum(ay[a]) - production[a]), eachindex(m)) <=
                    2e-12 * max(1.0, maximum(norm, ay))
        end
        ky = 0.0
        power = acceleration2 = zero(eltype(ay))
        for a in eachindex(m)
            vy = v[2, a]
            ky += m[a] * vy^2 / 2
            power += (m[a] * vy) * ay[a]
            acceleration2 += m[a] * (ay[a] .* ay[a])
        end
        return (; time=t, ky, pressure_power=power[1], viscous_power=power[2],
                shift_power=power[3], pressure_ay=sqrt(acceleration2[1] / sum(m)),
                viscous_ay=sqrt(acceleration2[2] / sum(m)),
                shift_ay=sqrt(acceleration2[3] / sum(m)))
    end
end

# Cumulative integral (componentwise). Use quadratic interpolation over pairs
# of accepted steps; at an unpaired endpoint use the trapezoid on the last step.
function shear_wave_integrals(t, y; quadratic=true)
    result = fill(zero(eltype(y)), length(t))
    for i in 2:length(t)
        h = t[i] - t[i - 1]
        result[i] = result[i-1] + (h / 2) * (y[i] + y[i-1])
        if quadratic && isodd(i)
            k = t[i-1] - t[i-2]
            # Difference between the piecewise trapezoids and the interpolating
            # quadratic. No equal-step assumption, including short tstop steps.
            curvature = ((y[i] - y[i-1]) / h - (y[i-1] - y[i-2]) / k) / (h + k)
            result[i] -= ((h^3 + k^3) / 6) * curvature
        end
    end
    return result
end

function shear_wave_work_run(ic, method, nu, c, stop, intervals, step_factor)
    prob = shear_wave_problem(ic, method, nu, c, stop)
    _,
    options = shear_wave_options(ic.particle_spacing, nu, c, stop, intervals, step_factor)
    integrator = init(prob, RDPK3SpFSAL49(); options..., save_start=false, save_end=true)
    # Keep diagnostic neighbor searches and pressure/shift caches private: the
    # audit must not affect the evolution, including FSAL reuse after a stage.
    semi = deepcopy(prob.p.semi)
    ay = fill(zero(SVector{3, Float64}), length(ic.mass))
    dv = similar(prob.u0.x[1])
    history = [shear_wave_work_state!(ay, dv, integrator.u, semi, 0.0; verify=true)]
    while integrator.t < stop
        step!(integrator)
        integrator.t > last(history).time || error("Shear-wave integrator did not advance")
        verify = length(history) % 100 == 0 || integrator.t == stop
        push!(history,
              shear_wave_work_state!(ay, dv, integrator.u, semi, integrator.t; verify))
    end
    @assert last(history).time == stop && length(history) == integrator.stats.naccept + 1
    return history
end

function shear_wave_work_summary(history)
    t = [r.time for r in history]
    ky = [r.ky - first(history).ky for r in history]
    power = [SVector(r.pressure_power, r.viscous_power, r.shift_power) for r in history]
    work = shear_wave_integrals(t, power)
    trap = shear_wave_integrals(t, power; quadratic=false)
    peak = maximum(ky)
    P, V, S = last(work)
    # Normalize closure by peak transverse energy, not by the net work alone:
    # final K_y can be small even after substantial exchange between terms.
    return (; steps=length(t)-1, final_ky=last(ky), peak_ky=peak,
            pressure_work=P, viscous_work=V, shift_work=S,
            closure=(last(ky) - P - V - S) / peak,
            max_closure=maximum(abs, ky .- sum.(work)) / peak,
            trap_closure=(last(ky) - sum(last(trap))) / peak,
            quadrature_spread=maximum(abs, last(work) - last(trap)) / peak)
end
