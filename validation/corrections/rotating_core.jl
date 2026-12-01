# Steady barotropic Euler vortex on the periodic unit square. In the core the
# period is one; the exterior is at rest. The cubic taper is C¹ at both joins.
function rotating_core_reference(x, c)
    displacement = x .- 0.5
    d = displacement - round.(displacement)
    r2 = dot(d, d)
    a2, b2 = (1 / 8)^2, (3 / 8)^2
    z = clamp((r2 - a2) / (b2 - a2), 0, 1)
    omega = 2pi * (1 - z)^2 * (1 + 2z)
    # c² log(ρ/ρ_center) = ∫₀ʳ r' Ω(r')² dr', with ρ_center = 1.
    integral = z - 2z^3 + z^4 + (9 / 5) * z^5 - 2z^6 + (4 / 7) * z^7
    log_density = (2pi)^2 / (2c^2) * (min(r2, a2) + (b2 - a2) * integral)
    density = exp(log_density)
    return (; velocity=omega * SVector(-d[2], d[1]), density,
            pressure=c^2 * expm1(log_density), density_gradient=density * (omega / c)^2 * d,
            core=r2 <= a2, ring=a2 < r2 < b2)
end

function rotating_core_state(system, v, u, semi, dx, c)
    TP = TrixiParticles
    coords = TP.current_coordinates(u, system)
    mass = system.mass
    s = [TP.delta_v(system, a) for a in eachindex(mass)]
    geom = shepard_transport(coords, mass, s, TP.system_smoothing_kernel(system),
                             TP.initial_smoothing_length(system),
                             TP.get_neighborhood_search(system, system, semi),
                             semi.parallelization_backend)
    e2 = ref2 = kinetic = dr2 = 0.0
    core_e2 = core_ref2 = core_s2 = core_mass = 0.0
    ring_e2 = ring_ref2 = ring_s2 = ring_mass = 0.0
    ring_spacing = Float64[]
    for a in eachindex(mass)
        exact = rotating_core_reference(TP.current_coords(u, system, a), c)
        vel = TP.current_velocity(v, system, a)
        err = mass[a] * sum(abs2, vel - exact.velocity)
        ref = mass[a] * sum(abs2, exact.velocity)
        e2 += err
        ref2 += ref
        kinetic += mass[a] * dot(vel, vel) / 2
        dr2 += mass[a] * (geom.rate[a] - dot(s[a], exact.density_gradient))^2
        if exact.core
            core_mass += mass[a]
            core_s2 += mass[a] * dot(s[a], s[a])
            core_e2 += err
            core_ref2 += ref
        elseif exact.ring
            ring_mass += mass[a]
            ring_s2 += mass[a] * dot(s[a], s[a])
            ring_e2 += err
            ring_ref2 += ref
            push!(ring_spacing, geom.nearest[a] / dx)
        end
    end
    return (; velocity_error=sqrt(e2 / ref2), kinetic_energy=kinetic,
            transport_defect=sqrt(dr2 / sum(mass)),
            core_velocity_error=sqrt(core_e2 / core_ref2),
            ring_velocity_error=sqrt(ring_e2 / ring_ref2),
            core_shift=sqrt(core_s2 / core_mass), ring_shift=sqrt(ring_s2 / ring_mass),
            ring_spacing_p01=quantile(ring_spacing, 0.01),
            min_spacing=minimum(geom.nearest) / dx)
end

function rotating_core_summary(history)
    times = [r.time for r in history]
    function time_rms(key)
        y = [abs2(getproperty(r, key)) for r in history]
        return sqrt(dot(diff(times), y[1:(end - 1)] .+ y[2:end]) /
                    (2 * (last(times) - first(times))))
    end
    E0 = first(history).kinetic_energy
    return (; velocity_rms=time_rms(:velocity_error),
            final_error=last(history).velocity_error,
            core_velocity_rms=time_rms(:core_velocity_error),
            ring_velocity_rms=time_rms(:ring_velocity_error),
            core_shift_rms=time_rms(:core_shift), ring_shift_rms=time_rms(:ring_shift),
            transport_rms=time_rms(:transport_defect),
            peak_energy_error=maximum(r -> abs(r.kinetic_energy / E0 - 1), history),
            worst_ring_spacing_p01=minimum(r -> r.ring_spacing_p01, history),
            worst_min_spacing=minimum(r -> r.min_spacing, history))
end
