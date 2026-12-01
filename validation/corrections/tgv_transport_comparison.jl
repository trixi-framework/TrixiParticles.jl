using Statistics: quantile
include(joinpath(validation_dir(), "general", "shepard_transport.jl"))

function tgv_transport_audit(system, u, semi, t, nu, c)
    TP = TrixiParticles
    coords = TP.current_coordinates(u, system)
    shift = [TP.delta_v(system, a) for a in eachindex(system.mass)]
    diag = shepard_transport(coords, system.mass, shift, TP.system_smoothing_kernel(system),
                             TP.initial_smoothing_length(system),
                             TP.get_neighborhood_search(system, system, semi),
                             semi.parallelization_backend)
    # Target is the density of the analytical reference, sampled at x+s dt at
    # fixed time, not the divergence of s and not the force's corrected gradient.
    scale = pi * exp(-16pi^2 * nu * t) / c^2
    target = [scale * dot(shift[a], SVector(sinpi(4coords[1, a]), sinpi(4coords[2, a])))
              for a in eachindex(shift)]
    rms2(f) = dot(system.mass, f) / sum(system.mass)
    dx = TP.particle_spacing(system, 1)
    return (; transport_defect=sqrt(rms2(abs2.(diag.rate .- target))),
            transport_target=sqrt(rms2(abs2.(target))),
            shift_rms=sqrt(rms2(sum.(abs2, shift))),
            min_spacing_dx=minimum(diag.nearest) / dx,
            p01_spacing_dx=quantile(diag.nearest, 0.01) / dx,
            p01_stencil_shape=quantile(diag.shape, 0.01))
end

function tgv_transport_summary(history)
    times = [r.time for r in history]
    function time_rms(key)
        values = [abs2(getproperty(r, key)) for r in history]
        return sqrt(sum(diff(times) .* (values[1:(end - 1)] .+ values[2:end])) /
                    (2 * (last(times) - first(times))))
    end
    return (; rms_transport_defect=time_rms(:transport_defect),
            rms_transport_target=time_rms(:transport_target),
            rms_shift_speed=time_rms(:shift_rms),
            worst_min_spacing_dx=minimum(r -> r.min_spacing_dx, history),
            worst_p01_spacing_dx=minimum(r -> r.p01_spacing_dx, history),
            worst_p01_stencil_shape=minimum(r -> r.p01_stencil_shape, history))
end
