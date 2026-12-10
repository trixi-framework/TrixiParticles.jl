# Speed controls for the fixed-h periodic WCSPH summation-density experiments.
struct LocalSun{S, C} <: StudySun
    sun   :: S
    scale :: C
end

function local_sun(coefficient, sound_speed)
    # Assemble the standard Sun direction at unit speed (v_factor * c = 1).
    sun = TP.ConsistentShiftingSun2019(sound_speed_factor=inv(sound_speed))
    coefficient === :auto && return LocalSun(sun, Val(:separation))
    coefficient isa Real && isfinite(coefficient) && coefficient > 0 ||
        throw(ArgumentError("local Sun coefficient must be :auto or a finite positive number"))
    return LocalSun(sun, coefficient)
end

function TP.update_shifting!(system, shifting::LocalSun, v, u, v_ode, u_ode, semi)
    TP.update_shifting!(system, shifting.sun, v, u, v_ode, u_ode, semi)
    coords = TP.current_coordinates(u, system)
    search = TP.get_neighborhood_search(system, system, semi)
    backend = semi.parallelization_backend
    delta_v = system.cache.delta_v
    @threaded semi for a in TP.each_integrated_particle(system)
        speed = local_speed(shifting.scale, system, v, coords, search, backend, a)
        for i in 1:ndims(system)
            @inbounds delta_v[i, a] *= speed
        end
    end
    return system
end

@inline function local_speed(coefficient::Real, system, v, coords, search, backend, a)
    init = zero(TP.SMatrix{ndims(system), ndims(system), eltype(system)})
    v_a = @inbounds TP.current_velocity(v, system, a)
    gradient = TP.mapreduce_neighbor(+, coords, coords, search, backend, a;
                                     init) do particle,
                                              b, d, r
        iszero(r) && return init
        v_b = @inbounds TP.current_velocity(v, system, b)
        volume = @inbounds TP.hydrodynamic_mass(system, b) /
                           TP.current_density(v, system, b)
        grad = TP.smoothing_kernel_grad(system, d, r, particle)
        return volume * ((v_b - v_a) * grad')
    end
    strain_rate = sqrt(sum(abs2, gradient + transpose(gradient)) / 2)
    return coefficient * TP.particle_spacing(system, a) * strain_rate
end

@inline function local_speed(::Val{:separation}, system, v, coords, search, backend, a)
    init = zero(eltype(system))
    radius = TP.compact_support(TP.system_smoothing_kernel(system),
                                TP.smoothing_length(system, a))
    v_a = @inbounds TP.current_velocity(v, system, a)
    # A rigid motion leaves every pair distance unchanged, even on a distorted stencil.
    return TP.mapreduce_neighbor(max, coords, coords, search, backend, a;
                                 init) do _, b, d, r
        (iszero(r) || r >= radius) && return init
        v_b = @inbounds TP.current_velocity(v, system, b)
        return abs(dot(v_a - v_b, d / r))
    end
end
