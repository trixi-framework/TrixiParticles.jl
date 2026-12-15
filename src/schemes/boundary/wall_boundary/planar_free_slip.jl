"""
    PlanarFreeSlip(; axis, lower, upper)

Optional `free_slip` treatment for one [`WallBoundarySystem`](@ref) containing
both stationary faces of a channel, normal to coordinate `axis`. `lower` and
`upper` are the physical planes, not the coordinates of the first dummy layer.
Use a single WCSPH or EDAC fluid, Adami pressure extrapolation, `viscosity=nothing`
on the dummy model and `ViscosityAdami` on the fluid. The channel must be wider
than two kernel radii. Supply sufficient padding in the normal direction if using
a periodic search box. The fluid must remain between the planes.

Complete the fluid viscous stencil with images of the current fluid particles.
Only the normal component of the image velocity changes sign.
"""
struct PlanarFreeSlip{T}
    axis::Int
    lower::T
    upper::T

    function PlanarFreeSlip(; axis::Integer, lower::Real, upper::Real)
        lo, hi = promote(float(lower), float(upper))
        isfinite(lo) && isfinite(hi) && lo < hi ||
            throw(ArgumentError("invalid channel bounds"))
        axis > 0 || throw(ArgumentError("axis must be positive"))
        return new{typeof(lo)}(axis, lo, hi)
    end
end

function setup_free_slip(slip::PlanarFreeSlip, ic, model, motion, cache)
    isnothing(motion) &&
    model isa BoundaryModelDummyParticles{<:AdamiPressureExtrapolation} &&
    isnothing(model.viscosity) ||
        throw(ArgumentError("PlanarFreeSlip requires stationary Adami dummy walls without no-slip viscosity"))
    slip.axis <= ndims(model) || throw(ArgumentError("invalid free-slip axis"))
    ndims(ic) == ndims(model) ||
        throw(ArgumentError("incompatible wall and kernel dimensions"))
    T = eltype(model.pressure)
    planes = PlanarFreeSlip(axis=slip.axis, lower=T(slip.lower), upper=T(slip.upper))
    x = view(ic.coordinates, planes.axis, :)
    any(<=(planes.lower), x) && any(>=(planes.upper), x) &&
    all(z -> z <= planes.lower || z >= planes.upper, x) ||
        throw(ArgumentError("expected dummy particles outside both free-slip planes"))
    cache = (; cache..., free_slip=planes)
    return model, cache
end

function check_free_slip(wall, systems)
    fluid = findfirst(s -> s isa
                           Union{WeaklyCompressibleSPHSystem, EntropicallyDampedSPHSystem},
                      systems)
    length(systems) == 2 && !isnothing(fluid) ||
        throw(ArgumentError("PlanarFreeSlip requires a single WCSPH or EDAC fluid and one wall system"))
    f = systems[fluid]
    slip = wall.cache.free_slip
    ndims(f) == ndims(wall) ||
        throw(ArgumentError("incompatible fluid and wall dimensions"))
    isnothing(f.buffer) ||
        throw(ArgumentError("PlanarFreeSlip does not support fluid buffers"))
    all(z -> slip.lower <= z <= slip.upper,
        view(f.initial_condition.coordinates, slip.axis, :)) ||
        throw(ArgumentError("initial fluid particles must lie between the slip planes"))
    slip.upper - slip.lower > 2 * compact_support(f, f) ||
        throw(ArgumentError("channel width must exceed two kernel radii"))
    if !(f.viscosity isa Union{Nothing, ViscosityAdami})
        throw(ArgumentError("reflected viscosity requires ViscosityAdami"))
    end
    model = wall.boundary_model
    model.smoothing_kernel == system_smoothing_kernel(f) &&
    model.smoothing_length == initial_smoothing_length(f) ||
        throw(ArgumentError("PlanarFreeSlip requires matching fluid and wall kernels and smoothing lengths"))
end

@inline reflect_component(x, axis) = setindex(x, -x[axis], axis)

@inline function nearest_plane(slip, z)
    return z - slip.lower < slip.upper - z ? slip.lower : slip.upper
end

# Tangential components of d already include any minimum-image correction. The
# real neighbor is never farther away than its image, so the existing fluid
# search suffices, including b == a (whose reflected distance can be nonzero).
@inline function image_offset(d, axis, z, plane)
    return setindex(d, 2 * (z - plane) - d[axis], axis)
end

@inline add_reflected_viscosity!(dv, v, u, fluid, neighbor, semi, particles) = dv

function add_reflected_viscosity!(dv, v, u, fluid, wall::WallBoundarySystem, semi,
                                  particles)
    haskey(wall.cache, :free_slip) || return dv
    slip = wall.cache.free_slip
    viscosity = fluid.viscosity
    isnothing(viscosity) && return dv
    x = current_coordinates(u, fluid)
    backend = semi.parallelization_backend
    search = get_neighborhood_search(fluid, fluid, semi)
    radius = compact_support(fluid, fluid)
    h = initial_smoothing_length(fluid)
    @threaded semi for a in particles
        z = @inbounds x[slip.axis, a]
        plane = nearest_plane(slip, z)
        abs(z - plane) >= radius && return
        va = current_velocity(v, fluid, a)
        ma = hydrodynamic_mass(fluid, a)
        ra = current_density(v, fluid, a)
        acc = mapreduce_neighbor(+, x, x, search, backend, a; init=zero(va)) do i, b, d, r
            offset = image_offset(d, slip.axis, z, plane)
            distance = norm(offset)
            (distance >= radius || distance < almostzero(h)) && return zero(va)
            vb = reflect_component(current_velocity(v, fluid, b), slip.axis)
            grad = smoothing_kernel_grad(fluid, offset, distance, i)
            if has_asymmetric_gradient(system_correction(fluid))
                # Evaluate b's gradient in its real frame, then reflect the result.
                gb = smoothing_kernel_grad(fluid, reflect_component(-offset, slip.axis),
                                           distance, b)
                grad = (grad - reflect_component(gb, slip.axis)) / 2
            end
            return add_dv_adami_viscosity(zero(va), h, offset, distance, grad, ma,
                                          hydrodynamic_mass(fluid, b), ra,
                                          current_density(v, fluid, b),
                                          va - vb, viscosity.nu, viscosity.nu,
                                          viscosity.epsilon)
        end
        for k in eachindex(acc)
            @inbounds dv[k, a] += acc[k]
        end
    end
    return dv
end
