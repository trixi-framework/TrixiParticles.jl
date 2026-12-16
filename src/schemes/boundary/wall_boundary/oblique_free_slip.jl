"""
    ParallelPlanes(normal, lower, upper)

Describe a channel between stationary parallel planes in two or three
dimensions. `lower` and `upper` are distances along the normalized `normal`.
The fluid lies between the two planes.
"""
struct ParallelPlanes{D, T}
    normal::SVector{D, T}
    lower::T
    upper::T

    function ParallelPlanes(normal, lower::Real, upper::Real)
        n = float.(SVector{length(normal)}(normal))
        T = promote_type(eltype(n), typeof(float(lower)), typeof(float(upper)))
        lo, hi = T(lower), T(upper)
        magnitude = norm(n)
        length(n) in (2, 3) && isfinite(magnitude) && magnitude > 0 &&
        isfinite(lo) && isfinite(hi) && lo < hi ||
            throw(ArgumentError("invalid parallel planes"))
        return new{length(n), T}(n / magnitude, lo, hi)
    end
end

"""
    FreeSlip(geometry::ParallelPlanes; reflect_continuity=false, reflect_edac=false)

Use reflected viscous velocities, and optionally reflected compression, at
stationary parallel planes with an arbitrary orientation. Supply this option as
`free_slip` to [`WallBoundarySystem`](@ref). The requirements of
[`PlanarFreeSlip`](@ref) apply, and this geometry currently uses a CPU backend.
If the search is periodic, interacting copies must be translated tangent to the
planes. Leave sufficient normal clearance between noninteracting copies.
"""
struct FreeSlip{G, ReflectedCompression, V}
    geometry::G
    reflect_continuity::Bool
    reflect_edac::Bool
    wall_velocity::V

    function FreeSlip(geometry::ParallelPlanes, wall_velocity=nothing;
                      reflect_continuity::Bool=false,
                      reflect_edac::Bool=false)
        return new{typeof(geometry), reflect_continuity || reflect_edac,
                   typeof(wall_velocity)}(geometry,
                                          reflect_continuity,
                                          reflect_edac, wall_velocity)
    end
end

"""
    NoSlip(geometry::ParallelPlanes; wall_velocity=x -> zero(x),
           reflect_continuity=false, reflect_edac=false)

Prescribe the velocity at the physical surface of a fixed planar channel. The
callable `wall_velocity(x)` returns the tangential velocity at the given point
on the plane, in global coordinates. It must be compatible with any periodic
translations. The default is a stationary no-slip wall. Image velocities extend
the wall-relative velocity oddly for the Adami viscous stencil and for any
selected reflected compression terms.

Supply the condition as `free_slip` to [`WallBoundarySystem`](@ref). Use the same
Adami dummy model without dummy viscosity as for [`FreeSlip`](@ref). The plane
geometry stays fixed; a sliding surface does not move the dummy particles.
"""
function NoSlip(geometry::ParallelPlanes; wall_velocity=x -> zero(x),
                reflect_continuity=false, reflect_edac=false)
    return FreeSlip(geometry, wall_velocity; reflect_continuity, reflect_edac)
end

function setup_free_slip(slip::FreeSlip, ic, model, motion, cache)
    check_slip_model(ic, model, motion)
    g = slip.geometry
    length(g.normal) == ndims(model) ||
        throw(ArgumentError("incompatible plane dimensions"))
    T = eltype(model.pressure)
    geometry = ParallelPlanes(T.(g.normal), T(g.lower), T(g.upper))
    # Allow for rounding when a wall point lies exactly on a rotated plane.
    tolerance = 32eps(T) * max(one(T), abs(geometry.lower), abs(geometry.upper))
    x = [dot(geometry.normal, z) for z in eachcol(ic.coordinates)]
    check_dummy_planes(x, geometry.lower + tolerance, geometry.upper - tolerance)
    condition = FreeSlip(geometry, slip.wall_velocity; slip.reflect_continuity,
                         slip.reflect_edac)
    return model, (; cache..., free_slip=condition)
end

function check_slip_geometry(slip::FreeSlip, fluid)
    g = slip.geometry
    x = (dot(g.normal, s) for s in eachcol(fluid.initial_condition.coordinates))
    check_fluid_planes(x, g.lower, g.upper, compact_support(fluid, fluid))
end

@inline function image_target(slip::FreeSlip, coords, a, fluid)
    g = slip.geometry
    z = dot(g.normal, extract_svector(coords, fluid, a))
    low, high = z - g.lower, g.upper - z
    lower = low < high
    return (; distance=abs(lower ? low : high), signed_distance=lower ? low : high,
            reflection=lower ? g.normal : -g.normal)
end

@inline function image_displacement(::FreeSlip, target, d)
    n = target.reflection
    # The neighbor search supplies a minimum-image displacement. Its periodic
    # translation is tangent, so the signed distance of the source is unchanged.
    distance = target.signed_distance - dot(d, n)
    return d + 2distance * n
end

@inline reflect_vector(v, n::SVector) = v - 2dot(v, n) * n
@inline compression_stencil(slip::FreeSlip{G, true}) where {G} = slip

@inline function reflected_velocity(slip::FreeSlip, vb, target, coords, b)
    isnothing(slip.wall_velocity) && return reflect_vector(vb, target.reflection)
    x = extract_svector(coords, Val(length(vb)), b)
    g = slip.geometry
    z = dot(g.normal, x)
    # A contributing image lies across the same plane as the target stencil.
    plane = dot(g.normal, target.reflection) > 0 ? g.lower : g.upper
    q = x - (z - plane) * g.normal
    return 2 * slip.wall_velocity(q) - vb
end
