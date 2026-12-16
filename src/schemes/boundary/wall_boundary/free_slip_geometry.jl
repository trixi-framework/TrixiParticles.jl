"""
    ParallelPlanes(normal, lower, upper)

A channel between two planes. `lower` and `upper` are distances along the
normalized `normal`, with the fluid between the two planes.
"""
struct ParallelPlanes{D, T}
    normal::SVector{D, T}
    lower::T
    upper::T

    function ParallelPlanes(normal, lower, upper)
        n = float.(SVector{length(normal)}(normal))
        T = promote_type(eltype(n), typeof(float(lower)), typeof(float(upper)))
        lo, hi = T(lower), T(upper)
        magnitude = norm(n)
        length(n) in (2, 3) && isfinite(magnitude) && magnitude > 0 &&
        isfinite(lo) && isfinite(hi) && lo < hi ||
            throw(ArgumentError("invalid parallel planes"))
        return new{length(n), T}(n/magnitude, lo, hi)
    end
end

"""
    RadialShell(center, outer; inner=0)

The interior of a circle (2D) or sphere (3D), optionally with a concentric
solid core of radius `inner`. Radii are positive, with `0 ≤ inner < outer`.
"""
struct RadialShell{D, T}
    center::SVector{D, T}
    inner::T
    outer::T

    function RadialShell(center, outer; inner=0)
        x = float.(SVector{length(center)}(center))
        T = promote_type(eltype(x), typeof(float(outer)), typeof(float(inner)))
        length(x) in (2, 3) && all(isfinite, x) && isfinite(outer) && 0 <= inner < outer ||
            throw(ArgumentError("invalid radial shell"))
        return new{length(x), T}(x, inner, outer)
    end
end

"""
    wall_state(geometry, x)

Return the nearest point, signed distance (positive in the fluid), inward unit
normal, wall velocity and acceleration. The nearest point need not be unique
on the medial axis; supported free-slip stencils stay clear of that set.
Sample-based queries approximate these quantities and can return `nothing`
outside their coverage.
"""
@inline function wall_state(g::ParallelPlanes, x)
    z = dot(g.normal, x)
    lower = z - g.lower <= g.upper - z
    distance = lower ? z - g.lower : g.upper - z
    normal = lower ? g.normal : -g.normal
    return (; point=x - distance*normal, distance, normal, velocity=zero(normal),
            acceleration=zero(normal))
end

@inline function wall_state(g::RadialShell, x)
    offset = x - g.center
    r = norm(offset)
    dir = iszero(r) ? setindex(zero(offset), one(r), 1) : offset / r
    inner = g.inner > 0 && r - g.inner <= g.outer - r
    distance = inner ? r - g.inner : g.outer - r
    normal = inner ? dir : -dir
    return (; point=(g.center + (inner ? g.inner : g.outer)*dir), distance, normal,
            velocity=zero(normal), acceleration=zero(normal))
end

struct TranslatedPlanes{G, F}
    planes::G
    frame::F
end

# Stationary geometries supply a distance and normal query, and may supply
# the derivative of the normal on the parallel surface through the query.
abstract type AbstractNormalWall{D} end
has_wall_curvature(geometry) = false

struct CachedNormalWall{D, G, T, M} <: AbstractNormalWall{D}
    geometry::G
    distances::Vector{T}
    normals::Vector{SVector{D, T}}
    normal_derivatives::M
end

function CachedNormalWall(g::AbstractNormalWall{D}, ::Type{T}) where {D, T}
    maps = has_wall_curvature(g) ? SMatrix{D, D, T, D^2}[] : nothing
    return CachedNormalWall{D, typeof(g), T, typeof(maps)}(g, T[], SVector{D, T}[], maps)
end

wall_state(g::CachedNormalWall, x) = wall_state(g.geometry, x)
has_wall_curvature(g::CachedNormalWall) = !isnothing(g.normal_derivatives)
has_wall_curvature(::RadialShell) = true
supports_reflected_viscosity(g) = true
supports_reflected_viscosity(g::AbstractNormalWall) = has_wall_curvature(g)

function wall_state(g::TranslatedPlanes, x)
    (; displacement, velocity, acceleration) = g.frame[]
    s = wall_state(g.planes, x - displacement)
    return (; s..., point=(s.point + displacement), velocity, acceleration)
end

"""
    FreeSlip(geometry; reflect_viscosity=true, reflect_continuity=false,
             reflect_edac=false, reflect_diffusion=false, limit_normal_shift=false,
             viscous_operator=:adami, curvature_pressure=false)

Use reflected velocity and scalar stencils at smooth walls described by
[`ParallelPlanes`](@ref), [`RadialShell`](@ref) or [`SampledWall`](@ref). Pass as `free_slip` to
[`WallBoundarySystem`](@ref). Uses one WCSPH or EDAC fluid, Adami pressure
extrapolation and no dummy viscosity. The geometry is stationary or, for
parallel planes, moves by a uniform prescribed translation of every dummy.
Radial and sampled walls require a nonperiodic search. For sampled walls,
enable `SampledWall(sdf; curvature=true)` to use `reflect_viscosity`. Distinct walls must be more than two
kernel radii apart. Intersections and corner images are unsupported.

`viscous_operator=:quadratic` replaces pair viscosity by a local reproducing
Laplacian for constant kinematic viscosity. `curvature_pressure=true` includes
centrifugal acceleration in the Adami extrapolation at stationary curved walls.
"""
struct FreeSlip{G, ScalarStencil, ViscousOperator, CurvaturePressure, W}
    geometry::G
    reflect_viscosity::Bool
    reflect_continuity::Bool
    reflect_edac::Bool
    reflect_diffusion::Bool
    limit_normal_shift::Bool
    wall_velocity::W

    function FreeSlip(geometry::Union{ParallelPlanes, RadialShell, TranslatedPlanes,
                                      AbstractNormalWall};
                      reflect_viscosity=supports_reflected_viscosity(geometry),
                      reflect_continuity::Bool=false,
                      reflect_edac::Bool=false, reflect_diffusion::Bool=false,
                      limit_normal_shift=false, viscous_operator=:adami,
                      curvature_pressure::Bool=false, wall_velocity=nothing)
        if reflect_viscosity && !supports_reflected_viscosity(geometry)
            throw(ArgumentError("normal-only geometry does not provide the curvature for viscous reflection"))
        end
        viscous_operator in (:adami, :quadratic) ||
            throw(ArgumentError("unknown free-slip viscous operator"))
        viscous_operator === :quadratic && !reflect_viscosity &&
            throw(ArgumentError("quadratic viscosity requires viscous reflection"))
        curvature_pressure && !has_wall_curvature(geometry) &&
            throw(ArgumentError("centrifugal pressure extrapolation requires a stationary curvature geometry"))
        if !isnothing(wall_velocity) && !(geometry isa Union{ParallelPlanes, RadialShell})
            throw(ArgumentError("prescribed no-slip images require stationary planes or a radial shell"))
        end
        return new{typeof(geometry),
                   reflect_continuity || reflect_edac || reflect_diffusion,
                   viscous_operator, curvature_pressure, typeof(wall_velocity)}(geometry,
                                                                                reflect_viscosity,
                                                                                reflect_continuity,
                                                                                reflect_edac,
                                                                                reflect_diffusion,
                                                                                limit_normal_shift,
                                                                                wall_velocity)
    end
end

"""
    NoSlip(geometry; wall_velocity=x -> zero(x), kwargs...)

Prescribe velocity at the physical surface of a stationary [`ParallelPlanes`](@ref)
or [`RadialShell`](@ref) geometry. Pass the result as `free_slip` to
[`WallBoundarySystem`](@ref), with no separate dummy viscosity. The callable
`wall_velocity(x)` returns the (tangential) wall velocity at a surface point.
Image velocities extend the wall-relative velocity oddly; for radial walls
the tangential extension is in angular velocity. Wall position is fixed,
so this models sliding planes or concentric rotating walls.
"""
function NoSlip(geometry; wall_velocity=x -> zero(x), kwargs...)
    return FreeSlip(geometry; wall_velocity, kwargs...)
end

@inline uses_prescribed_surface_velocity(slip) = false
@inline uses_prescribed_surface_velocity(slip::FreeSlip) = !isnothing(slip.wall_velocity)

@inline viscous_operator(slip::FreeSlip{G, S, V}) where {G, S, V} = V
@inline curvature_pressure(slip::FreeSlip{G, S, V, P}) where {G, S, V, P} = P

@inline uses_quadratic_viscosity(slip) = false
@inline uses_quadratic_viscosity(::FreeSlip{G, S, :quadratic}) where {G, S} = true

function with_geometry(slip, geometry)
    return FreeSlip(geometry; slip.reflect_viscosity, slip.reflect_continuity,
                    slip.reflect_edac,
                    slip.reflect_diffusion, slip.limit_normal_shift,
                    viscous_operator=viscous_operator(slip),
                    curvature_pressure=curvature_pressure(slip), slip.wall_velocity)
end

function setup_free_slip(slip::FreeSlip, ic, model, motion, cache)
    model isa BoundaryModelDummyParticles{<:AdamiPressureExtrapolation} &&
    isnothing(model.viscosity) ||
        throw(ArgumentError("FreeSlip requires Adami dummies without no-slip viscosity"))
    g = slip.geometry
    x = ic.coordinates
    size(x, 1) == ndims(model) == geometry_dimensions(g) ||
        throw(ArgumentError("incompatible free-slip dimensions"))
    tol = sqrt(eps(eltype(x)))
    all(eachcol(x)) do z
        s = wall_state(g, SVector{ndims(model)}(z))
        !isnothing(s) && s.distance <= tol
    end ||
        throw(ArgumentError("dummy particles must be outside the fluid region"))
    check_dummy_faces(g, x)
    if !isnothing(motion)
        uses_prescribed_surface_velocity(slip) &&
            throw(ArgumentError("NoSlip geometry cannot be combined with prescribed dummy motion"))
        g isa ParallelPlanes && length(motion.moving_particles)==size(x, 2) &&
        allunique(motion.moving_particles) &&
        all(i -> 1 <= i <= size(x, 2), motion.moving_particles) ||
            throw(ArgumentError("FreeSlip motion requires a uniform translation of all channel dummies"))
        z = zero(SVector{ndims(model), eltype(x)})
        g = TranslatedPlanes(g, Ref((; displacement=z, velocity=z, acceleration=z)))
        slip = with_geometry(slip, g)
    end
    if g isa AbstractNormalWall
        g = CachedNormalWall(g, eltype(x))
        slip = with_geometry(slip, g)
    end
    cache = (; cache..., free_slip=slip)
    if g isa Union{RadialShell, CachedNormalWall}
        radius = compact_support(model.smoothing_kernel, model.smoothing_length)
        # Images inside a concentric solid core need not be farther from the
        # target than the real particles. A 3R candidate search is complete:
        # |a - b| ≤ |a - b*| + 2 dist(b, wall) < 3R for a contributing image.
        # The wall constructor does not yet know the fluid particle count.
        # Rebuild the dictionary without an incrementally sized update buffer.
        search = GridNeighborhoodSearch{ndims(model)}(search_radius=3radius,
                                                      update_strategy=PointNeighbors.SerialUpdate())
        cache = (; cache..., image_search=search)
    end
    return model, cache
end

check_dummy_faces(::AbstractNormalWall, x) = nothing

function check_dummy_faces(g::ParallelPlanes, x)
    q(z) = dot(g.normal, z)
    tol = 32eps(eltype(x))*max(1, abs(g.lower), abs(g.upper))
    any(z -> q(z) <= g.lower+tol, eachcol(x)) &&
    any(z -> q(z) >= g.upper-tol, eachcol(x)) ||
        throw(ArgumentError("FreeSlip requires dummies on both planes"))
end

check_dummy_faces(g::TranslatedPlanes, x) = check_dummy_faces(g.planes, x)

function check_dummy_faces(g::RadialShell, x)
    tol = 32eps(eltype(x))*max(1, g.outer)
    any(z->norm(z-g.center)>=g.outer-tol, eachcol(x)) &&
    (iszero(g.inner) || any(z->norm(z-g.center)<=g.inner+tol, eachcol(x))) ||
        throw(ArgumentError("FreeSlip requires dummies on each radial wall"))
end

geometry_dimensions(::Union{ParallelPlanes{D}, RadialShell{D}}) where {D} = D
geometry_dimensions(::AbstractNormalWall{D}) where {D} = D
geometry_dimensions(g::TranslatedPlanes) = geometry_dimensions(g.planes)
geometry_width(g::ParallelPlanes) = g.upper - g.lower
geometry_width(g::TranslatedPlanes) = geometry_width(g.planes)
geometry_width(g::RadialShell) = g.outer - g.inner
geometry_width(::AbstractNormalWall) = Inf # The sampled band must have a unique closest surface.

check_query_band(g, radius) = nothing
check_query_band(g::CachedNormalWall, radius) = check_query_band(g.geometry, radius)

function check_slip_geometry(slip::FreeSlip, fluid)
    radius = compact_support(fluid, fluid)
    g = slip.geometry
    check_query_band(g, radius)
    geometry_width(g) > 2radius ||
        throw(ArgumentError("wall separation must exceed two kernel radii"))
    if g isa RadialShell && 0 < g.inner <= radius
        throw(ArgumentError("the inner radius must exceed one kernel radius"))
    end
    all(eachcol(fluid.initial_condition.coordinates)) do x
        s = wall_state(g, SVector{ndims(fluid)}(x))
        isnothing(s) || s.distance >= 0
    end ||
        throw(ArgumentError("initial fluid particles must be inside the wall geometry"))
end

@inline reflect_vector(v, n::SVector) = v - 2dot(v, n)*n
@inline image_target(slip::FreeSlip, x, a,
                     fluid) = wall_state(slip.geometry, extract_svector(x, fluid, a))

@inline function image_target(slip::FreeSlip{<:CachedNormalWall}, x, a, fluid)
    g = slip.geometry
    d = @inbounds g.distances[a]
    @inbounds return (; distance=d < 0 ? oftype(d, Inf) : d, normal=g.normals[a])
end

@inline function image_pair(slip::FreeSlip{<:Union{ParallelPlanes, TranslatedPlanes}},
                            target, x, b, d, radius)
    # Use the minimum-image displacement already provided by the neighbor
    # search. The wrapped translation must be tangent to the channel.
    s = target.distance - dot(d, target.normal)
    offset = d + 2s*target.normal
    return (; offset, distance=norm(offset), reflection=target.normal,
            volume_factor=one(eltype(d)))
end

@inline function reflected_image_velocity(slip, v, image, target, x, b)
    return image_velocity(v, image, target)
end

@inline function reflected_image_velocity(slip::FreeSlip, v, image, target, x, b)
    uses_prescribed_surface_velocity(slip) || return image_velocity(v, image, target)
    source = extract_svector(x, Val(length(v)), b)
    state = wall_state(slip.geometry, source)
    wall_velocity = slip.wall_velocity(state.point)
    if slip.geometry isa RadialShell
        radius_ratio = norm(source - slip.geometry.center) /
                       norm(state.point - slip.geometry.center)
        return image.tangential_factor * (2radius_ratio * wall_velocity - v)
    end
    return 2wall_velocity - v
end

@inline function image_pair(slip::FreeSlip{<:RadialShell}, target, x, b, d, radius)
    source = extract_svector(x, Val(length(d)), b)
    state = wall_state(slip.geometry, source)
    0 <= state.distance < radius || return nothing
    offset = d + 2state.distance*state.normal
    r = norm(source - slip.geometry.center)
    # Account for the tangential change in volume under the radial reflection.
    ratio = (2norm(state.point - slip.geometry.center) - r) / r
    return (; offset, distance=norm(offset), reflection=state.normal,
            volume_factor=ratio^(length(d)-1), tangential_factor=ratio)
end

@inline function image_pair(slip::FreeSlip{<:CachedNormalWall}, target, x, b, d, radius)
    g = slip.geometry
    distance = @inbounds g.distances[b]
    0 <= distance < radius || return nothing
    normal = @inbounds g.normals[b]
    offset = d + 2distance*normal
    if !isnothing(g.normal_derivatives)
        tangent_map = I - 2distance * (@inbounds g.normal_derivatives[b])
        return (; offset, distance=norm(offset), reflection=normal,
                volume_factor=det(tangent_map), tangent_map)
    end
    return (; offset, distance=norm(offset), reflection=normal,
            volume_factor=one(eltype(d)))
end

@inline function image_velocity(v, image,
                                target::NamedTuple{(:point, :distance, :normal, :velocity,
                                                    :acceleration)})
    relative = v - target.velocity
    n = image.reflection
    if hasproperty(image, :tangential_factor)
        # A shear-free radial wall has ∂(v_t/r)/∂r=0. Extend angular velocity
        # evenly, so that a rigid rotation is continued exactly across the wall.
        normal = dot(relative, n)*n
        return target.velocity + image.tangential_factor*(relative - normal) - normal
    end
    return target.velocity + reflect_vector(relative, n)
end

@inline function image_velocity(v, image, target::NamedTuple{(:distance, :normal)})
    reflected = reflect_vector(v, image.reflection)
    return hasproperty(image, :tangent_map) ? image.tangent_map * reflected : reflected
end

@inline scalar_stencil(slip::FreeSlip{G, true}) where {G} = slip
@inline uses_reflected_summation(::FreeSlip) = false
@inline image_wall(systems::Tuple{<:AbstractFluidSystem, <:WallBoundarySystem}) = last(systems)
@inline image_wall(systems::Tuple{<:WallBoundarySystem, <:AbstractFluidSystem}) = first(systems)
@inline reflected_search(::FreeSlip{<:Union{RadialShell, CachedNormalWall}}, semi,
                         search) = image_wall(semi.systems).cache.image_search

function initialize_image_search!(wall::WallBoundarySystem, semi)
    haskey(wall.cache, :image_search) || return nothing
    fluid = only(f for f in semi.systems if f isa AbstractFluidSystem)
    search = get_neighborhood_search(fluid, fluid, semi)
    (!hasproperty(search, :periodic_box) || isnothing(search.periodic_box)) ||
        throw(ArgumentError("radial and sampled free slip require nonperiodic neighbors"))
    x = initial_coordinates(fluid)
    PointNeighbors.initialize!(wall.cache.image_search, x, x;
                               parallelization_backend=semi.parallelization_backend)
    initialize_normal_queries!(wall.cache.free_slip.geometry, x, fluid, semi)
    return nothing
end

function update_image_search!(wall::WallBoundarySystem, v, u_ode, semi)
    haskey(wall.cache, :image_search) || return nothing
    foreach_system(semi) do fluid
        fluid isa AbstractFluidSystem || return
        x = current_coordinates(wrap_u(u_ode, fluid, semi), fluid)
        update!(wall.cache.image_search, x, x, semi; points_moving=(true, true),
                eachindex_y=each_active_particle(fluid))
        update_normal_queries!(wall.cache.free_slip.geometry, x, fluid, semi)
    end
    return nothing
end

initialize_normal_queries!(g, x, fluid, semi) = nothing
update_normal_queries!(g, x, fluid, semi) = nothing

function initialize_normal_queries!(g::CachedNormalWall, x, fluid, semi)
    resize!(g.distances, size(x, 2))
    resize!(g.normals, size(x, 2))
    isnothing(g.normal_derivatives) || resize!(g.normal_derivatives, size(x, 2))
    return update_normal_queries!(g, x, fluid, semi)
end

@inline function reflection_tangent_map(normal_derivative, distance)
    # If x = q + d*n(q), the image x* = q - d*n(q) stretches the tangent
    # plane by I - 2d*Dn(x). For an inward sphere normal Dn = -P/r and this
    # gives the same image/source radius ratio as the analytic radial shell.
    A = I - (2distance)*normal_derivative
    # Sylvester's criterion for the symmetric 2×2 or 3×3 stretch. A folded
    # or singular image is not a valid quadrature point.
    tol = sqrt(eps(eltype(A)))
    A[1, 1] > tol && A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1] > tol && det(A) > tol ||
        throw(ArgumentError("folded sampled-wall reflection; reduce the support radius or improve the geometry resolution"))
    return A
end

function update_normal_queries!(g::CachedNormalWall{D, G, T}, x, fluid,
                                semi) where {D, G, T}
    radius = compact_support(fluid, fluid)
    @threaded semi for a in each_integrated_particle(fluid)
        state = wall_state(g.geometry, extract_svector(x, fluid, a))
        @inbounds if isnothing(state)
            g.distances[a] = T(Inf)
            g.normals[a] = zero(SVector{D, T})
        else
            g.distances[a] = state.distance
            g.normals[a] = state.normal
            if !isnothing(g.normal_derivatives) && 0 <= state.distance < radius
                reflection_tangent_map(state.curvature, state.distance)
                g.normal_derivatives[a] = state.curvature
            end
        end
    end
    return nothing
end

function update_slip_frame!(system, slip::FreeSlip{<:TranslatedPlanes})
    frame = slip.geometry.frame
    x = system.coordinates
    original = system.initial_condition.coordinates
    displacement = extract_svector(x, system, 1) - extract_svector(original, system, 1)
    velocity = system.ismoving[] ? extract_svector(system.cache.velocity, system, 1) :
               zero(displacement)
    acceleration = current_acceleration(system, 1)
    # A moving plane covers the same rigidly translated strip for every dummy.
    # Reject rotations and independent wall motion instead of misplacing images.
    for i in eachparticle(system)
        d = extract_svector(x, system, i) - extract_svector(original, system, i)
        isapprox(d, displacement; atol=64eps(eltype(x)), rtol=64eps(eltype(x))) ||
            throw(ArgumentError("FreeSlip requires uniform wall translation"))
        if system.ismoving[]
            atol = 64eps(eltype(x))
            isapprox(extract_svector(system.cache.velocity, system, i), velocity; atol,
                     rtol=atol) &&
            isapprox(current_acceleration(system, i), acceleration; atol, rtol=atol) ||
                throw(ArgumentError("FreeSlip requires uniform wall velocity and acceleration"))
        end
    end
    frame[] = (; displacement, velocity, acceleration)
    return nothing
end
