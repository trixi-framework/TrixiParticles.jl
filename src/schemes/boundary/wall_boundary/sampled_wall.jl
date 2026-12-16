"""
    SampledWall(sdf::SignedDistanceField; fluid_inside=true,
                smoothing_length=1.5sdf.particle_spacing, curvature=false)

Use the signed distances and normals computed during preprocessing as a
stationary wall geometry for [`FreeSlip`](@ref). `fluid_inside=true` uses the
negative side of the SDF as the fluid region. [`wall_state`](@ref) interpolates
distance and normal at a query point, normalizes the normal, and projects onto
the estimated surface. It returns `nothing` outside sample support or when
the weighted normal is degenerate. The solver caches these queries each stage.

Generate a sample band at least one fluid support radius plus the interpolation
support radius wide on both sides, with samples dense enough to cover that band.
At distances where no query is available, no image is formed. This is a local
model of a smooth surface, where each support band must have an unambiguous
nearest wall. Enable `curvature=true` to estimate the local curvature from
derivatives of the interpolated normals, enabling viscous reflection and
curvature-dependent image quadrature. Use an SDF with `smooth_normals=true`
for smooth meshes, and enough resolution to resolve curvature within the support.
"""
struct SampledWall{D, T, S, N, K, Curvature} <: AbstractNormalWall{D}
    sdf::S
    search::N
    smoothing_kernel::K
    smoothing_length::T
    sign::T
end

function SampledWall(sdf::SignedDistanceField; fluid_inside=true,
                     smoothing_length=1.5sdf.particle_spacing, curvature::Bool=false)
    isempty(sdf.positions) &&
        throw(ArgumentError("SampledWall needs a nonempty signed distance field"))
    D, T = length(first(sdf.positions)), eltype(sdf.distances)
    h = T(smoothing_length)
    isfinite(h) && h > 0 ||
        throw(ArgumentError("invalid wall interpolation smoothing length"))
    kernel_ = WendlandC2Kernel{D}()
    search = GridNeighborhoodSearch{D}(search_radius=compact_support(kernel_, h),
                                       update_strategy=PointNeighbors.SerialUpdate())
    coords = stack(sdf.positions)
    PointNeighbors.initialize_grid!(search, coords)
    return SampledWall{D, T, typeof(sdf), typeof(search), typeof(kernel_), curvature}(sdf,
                                                                                      search,
                                                                                      kernel_,
                                                                                      h,
                                                                                      fluid_inside ?
                                                                                      -one(T) :
                                                                                      one(T))
end

has_wall_curvature(::SampledWall{D, T, S, N, K, C}) where {D, T, S, N, K, C} = C

@inline function wall_state(g::SampledWall{D, T, S, N, K, C}, x) where {D, T, S, N, K, C}
    s = interpolate_signed_distance(g.sdf, g.search, g.smoothing_kernel, g.smoothing_length,
                                    x, Val(C))
    magnitude = norm(s.normal)
    s.weight > eps(eltype(x)) && isfinite(magnitude) &&
    magnitude > sqrt(eps(eltype(x)))*s.weight || return nothing
    distance = g.sign * s.distance / s.weight
    isfinite(distance) || return nothing
    normal = (g.sign / magnitude) * s.normal
    state = (; point=x - distance*normal, distance, normal, velocity=zero(normal),
             acceleration=zero(normal))
    C || return state
    # Differentiating the normalized normal cancels the Shepard denominator.
    # Project both slots onto the tangent plane and symmetrize: the exact
    # derivative of a signed-distance normal is symmetric and tangent.
    P = I - normal * permutedims(normal)
    B = (g.sign / magnitude) * (P * s.gradient * P)
    return (; state..., curvature=(B + permutedims(B))/2)
end

function check_query_band(g::SampledWall, radius)
    g.sdf.max_signed_distance >= radius + g.search.search_radius ||
        throw(ArgumentError("sampled wall band must cover a kernel radius plus its interpolation support"))
end
