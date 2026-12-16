# Fit velocity differences to a scaled polynomial with no constant term.
# The diagonal quadratic coefficients are second derivatives in h units.
@inline laplacian_basis(x::SVector{2}) = SVector(x[1], x[2], x[1]^2/2, x[2]^2/2, x[1]*x[2])
@inline laplacian_basis(x::SVector{3}) = SVector(x[1], x[2], x[3], x[1]^2/2, x[2]^2/2,
                                                 x[3]^2/2, x[1]*x[2], x[1]*x[3], x[2]*x[3])

@inline function viscous_moments(q, velocity_difference, w)
    return w * (q * permutedims(q)), w * (q * permutedims(velocity_difference))
end

@inline function quadratic_laplacian(moment, rhs, ::Val{D}, h) where {D}
    scale = tr(moment)
    scale > 0 && isfinite(scale) ||
        throw(ArgumentError("empty quadratic viscosity stencil"))
    factor = cholesky(Symmetric(moment / scale); check=false)
    if !issuccess(factor) ||
       minimum(i -> factor.U[i, i], axes(moment, 1)) <= sqrt(eps(eltype(moment)))
        throw(ArgumentError("rank-deficient quadratic viscosity stencil; increase the kernel support"))
    end
    coeff = factor \ (rhs / scale)
    return SVector{D}(ntuple(j -> sum(i -> coeff[i, j], (D + 1):(2D)), D)) / h^2
end

function add_quadratic_viscosity!(dv, v, u, fluid, semi, particles, slip, nu)
    iszero(nu) && return dv
    x = current_coordinates(u, fluid)
    backend = semi.parallelization_backend
    real_search = get_neighborhood_search(fluid, fluid, semi)
    image_search = reflected_search(slip, semi, real_search)
    radius = compact_support(fluid, fluid)
    @threaded semi for a in particles
        target = image_target(slip, x, a, fluid)
        search = target.distance < radius ? image_search : real_search
        va = current_velocity(v, fluid, a)
        h = smoothing_length(fluid, a)
        init = viscous_moments(laplacian_basis(zero(va)), zero(va), zero(h))
        moments,
        rhs = mapreduce_neighbor((p, q) -> map(+, p, q), x, x, search, backend, a;
                                 init) do i, b, d, r
            vb = current_velocity(v, fluid, b)
            volume = hydrodynamic_mass(fluid, b) / current_density(v, fluid, b)
            real = r < radius ?
                   viscous_moments(laplacian_basis(-d/h), vb-va,
                                   volume*smoothing_kernel(fluid, r, i)) : init
            target.distance < radius || return real
            image = image_pair(slip, target, x, b, d, radius)
            (isnothing(image) || image.distance >= radius) && return real
            ghost = viscous_moments(laplacian_basis(-image.offset/h),
                                    reflected_image_velocity(slip, vb, image, target, x,
                                                             b)-va,
                                    volume*image.volume_factor*smoothing_kernel(fluid,
                                                                                image.distance,
                                                                                i))
            return map(+, real, ghost)
        end
        acceleration = nu * quadratic_laplacian(moments, rhs, Val(ndims(fluid)), h)
        for i in eachindex(acceleration)
            @inbounds dv[i, a] += acceleration[i]
        end
    end
    return dv
end

@inline centrifugal_pressure(system, fluid, v, a, b, d, rho) = zero(rho)

@inline function centrifugal_pressure(wall::WallBoundarySystem, fluid, v, a, b, d, rho)
    slip = get(wall.cache, :free_slip, nothing)
    return centrifugal_pressure(slip, wall, fluid, v, a, b, d, rho)
end

@inline centrifugal_pressure(slip, wall, fluid, v, a, b, d, rho) = zero(rho)

@inline function centrifugal_pressure(slip::FreeSlip{<:RadialShell, S, V, true}, wall,
                                      fluid,
                                      v, a, b, d, rho) where {S, V}
    xwall = extract_svector(wall.coordinates, wall, a) - slip.geometry.center
    x = xwall - d
    r = norm(x)
    r > 0 || return zero(rho)
    normal = x/r
    velocity = current_velocity(v, fluid, b)
    tangent = velocity - dot(velocity, normal)*normal
    # Continue angular velocity across the radial interval and integrate
    # rho * uθ² / r. This is exact for solid rotation at uniform density.
    rw = norm(xwall)
    return (rho/2) * dot(tangent, tangent) * ((rw-r)*(rw+r)/r^2)
end

@inline function centrifugal_pressure(slip::FreeSlip{<:CachedNormalWall, S, V, true}, wall,
                                      fluid,
                                      v, a, b, d, rho) where {S, V}
    g = slip.geometry
    distance = @inbounds g.distances[b]
    0 <= distance < compact_support(fluid, fluid) || return zero(rho)
    n = @inbounds g.normals[b]
    B = @inbounds g.normal_derivatives[b]
    velocity = current_velocity(v, fluid, b)
    tangent = velocity - dot(velocity, n)*n
    stretch_rate = B*tangent
    interval = dot(n, d)
    # Normal continuation with the local curvature and wall-relative shear-free
    # stretch: dp/dn = rho * v_t ⋅ B v_t at the source. Integrate along its
    # normal line with the parallel-surface metric.
    return rho*interval*(dot(tangent, stretch_rate) +
                         interval/2*dot(stretch_rate, stretch_rate))
end
