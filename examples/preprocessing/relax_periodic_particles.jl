using TrixiParticles
using Random: MersenneTwister

"""
    relax_periodic_particles!(coordinates, particle_spacing, periodic_box;
                              seed=1234, iterations=400, perturbation=0.3,
                              smoothing_kernel, smoothing_length=2.5particle_spacing)

Regularize an equal-volume particle layout filling a rectangular `PeriodicBox`.
Each column of `coordinates` is one particle. First perturb each coordinate by up to
`perturbation * particle_spacing` using `seed`, then shift particles down the gradient
of their kernel concentration. Set `perturbation=0` to relax an existing cloud as-is.
The default kernel is Wendland C6 in the box dimension. Sample physical fields on the
returned coordinates after relaxation.
"""
function relax_periodic_particles!(coordinates::AbstractMatrix{<:AbstractFloat},
                                   particle_spacing,
                                   periodic_box::PeriodicBox{NDIMS}; seed=1234,
                                   iterations::Integer=400, perturbation=0.3,
                                   smoothing_kernel=WendlandC6Kernel{NDIMS}(),
                                   smoothing_length=2.5particle_spacing) where {NDIMS}
    T = eltype(coordinates)
    size(coordinates, 1) == NDIMS == ndims(smoothing_kernel) ||
        throw(DimensionMismatch("coordinates, periodic box and smoothing kernel must have the same dimension"))
    dx, h = T(particle_spacing), T(smoothing_length)
    dx > 0 && h > 0 && isfinite(dx) && isfinite(h) ||
        throw(ArgumentError("particle spacing and smoothing length must be finite and positive"))
    iterations >= 0 && isfinite(perturbation) && perturbation >= 0 ||
        throw(ArgumentError("iterations and perturbation must be nonnegative and finite"))

    # PointNeighbors requires the box and search radius to use the same precision.
    box = PeriodicBox(min_corner=T.(periodic_box.min_corner),
                      max_corner=T.(periodic_box.max_corner))
    all(s -> isfinite(s) && s > 0, box.size) || throw(ArgumentError("invalid box extents"))
    Wdx = TrixiParticles.kernel(smoothing_kernel, dx, h)
    isfinite(Wdx) && !iszero(Wdx) ||
        throw(ArgumentError("the kernel must be nonzero at the particle spacing"))

    if !iszero(perturbation)
        noise = rand(MersenneTwister(seed), T, size(coordinates))
        coordinates .+= (T(perturbation) * dx) .* (2 .* noise .- 1)
    end
    wrap(x, lower, width) = lower + mod(x - lower, width)
    coordinates .= wrap.(coordinates, box.min_corner, box.size)
    iszero(iterations) && return coordinates

    search_radius = TrixiParticles.compact_support(smoothing_kernel, h)
    shortest_side = minimum(box.size)
    # A periodic grid search needs at least three cells along every axis.
    search = if 3search_radius > shortest_side
        TrivialNeighborhoodSearch{NDIMS}(; search_radius, periodic_box=box,
                                         eachpoint=axes(coordinates, 2))
    else
        GridNeighborhoodSearch{NDIMS}(; search_radius, periodic_box=box,
                                      n_points=size(coordinates, 2))
    end
    TrixiParticles.PointNeighbors.initialize!(search, coordinates, coordinates)
    shift = similar(coordinates)
    volume = dx^NDIMS
    for _ in 1:iterations
        fill!(shift, 0)
        TrixiParticles.foreach_point_neighbor(coordinates, coordinates, search;
                                              parallelization_backend=SerialBackend()) do a,
                                                                                          b,
                                                                                          d,
                                                                                          r
            # On very coarse clouds even an in-range pair can have a nearer image.
            if r > shortest_side / 2
                d -= box.size .* round.(d ./ box.size)
                r = sqrt(sum(abs2, d))
            end
            iszero(r) && return
            W = TrixiParticles.kernel(smoothing_kernel, r, h)
            g = TrixiParticles.kernel_grad(smoothing_kernel, d, r, h)
            factor = volume * (1 + T(0.2) * (W / Wdx)^4)
            for i in 1:NDIMS
                shift[i, a] += factor * g[i]
            end
        end
        coordinates .= wrap.(coordinates .- (T(0.2) * h^2) .* shift, box.min_corner,
                             box.size)
        TrixiParticles.PointNeighbors.update!(search, coordinates, coordinates)
    end
    return coordinates
end
