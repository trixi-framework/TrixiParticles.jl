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
The default kernel is Wendland C6 in the box dimension. The factor
`1 + 0.2 * (W(r)/W(particle_spacing))^4` increases repulsion between close pairs;
the separate step size `0.2h²` damps the concentration-gradient update. The 400 steps
are a fixed preprocessing budget for the example, not a convergence criterion.
Use a kernel with its maximum at zero and a smoothing length for which the weight at
one particle spacing is well resolved. Sample physical fields after relaxation.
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
    W0 = TrixiParticles.kernel(smoothing_kernel, zero(T), h)
    Wdx = TrixiParticles.kernel(smoothing_kernel, dx, h)
    # Keep the fourth-power repulsion resolvable relative to the unit term, even for
    # a close pair with W ≈ W0. Test the inverse ratio to avoid overflowing the power.
    if !(isfinite(W0) && 0 < Wdx <= W0 && (Wdx / W0)^4 > eps(T))
        throw(ArgumentError("kernel weight at the particle spacing is too small; increase the smoothing length"))
    end

    if !iszero(perturbation)
        noise = rand(MersenneTwister(seed), T, size(coordinates))
        coordinates .+= (T(perturbation) * dx) .* (2 .* noise .- 1)
    end
    wrap(x, lower, width) = lower + mod(x - lower, width)
    coordinates .= wrap.(coordinates, box.min_corner, box.size)
    iszero(iterations) && return coordinates

    search_radius = TrixiParticles.compact_support(smoothing_kernel, h)
    # Allow for rounding when a separation equals half a box length.
    half_box = box.size / 2
    tie_distance = half_box .- 4 .* eps.(half_box)
    check_image_distance = minimum(tie_distance)
    # A periodic grid search needs at least three cells along every axis.
    search = if 3search_radius > minimum(box.size)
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
            if r >= check_image_distance
                d -= box.size .* round.(d ./ box.size)
                r = sqrt(sum(abs2, d))
                # Equally near images have opposite gradient components on each tied
                # axis. Average them without changing the radius or the other axes.
                d = ifelse.(abs.(d) .>= tie_distance, zero(T), d)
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
