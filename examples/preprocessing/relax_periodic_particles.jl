using TrixiParticles
using Random: MersenneTwister

"""
    relax_periodic_particles!(coordinates, particle_spacing, periodic_box;
                              seed=1234, iterations=400, perturbation=0.3,
                              smoothing_kernel=WendlandC6Kernel{NDIMS}(),
                              smoothing_length=2.5particle_spacing)

Regularize an equal-volume particle layout filling a rectangular `PeriodicBox`.
Each column of `coordinates` is one particle. Match the dimensions of the coordinates,
box, and kernel, and use positive particle spacing and smoothing length. First perturb
each coordinate by up to `perturbation * particle_spacing` using `seed`, then shift
particles down a weighted kernel concentration gradient. Set `perturbation=0` to relax
an existing cloud as-is.
Each pair interacts through its nearest periodic image; gradients are averaged at ties.
The default kernel is Wendland C6 in the box dimension (`NDIMS`). The factor
`1 + 0.2 * (W(r)/W(particle_spacing))^4` increases repulsion between close pairs;
the starting step size is `0.2h²`. Each step is reduced uniformly if necessary to limit
every coordinate displacement to a tenth of the particle spacing before wrapping.
The 400 steps are a fixed preprocessing budget for the example, not a convergence criterion.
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
    dx, h = T(particle_spacing), T(smoothing_length)

    # PointNeighbors requires the box and search radius to use the same precision.
    box = PeriodicBox(min_corner=T.(periodic_box.min_corner),
                      max_corner=T.(periodic_box.max_corner))
    Wdx = TrixiParticles.kernel(smoothing_kernel, dx, h)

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
            # PointNeighbors 0.6.9 only wraps pairs outside the search radius.
            # When the support spans half the box, an in-range pair can have a nearer image.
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
        # A shared limit preserves the balance of the pairwise shifts.
        max_shift = maximum(abs, shift; init=zero(T))
        step_size = min(T(0.2) * h^2, T(0.1) * dx / max_shift)
        coordinates .= wrap.(coordinates .- step_size .* shift, box.min_corner, box.size)
        TrixiParticles.PointNeighbors.update!(search, coordinates, coordinates)
    end
    return coordinates
end
