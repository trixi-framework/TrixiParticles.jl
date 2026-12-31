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
The smoothing length is capped so the kernel support does not exceed half the shortest
box side. Within that range the neighborhood search supplies the nearest periodic image.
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
    dx = T(particle_spacing)

    # PointNeighbors requires the box and search radius to use the same precision.
    box = PeriodicBox(min_corner=T.(periodic_box.min_corner),
                      max_corner=T.(periodic_box.max_corner))
    # Limit the support to half the shortest side, rounding the length down.
    support_factor = TrixiParticles.compact_support(smoothing_kernel, one(T))
    h = min(T(smoothing_length), prevfloat(minimum(box.size) / (2 * support_factor)))
    Wdx = TrixiParticles.kernel(smoothing_kernel, dx, h)

    if !iszero(perturbation)
        noise = rand(MersenneTwister(seed), T, size(coordinates))
        coordinates .+= (T(perturbation) * dx) .* (2 .* noise .- 1)
    end
    wrap(x, lower, width) = lower + mod(x - lower, width)
    coordinates .= wrap.(coordinates, box.min_corner, box.size)
    iszero(iterations) && return coordinates

    search_radius = TrixiParticles.compact_support(smoothing_kernel, h)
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
