"""
    relax_periodic_particles!(coordinates, particle_spacing, periodic_box;
                              seed=1234, iterations=400, perturbation=0.3,
                              smoothing_kernel=WendlandC6Kernel{NDIMS}(),
                              smoothing_length=2.5particle_spacing)

Regularize an equal-volume particle layout in a rectangular `PeriodicBox`.
Mutate and return `coordinates`, a writable, one-based CPU matrix of floating-point coordinates
with one particle per column. The number of rows must match the box and smoothing kernel dimension.
Use finite coordinates and positive, finite particle spacing and smoothing length.

# Keywords
- `seed`: Seed for the local random generator used to perturb the coordinates.
- `iterations`: Maximum number of relaxation steps. This is a fixed budget, not a convergence
  criterion. Zero only applies the initial perturbation and periodic wrapping.
- `perturbation`: Maximum initial displacement per coordinate, in units of `particle_spacing`.
  Set it to zero to start from the supplied layout without adding noise. Use a positive
  value to separate coincident particles, as they do not repel at zero distance.
- `smoothing_kernel`: Compactly supported kernel with its maximum at zero and support
  proportional to the smoothing length. The default is Wendland C6, in one to three dimensions.
- `smoothing_length`: Requested smoothing length. It is capped so the kernel support stays
  within half the shortest box side. The kernel weight at `particle_spacing` must be positive
  with this effective length.

Each step shifts particles down a weighted kernel concentration gradient and limits each
coordinate displacement to one tenth of `particle_spacing` before wrapping into the box.
Only positions are relaxed; sample physical fields at the returned positions.
"""
function relax_periodic_particles!(coordinates::AbstractMatrix{<:AbstractFloat},
                                   particle_spacing::Real,
                                   periodic_box::PeriodicBox{NDIMS}; seed=1234,
                                   iterations::Integer=400, perturbation=0.3,
                                   smoothing_kernel=WendlandC6Kernel{NDIMS}(),
                                   smoothing_length=2.5particle_spacing) where {NDIMS}
    Base.require_one_based_indexing(coordinates)
    size(coordinates, 1) == NDIMS == ndims(smoothing_kernel) ||
        throw(DimensionMismatch("coordinates, periodic box and smoothing kernel must have the same dimension"))
    all(isfinite, coordinates) || throw(ArgumentError("coordinates must be finite"))

    T = eltype(coordinates)
    dx, h = T(particle_spacing), T(smoothing_length)
    isfinite(dx) && dx > 0 && isfinite(h) && h > 0 ||
        throw(ArgumentError("particle spacing and smoothing length must be finite and positive"))
    amplitude = T(perturbation) * dx
    iterations >= 0 && perturbation >= 0 && isfinite(amplitude) ||
        throw(ArgumentError("iterations and perturbation must be finite and nonnegative"))

    # PointNeighbors requires the box and search radius to use the same precision.
    box = PeriodicBox(min_corner=T.(periodic_box.min_corner),
                      max_corner=T.(periodic_box.max_corner))
    all(s -> isfinite(s) && s > 0, box.size) ||
        throw(ArgumentError("periodic box side lengths must be finite and positive"))
    isempty(coordinates) && return coordinates

    # Limit the support to half the shortest side, rounding the length down.
    support_factor = compact_support(smoothing_kernel, one(T))
    h = min(h, prevfloat(minimum(box.size) / (2 * support_factor)))
    if iterations > 0
        W0 = kernel(smoothing_kernel, zero(T), h)
        Wdx = kernel(smoothing_kernel, dx, h)
        isfinite(W0) && 0 < Wdx <= W0 ||
            throw(ArgumentError("the effective kernel weight at the particle spacing must be positive and no larger than the weight at zero"))
    end

    if !iszero(amplitude)
        noise = rand(Random.Xoshiro(seed), T, size(coordinates))
        coordinates .+= amplitude .* (2 .* noise .- 1)
    end
    wrap(x, lower, width) = lower + mod(x - lower, width)
    coordinates .= wrap.(coordinates, box.min_corner, box.size)
    iszero(iterations) && return coordinates

    search_radius = compact_support(smoothing_kernel, h)
    # A periodic grid search needs at least three cells along every axis.
    search = if 3search_radius > minimum(box.size)
        TrivialNeighborhoodSearch{NDIMS}(; search_radius, periodic_box=box,
                                         eachpoint=axes(coordinates, 2))
    else
        GridNeighborhoodSearch{NDIMS}(; search_radius, periodic_box=box,
                                      n_points=size(coordinates, 2))
    end
    PointNeighbors.initialize!(search, coordinates, coordinates)
    shift = similar(coordinates)
    volume = dx^NDIMS
    # Scale the repulsion and the nominal step inversely to avoid dividing by a tiny Wdx
    # in the pair loop. The displacement limit is applied to the scaled shift below.
    weight_at_spacing = (Wdx / W0)^4
    nominal_step = T(0.2) * h^2 / weight_at_spacing
    for _ in 1:iterations
        fill!(shift, 0)
        foreach_point_neighbor(coordinates, coordinates, search;
                               parallelization_backend=SerialBackend()) do a, _, d, r
            iszero(r) && return
            W = kernel(smoothing_kernel, r, h)
            g = kernel_grad(smoothing_kernel, d, r, h)
            factor = volume * (weight_at_spacing + T(0.2) * (W / W0)^4)
            for i in 1:NDIMS
                shift[i, a] += factor * g[i]
            end
        end
        # A shared limit preserves the balance of the pairwise shifts.
        max_shift = maximum(abs, shift; init=zero(T))
        iszero(max_shift) && break
        step_size = min(nominal_step, T(0.1) * dx / max_shift)
        coordinates .= wrap.(coordinates .- step_size .* shift, box.min_corner, box.size)
        PointNeighbors.update!(search, coordinates, coordinates)
    end
    return coordinates
end
