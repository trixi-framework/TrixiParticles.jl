using Random: MersenneTwister

# Geometric relaxation for a filled periodic Taylor–Green box. It uses neither
# the flow velocity nor the density estimator. Sample the physical fields *after*
# relaxation, so all methods at a given resolution and seed start on the same cloud.
function tgv_relax!(coordinates, dx, seed; iterations=400, box_length=1.0)
    rng = MersenneTwister(seed)
    coordinates .+= 0.3dx .* (2 .* rand(rng, size(coordinates)...) .- 1)
    coordinates .= mod.(coordinates, box_length)
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[box_length, box_length])
    # A periodic grid search needs at least three cells per dimension. Coarse
    # examples can still relax the same cloud with a direct neighbor search.
    search_radius = 2h
    search = if 3search_radius > box_length
        TrixiParticles.TrivialNeighborhoodSearch{2}(; search_radius, periodic_box=box,
                                                    eachpoint=axes(coordinates, 2))
    else
        GridNeighborhoodSearch{2}(; search_radius, periodic_box=box,
                                  n_points=size(coordinates, 2))
    end
    TrixiParticles.PointNeighbors.initialize!(search, coordinates, coordinates)
    shift = similar(coordinates)
    Wdx = TrixiParticles.kernel(kernel, dx, h)
    for _ in 1:iterations
        fill!(shift, 0)
        TrixiParticles.foreach_point_neighbor(coordinates, coordinates, search;
                                              parallelization_backend=SerialBackend()) do a,
                                                                                          b,
                                                                                          d,
                                                                                          r
            iszero(r) && return
            W = TrixiParticles.kernel(kernel, r, h)
            g = TrixiParticles.kernel_grad(kernel, d, r, h)
            factor = dx^2 * (1 + 0.2 * (W / Wdx)^4)
            shift[1, a] += factor * g[1]
            shift[2, a] += factor * g[2]
        end
        coordinates .= mod.(coordinates .- (0.2 * h^2) .* shift, box_length)
        TrixiParticles.PointNeighbors.update!(search, coordinates, coordinates)
    end
    return coordinates
end
