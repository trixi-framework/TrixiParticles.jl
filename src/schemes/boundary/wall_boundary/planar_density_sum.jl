@inline uses_reflected_summation(::Nothing) = false
@inline uses_reflected_summation(slip::PlanarFreeSlip) = slip.reflect_summation

@inline density_weight(mass, ::Nothing, particle) = mass
@inline density_weight(mass, raw_density, particle) = mass / raw_density[particle]

# The image contributes the same mass and raw density (thus volume) as its
# source particle. All raw densities are available before Shepard assembly.
function reflected_density_sum!(out, fluid, coords, semi, slip, raw_density)
    search = get_neighborhood_search(fluid, fluid, semi)
    backend = semi.parallelization_backend
    radius = compact_support(fluid, fluid)
    @threaded semi for a in each_integrated_particle(fluid)
        z = @inbounds coords[slip.axis, a]
        plane = nearest_plane(slip, z)
        near_wall = abs(z - plane) < radius
        out[a] = mapreduce_neighbor(+, coords, coords, search, backend, a;
                                    init=zero(eltype(out))) do i, b, d, r
            w = smoothing_kernel(fluid, r, i)
            if near_wall
                image_r = norm(image_offset(d, slip.axis, z, plane))
                w += smoothing_kernel(fluid, image_r, i)
            end
            return density_weight(hydrodynamic_mass(fluid, b), raw_density, b) * w
        end
    end
    return out
end
