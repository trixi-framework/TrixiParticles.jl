# Pressure-only adapter for the fixed-ghost MLS stencil in PR #1320 at
# 16e4b750ae2c9dc87623daa5b23c5d821ddad396. Retain the current Adami model type
# so that replacing the reconstruction does not change the pressure force law.
# This harness is for stationary planar channels on the serial CPU backend.
struct MarroneGhosts{M}
    coordinates::M
    support::Vector{Int}
    affine::Vector{Bool}
end

function prepare_marrone(model, boundary)
    x = copy(boundary.coordinates)
    for a in axes(x, 2)
        plane = x[2, a] < 0.5 ? 0.0 : 1.0
        x[2, a] = 2plane - x[2, a]
    end
    ghosts = MarroneGhosts(x, zeros(Int, size(x, 2)), fill(false, size(x, 2)))
    cache = (; ghosts, model.cache...)
    return BoundaryModelDummyParticles(model.pressure, model.hydrodynamic_mass,
                                       model.state_equation, model.density_calculator,
                                       model.smoothing_kernel, model.smoothing_length,
                                       model.viscosity, model.correction, cache,
                                       TP.clip_negative_pressure(model))
end

function marrone_coefficients(moment::TP.SMatrix{N, N, T}) where {N, T}
    unit = SVector{N, T}(ntuple(i -> i == 1 ? one(T) : zero(T), N))
    volume = moment[1, 1]
    volume > eps(T) || return zero(unit), false
    normalized_moment = moment / volume
    # Same determinant cutoff, Shepard fallback and empty-stencil result as #1320.
    if abs(TP.det(normalized_moment)) > sqrt(eps(T))
        coefficients = TP.inv(normalized_moment) * unit / volume
        all(isfinite, coefficients) && return coefficients, true
    end
    return unit / volume, false
end

# Specialize the extrapolation on the study-owned cache entry only. This hook
# runs during both provisional and final wall-density updates where applicable.
function TP.extrapolate_boundary_pressure!(model::BoundaryModelDummyParticles{DC, SE, CLIP,
                                                                              T, VEC, K,
                                                                              VISC, COR, C},
                                           wall, v, u, v_ode, u_ode, semi,
                                           ::Nothing) where
    {DC, SE, CLIP, T, VEC, K, VISC, COR, Keys,
     C <: NamedTuple{Keys, <:Tuple{MarroneGhosts, Vararg{Any}}}}
    (; ghosts, volume) = model.cache
    fluid = first(semi.systems)
    vf = TP.wrap_v(v_ode, fluid, semi)
    coords = TP.current_coordinates(TP.wrap_u(u_ode, fluid, semi), fluid)
    search = TP.get_neighborhood_search(wall, fluid, semi)
    backend = semi.parallelization_backend
    wall_coords = TP.current_coordinates(u, wall)
    h = model.smoothing_length
    init = (zero(TP.SMatrix{3, 3, T}), zero(SVector{3, T}), 0)
    for a in TP.eachparticle(wall)
        # #1320 transfers pressure from ghost to dummy using this acceleration
        # correction, not the dummy-to-fluid displacement used by Adami.
        offset = TP.extract_svector(wall_coords, wall, a) -
                 TP.extract_svector(ghosts.coordinates, wall, a)
        acceleration = TP.acceleration_source(fluid) - TP.current_acceleration(wall, a)
        moment, rhs,
        support = TP.mapreduce_neighbor((p, q) -> map(+, p, q),
                                        ghosts.coordinates, coords, search,
                                        backend, a; init) do i, b, d, r
            density = TP.current_density(vf, fluid, b)
            iszero(density) && return init
            w = TP.smoothing_kernel(model, r, a) * TP.hydrodynamic_mass(fluid, b) / density
            iszero(w) && return init
            basis = SVector(one(T), -d[1] / h, -d[2] / h)
            p = TP.current_pressure(vf, fluid, b) + density * dot(acceleration, offset)
            return w * basis * permutedims(basis), w * p * basis, 1
        end
        coeff, affine = marrone_coefficients(moment)
        # Adami's common normalization expects a weighted sum. The MLS result
        # is already normalized, so retain it with unit weight when supported.
        model.pressure[a] = dot(coeff, rhs)
        volume[a] = support > 0 ? one(T) : zero(T)
        ghosts.support[a] = support
        ghosts.affine[a] = affine
    end
    return model
end
