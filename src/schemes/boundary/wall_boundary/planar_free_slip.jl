"""
    PlanarFreeSlip(; axis, lower, upper, reflect_viscosity=true, dynamic_mass=false,
                   reflect_continuity=false, reflect_edac=false, reflect_diffusion=false,
                   limit_normal_shift=false, reflect_summation=false)

Optional `free_slip` treatment for one [`WallBoundarySystem`](@ref) containing
both stationary faces of a channel, normal to coordinate `axis`. `lower` and
`upper` are the physical planes, not the coordinates of the first dummy layer.
Use a single WCSPH or EDAC fluid, Adami pressure extrapolation, `viscosity=nothing`
on the dummy model and `ViscosityAdami` on the fluid. The channel must be wider
than two kernel radii. Supply sufficient padding in the normal direction if using
a periodic search box. The fluid must remain between the planes.

`reflect_viscosity` completes the fluid viscous stencil with images of the current
fluid particles. Only the normal component of the image velocity changes sign.
`dynamic_mass` is an experimental WCSPH summation-density option: preserve the
initial dummy volumes and predict their hydrodynamic masses from a reflected
fluid density sum at each RHS evaluation, before normal density reconstruction.
It can also be used alone with `reflect_viscosity=false`.
`reflect_summation` instead replaces the WCSPH fluid density sum and its Shepard
denominator with real and mirrored fluid contributions. It assumes an even density
extension and cannot be combined with `dynamic_mass`. Momentum still uses dummies.

`reflect_continuity` replaces the physical velocity divergence in `ContinuityDensity`.
`reflect_edac` independently replaces the compression term in EDAC pressure evolution.
`reflect_diffusion` uses even extensions for WCSPH density diffusion (Molteni-Colagrossi
or Ferrari) or EDAC pressure diffusion. These experimental options use the fluid
correction on a real-plus-image stencil. `limit_normal_shift` tapers the normal
component of the Sun shift to zero at either wall, before transport is evaluated.
"""
struct PlanarFreeSlip{T, ScalarStencil}
    axis::Int
    lower::T
    upper::T
    reflect_viscosity::Bool
    dynamic_mass::Bool
    reflect_continuity::Bool
    reflect_edac::Bool
    reflect_diffusion::Bool
    limit_normal_shift::Bool
    reflect_summation::Bool

    function PlanarFreeSlip(; axis::Integer, lower::Real, upper::Real,
                            reflect_viscosity=true, dynamic_mass=false,
                            reflect_continuity::Bool=false, reflect_edac::Bool=false,
                            reflect_diffusion::Bool=false, limit_normal_shift::Bool=false,
                            reflect_summation::Bool=false)
        lo, hi = promote(float(lower), float(upper))
        isfinite(lo) && isfinite(hi) && lo < hi ||
            throw(ArgumentError("invalid channel bounds"))
        axis > 0 || throw(ArgumentError("axis must be positive"))
        reflect_summation && dynamic_mass &&
            throw(ArgumentError("choose reflected summation or dynamic dummy mass, not both"))
        # Compile out the scalar path for viscosity-only walls without specializing
        # the fluid kernels on every combination of optional terms.
        scalar_stencil = reflect_continuity || reflect_edac || reflect_diffusion
        return new{typeof(lo), scalar_stencil}(axis, lo, hi, reflect_viscosity,
                                               dynamic_mass,
                                               reflect_continuity, reflect_edac,
                                               reflect_diffusion,
                                               limit_normal_shift, reflect_summation)
    end
end

function setup_free_slip(slip::PlanarFreeSlip, ic, model, motion, cache)
    isnothing(motion) &&
    model isa BoundaryModelDummyParticles{<:AdamiPressureExtrapolation} &&
    isnothing(model.viscosity) ||
        throw(ArgumentError("PlanarFreeSlip requires stationary Adami dummy walls without no-slip viscosity"))
    slip.axis <= ndims(model) || throw(ArgumentError("invalid free-slip axis"))
    ndims(ic) == ndims(model) ||
        throw(ArgumentError("incompatible wall and kernel dimensions"))
    T = eltype(model.pressure)
    planes = PlanarFreeSlip(; slip.axis, lower=T(slip.lower), upper=T(slip.upper),
                            slip.reflect_viscosity, slip.dynamic_mass,
                            slip.reflect_continuity,
                            slip.reflect_edac, slip.reflect_diffusion,
                            slip.limit_normal_shift, slip.reflect_summation)
    x = view(ic.coordinates, planes.axis, :)
    any(<=(planes.lower), x) && any(>=(planes.upper), x) &&
    all(z -> z <= planes.lower || z >= planes.upper, x) ||
        throw(ArgumentError("expected dummy particles outside both free-slip planes"))
    cache = (; cache..., free_slip=planes)
    if planes.dynamic_mass
        haskey(model.cache, :prediction_fallback_density) ||
            throw(ArgumentError("dynamic mass requires a boundary equation of state"))
        # A model's mass normally aliases the user's initial condition. Never write to it.
        volume = model.hydrodynamic_mass ./ model.cache.prediction_fallback_density
        all(x -> isfinite(x) && x > 0, volume) ||
            throw(ArgumentError("invalid dummy volumes"))
        cache = (; cache..., reference_volume=volume)
        model = @set model.hydrodynamic_mass = copy(model.hydrodynamic_mass)
    end
    return model, cache
end

function check_free_slip(wall, systems)
    fluid = findfirst(s -> s isa
                           Union{WeaklyCompressibleSPHSystem, EntropicallyDampedSPHSystem},
                      systems)
    length(systems) == 2 && !isnothing(fluid) ||
        throw(ArgumentError("PlanarFreeSlip requires a single WCSPH or EDAC fluid and one wall system"))
    f = systems[fluid]
    slip = wall.cache.free_slip
    ndims(f) == ndims(wall) ||
        throw(ArgumentError("incompatible fluid and wall dimensions"))
    isnothing(f.buffer) ||
        throw(ArgumentError("PlanarFreeSlip does not support fluid buffers"))
    check_slip_geometry(slip, f)
    if slip.reflect_viscosity && !(f.viscosity isa Union{Nothing, ViscosityAdami})
        throw(ArgumentError("reflected viscosity requires ViscosityAdami"))
    end
    if slip isa PlanarFreeSlip && slip.dynamic_mass &&
       !(f isa WeaklyCompressibleSPHSystem && f.density_calculator isa SummationDensity)
        throw(ArgumentError("dynamic mass requires WCSPH with SummationDensity"))
    end
    if slip isa PlanarFreeSlip && slip.reflect_summation &&
       !(f isa WeaklyCompressibleSPHSystem && f.density_calculator isa SummationDensity &&
         correction_density(f.correction) isa Union{Nothing, ShepardKernelCorrection})
        throw(ArgumentError("reflected summation requires WCSPH summation with optional Shepard density correction"))
    end
    if slip.reflect_continuity && !(f.density_calculator isa ContinuityDensity)
        throw(ArgumentError("reflect_continuity requires ContinuityDensity"))
    end
    if slip.reflect_edac && !(f isa EntropicallyDampedSPHSystem)
        throw(ArgumentError("reflect_edac requires EDAC pressure evolution"))
    end
    if slip.reflect_diffusion && f isa WeaklyCompressibleSPHSystem
        f.density_calculator isa ContinuityDensity &&
        density_diffusion(f) isa
        Union{DensityDiffusionMolteniColagrossi, DensityDiffusionFerrari} ||
            throw(ArgumentError("reflected WCSPH diffusion requires continuity density and Molteni-Colagrossi or Ferrari diffusion"))
    end
    if slip.limit_normal_shift &&
       !(shifting_technique(f) isa Union{Nothing, ParticleShiftingTechnique})
        throw(ArgumentError("limit_normal_shift requires Sun particle shifting"))
    end
    model = wall.boundary_model
    if slip isa PlanarFreeSlip && slip.dynamic_mass &&
       model.state_equation != system_state_equation(f)
        throw(ArgumentError("dynamic mass requires matching state equations"))
    end
    model.smoothing_kernel == system_smoothing_kernel(f) &&
    model.smoothing_length == initial_smoothing_length(f) ||
        throw(ArgumentError("PlanarFreeSlip requires matching fluid and wall kernels and smoothing lengths"))
end

function check_slip_geometry(slip::PlanarFreeSlip, fluid)
    all(z -> slip.lower <= z <= slip.upper,
        view(fluid.initial_condition.coordinates, slip.axis, :)) ||
        throw(ArgumentError("initial fluid particles must lie between the slip planes"))
    slip.upper - slip.lower > 2 * compact_support(fluid, fluid) ||
        throw(ArgumentError("channel width must exceed two kernel radii"))
end

@inline predict_dummy_mass!(system, u_ode, semi) = nothing

@inline function predict_dummy_mass!(wall::WallBoundarySystem, u_ode, semi)
    haskey(wall.cache, :reference_volume) || return nothing
    foreach_system(semi) do fluid
        fluid isa WeaklyCompressibleSPHSystem || return
        has_system_interaction(fluid, wall, semi) || return
        @trixi_timeit timer() "predict dummy mass" reflected_mass!(wall, fluid, u_ode, semi)
    end
    return nothing
end

function reflected_mass!(wall, fluid, u_ode, semi)
    slip = wall.cache.free_slip
    model = wall.boundary_model
    radius = compact_support(fluid, fluid)
    x = current_coordinates(wrap_u(u_ode, fluid, semi), fluid)
    backend = semi.parallelization_backend
    search = get_neighborhood_search(fluid, fluid, semi)
    # Scratch space until the normal summation pass. Only fluid particles within
    # one support radius can contribute to the projection below. Use real + image
    # fluid masses, never a previous wall mass, to break the circular dependency.
    predicted = fluid.cache.density
    @threaded semi for a in each_integrated_particle(fluid)
        z = @inbounds x[slip.axis, a]
        plane = nearest_plane(slip, z)
        abs(z - plane) >= radius && return
        predicted[a] = mapreduce_neighbor(+, x, x, search, backend, a;
                                          init=zero(eltype(fluid))) do i, b, d, r
            image_r = norm(image_offset(d, slip.axis, z, plane))
            return hydrodynamic_mass(fluid, b) * (smoothing_kernel(fluid, r, i) +
                    smoothing_kernel(fluid, image_r, i))
        end
    end
    # Kernel-weighted extrapolation onto the stationary wall quadrature points.
    # Unsupported outer layers revert to their own initial density every time.
    wall_search = get_neighborhood_search(wall, fluid, semi)
    @threaded semi for a in eachparticle(wall)
        init = zero(SVector{2, eltype(fluid)})
        sums = mapreduce_neighbor(+, wall.coordinates, x, wall_search, backend, a;
                                  init) do i, b, d, r
            r >= radius && return init
            z = x[slip.axis, b]
            abs(z - nearest_plane(slip, z)) >= radius && return init
            weight = smoothing_kernel(fluid, r, b)
            return SVector(weight * predicted[b], weight)
        end
        rho = sums[2] > 0 ? sums[1] / sums[2] : model.cache.prediction_fallback_density[a]
        model.hydrodynamic_mass[a] = wall.cache.reference_volume[a] * rho
    end
    return nothing
end

@inline reflect_component(x, axis) = setindex(x, -x[axis], axis)

@inline function nearest_plane(slip, z)
    return z - slip.lower < slip.upper - z ? slip.lower : slip.upper
end

# Tangential components of d already include any minimum-image correction. The
# real neighbor is never farther away than its image, so the existing fluid
# search suffices, including b == a (whose reflected distance can be nonzero).
@inline function image_offset(d, axis, z, plane)
    return setindex(d, 2 * (z - plane) - d[axis], axis)
end

@inline function image_target(slip::PlanarFreeSlip, x, a, fluid)
    z = @inbounds x[slip.axis, a]
    plane = nearest_plane(slip, z)
    return (; z, plane, distance=abs(z - plane))
end

@inline function image_pair(slip::PlanarFreeSlip, target, x, b, d, radius)
    offset = image_offset(d, slip.axis, target.z, target.plane)
    return (; offset, distance=norm(offset), reflection=slip.axis,
            volume_factor=one(eltype(d)))
end

@inline reflect_vector(v, axis::Int) = reflect_component(v, axis)
@inline image_velocity(v, image, target) = reflect_vector(v, image.reflection)
@inline reflected_search(slip, semi, search) = search
@inline initialize_image_search!(wall, semi) = nothing
@inline update_image_search!(wall, v, u, semi) = nothing
@inline update_slip_frame!(system, slip) = nothing

# Only the two system orders accepted by check_free_slip can have a slip wall.
@inline planar_wall(systems) = nothing
@inline function planar_wall(systems::Tuple{<:WallBoundarySystem, <:AbstractFluidSystem})
    return get(first(systems).cache, :free_slip, nothing)
end

@inline function planar_wall(systems::Tuple{<:AbstractFluidSystem, <:WallBoundarySystem})
    return get(last(systems).cache, :free_slip, nothing)
end

@inline function planar_slip(semi)
    return hasproperty(semi, :systems) ? planar_wall(semi.systems) : nothing
end

@inline scalar_stencil(slip) = nothing
@inline scalar_stencil(slip::PlanarFreeSlip{T, true}) where {T} = slip

@inline add_reflected_viscosity!(dv, v, u, fluid, neighbor, semi, particles) = dv

function add_reflected_viscosity!(dv, v, u, fluid, wall::WallBoundarySystem, semi,
                                  particles)
    haskey(wall.cache, :free_slip) || return dv
    slip = wall.cache.free_slip
    viscosity = fluid.viscosity
    slip.reflect_viscosity && !isnothing(viscosity) || return dv
    if uses_quadratic_viscosity(slip)
        return add_quadratic_viscosity!(dv, v, u, fluid, semi, particles, slip,
                                        viscosity.nu)
    end
    x = current_coordinates(u, fluid)
    backend = semi.parallelization_backend
    search = reflected_search(slip, semi, get_neighborhood_search(fluid, fluid, semi))
    radius = compact_support(fluid, fluid)
    h = initial_smoothing_length(fluid)
    @threaded semi for a in particles
        target = image_target(slip, x, a, fluid)
        target.distance >= radius && return
        va = current_velocity(v, fluid, a)
        ma = hydrodynamic_mass(fluid, a)
        ra = current_density(v, fluid, a)
        acc = mapreduce_neighbor(+, x, x, search, backend, a; init=zero(va)) do i, b, d, r
            image = image_pair(slip, target, x, b, d, radius)
            isnothing(image) && return zero(va)
            (; offset, distance, reflection) = image
            (distance >= radius || distance < almostzero(h)) && return zero(va)
            vb = reflected_image_velocity(slip, current_velocity(v, fluid, b), image,
                                          target, x, b)
            grad = smoothing_kernel_grad(fluid, offset, distance, i)
            if has_asymmetric_gradient(system_correction(fluid))
                # Evaluate b's gradient in its real frame, then reflect the result.
                gb = smoothing_kernel_grad(fluid, reflect_vector(-offset, reflection),
                                           distance, b)
                grad = (grad - reflect_vector(gb, reflection)) / 2
            end
            mb = hydrodynamic_mass(fluid, b)
            # With a sampled curvature map the Jacobian is a quadrature
            # multiplier, not a change to the volume in Adami's pair coefficient.
            # Preserve the established mass treatment for analytic radial images.
            sampled = hasproperty(image, :tangent_map)
            return add_dv_adami_viscosity(zero(va), h, offset, distance, grad, ma,
                                          sampled ? mb : image.volume_factor * mb,
                                          ra,
                                          current_density(v, fluid, b),
                                          va - vb, viscosity.nu, viscosity.nu,
                                          viscosity.epsilon,
                                          sampled ? image.volume_factor : one(ma))
        end
        for k in eachindex(acc)
            @inbounds dv[k, a] += acc[k]
        end
    end
    return dv
end
