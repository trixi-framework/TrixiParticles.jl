# A target in the wall band uses either the ordinary real + dummy operator or
# a complete real + image operator. Mask only the selected physical terms in
# BOTH ordinary pair loops. The fluid self-interaction adds their replacements
# once, independently of the order of systems. Shift transport remains active.
@inline function reflected_terms(::Nothing, x, a, fluid)
    return (active=false, continuity=false, edac=false, diffusion=false)
end

@inline function reflected_terms(slip::Union{PlanarFreeSlip, FreeSlip}, x, a, fluid)
    near = image_target(slip, x, a, fluid).distance < compact_support(fluid, fluid)
    continuity = near && slip.reflect_continuity
    edac = near && slip.reflect_edac
    diffusion = near && slip.reflect_diffusion
    return (; active=continuity || edac || diffusion, continuity, edac, diffusion)
end

# The momentum cache includes stationary dummies. A reflected scalar operator
# must reproduce affine fields even after particles move away from that lattice.
# Supply its own local moments to the existing corrected kernel implementation.
struct ImageMoments{M, V, T}
    matrix::M
    gamma::V
    coefficient::T
end

@inline correction_matrix(m::ImageMoments, particle) = m.matrix
@inline dw_gamma(m::ImageMoments, particle) = m.gamma
@inline kernel_correction_coefficient(m::ImageMoments, particle) = m.coefficient

@inline function image_moment_pair(kernel_, h, d, r, volume, normalized)
    g = volume * kernel_grad(kernel_, d, r, h)
    B = -g * permutedims(d)
    normalized || return (B,)
    w = volume * kernel(kernel_, r, h)
    return B, w, g, w * d
end

@inline function image_moments(fluid, v, x, search, backend, a, slip, target, correction)
    isnothing(correction) && return nothing
    kernel_ = system_smoothing_kernel(fluid)
    h = smoothing_length(fluid, a)
    radius = compact_support(kernel_, h)
    T = eltype(fluid)
    mat = zero(SMatrix{ndims(fluid), ndims(fluid), T})
    vec = zero(SVector{ndims(fluid), T})
    normalized = correction isa Union{KernelCorrection, MixedKernelGradientCorrection}
    init = normalized ? (mat, zero(T), vec, vec) : (mat,)
    sums = mapreduce_neighbor((p, q) -> map(+, p, q), x, x, search, backend, a;
                              init) do i, b, d, r
        volume = hydrodynamic_mass(fluid, b) / current_density(v, fluid, b)
        # Include the real self weight in kernel normalization, even for zero gradient.
        real = r < radius ? image_moment_pair(kernel_, h, d, r, volume, normalized) : init
        image = image_pair(slip, target, x, b, d, radius)
        (isnothing(image) || image.distance >= radius) && return real
        mirrored = image_moment_pair(kernel_, h, image.offset, image.distance,
                                     image.volume_factor*volume, normalized)
        return map(+, real, mirrored)
    end
    B = sums[1]
    c, gamma = one(T), vec
    if normalized && isfinite(sums[2]) && sums[2] > sqrt(eps(T))
        c = sums[2]
        gamma = sums[3] / c
        B = (B + gamma * permutedims(sums[4])) / c
    end
    L = correction isa KernelCorrection ? one(B) : invert_correction_moment(B)
    return ImageMoments(L, gamma, c)
end

@inline function planar_scalar_pair(fluid, v, a, b, va, vb, ra, rb, mb, d, r, moments, slip)
    h = smoothing_length(fluid, a)
    grad = corrected_kernel_grad(system_smoothing_kernel(fluid), d, r, h,
                                 system_correction(fluid), moments, a)
    volume = mb / rb
    compression = (ra * volume) * dot(va - vb, grad)
    diffusion = zero(ra)
    if slip.reflect_diffusion && r >= almostzero(h)
        if fluid isa EntropicallyDampedSPHSystem
            if !iszero(fluid.nu_edac)
                dp = current_pressure(v, fluid, a) - current_pressure(v, fluid, b)
                diffusion = edac_diffusion_rate(h, fluid.nu_edac,
                                                hydrodynamic_mass(fluid, a),
                                                volume, ra, rb, dp, d, r, grad)
            end
        else
            diffusion = add_density_diffusion(diffusion, density_diffusion(fluid), fluid,
                                              a, b, d, r, mb, ra, rb, grad)
        end
    end
    return SVector(compression, diffusion)
end

function add_planar_rates!(dv, v, x, fluid, search, backend, a,
                           slip::Union{PlanarFreeSlip, FreeSlip})
    target = image_target(slip, x, a, fluid)
    moments = image_moments(fluid, v, x, search, backend, a, slip, target,
                            system_correction(fluid))
    va = current_velocity(v, fluid, a)
    ra = current_density(v, fluid, a)
    radius = compact_support(fluid, fluid)
    init = zero(SVector{2, eltype(fluid)})
    sums = mapreduce_neighbor(+, x, x, search, backend, a; init) do i, b, d, r
        vb = current_velocity(v, fluid, b)
        rb = current_density(v, fluid, b)
        mb = hydrodynamic_mass(fluid, b)
        real = r < radius ?
               planar_scalar_pair(fluid, v, i, b, va, vb, ra, rb, mb, d, r,
                                  moments, slip) : init
        image = image_pair(slip, target, x, b, d, radius)
        (isnothing(image) || image.distance >= radius) && return real
        velocity = reflected_image_velocity(slip, vb, image, target, x, b)
        mirrored = planar_scalar_pair(fluid, v, i, b, va, velocity, ra, rb,
                                      mb*image.volume_factor,
                                      image.offset, image.distance, moments, slip)
        return real + mirrored
    end
    compression, diffusion = sums
    if slip.reflect_continuity
        @inbounds dv[end, a] += compression
    end
    if fluid isa EntropicallyDampedSPHSystem
        # Scale twice, as in edac_pressure_rate, to avoid forming c² in low precision.
        c = fluid.sound_speed
        rate = slip.reflect_edac ? c * (c * compression) : zero(compression)
        @inbounds dv[ndims(fluid) + 1, a] += rate + diffusion
    elseif slip.reflect_diffusion
        @inbounds dv[end, a] += diffusion
    end
    return nothing
end

function limit_planar_shift!(system, u, semi, slip::FreeSlip)
    slip.limit_normal_shift || return nothing
    x = current_coordinates(u, system)
    radius = compact_support(system, system)
    @threaded semi for a in each_integrated_particle(system)
        state = image_target(slip, x, a, system)
        if state.distance < radius
            shift = extract_svector(system.cache.delta_v, system, a)
            factor = clamp(state.distance/radius, 0, 1)-1
            correction = factor*dot(shift, state.normal)*state.normal
            for i in eachindex(correction)
                @inbounds system.cache.delta_v[i, a] += correction[i]
            end
        end
    end
    return nothing
end

@inline limit_planar_shift!(system, u, semi, ::Nothing) = nothing

function limit_planar_shift!(system, u, semi, slip::PlanarFreeSlip)
    slip.limit_normal_shift || return nothing
    x = current_coordinates(u, system)
    radius = compact_support(system, system)
    @threaded semi for a in each_integrated_particle(system)
        z = @inbounds x[slip.axis, a]
        distance = abs(z - nearest_plane(slip, z))
        if distance < radius
            @inbounds system.cache.delta_v[slip.axis, a] *= distance / radius
        end
    end
    return nothing
end
