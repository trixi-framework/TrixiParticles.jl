# Only the two system orders accepted by check_free_slip can have a slip wall.
@inline function planar_compression(semi)
    return hasproperty(semi, :systems) ? reflected_compression(semi.systems) : nothing
end

@inline reflected_compression(systems) = nothing
@inline function reflected_compression(systems::Tuple{<:WallBoundarySystem,
                                                      <:AbstractFluidSystem})
    return compression_stencil(get(first(systems).cache, :free_slip, nothing))
end

@inline function reflected_compression(systems::Tuple{<:AbstractFluidSystem,
                                                      <:WallBoundarySystem})
    return compression_stencil(get(last(systems).cache, :free_slip, nothing))
end

@inline compression_stencil(slip) = nothing
@inline compression_stencil(slip::PlanarFreeSlip{T, true}) where {T} = slip

@inline function active_compression(::Nothing, coords, particle, fluid)
    return (continuity=false, edac=false)
end

@inline function active_compression(slip::Union{PlanarFreeSlip, FreeSlip}, coords, particle,
                                    fluid)
    near = image_target(slip, coords, particle, fluid).distance <
           compact_support(fluid, fluid)
    return (continuity=near && slip.reflect_continuity, edac=near && slip.reflect_edac)
end

# The fixed dummy stencil used for momentum generally differs from the current
# fluid and image positions. Supply separate, local moments to the existing
# corrected kernel implementation to retain affine reproduction where applicable.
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
        r >= radius && return init
        volume = hydrodynamic_mass(fluid, b) / current_density(v, fluid, b)
        # The real self weight contributes to kernel normalization.
        real = image_moment_pair(kernel_, h, d, r, volume, normalized)
        offset = image_displacement(slip, target, d)
        distance = norm(offset)
        distance >= radius && return real
        image = image_moment_pair(kernel_, h, offset, distance, volume, normalized)
        return map(+, real, image)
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

function add_reflected_compression!(dv, v, x, fluid, search, backend, a, slip, terms)
    target = image_target(slip, x, a, fluid)
    correction = system_correction(fluid)
    moments = image_moments(fluid, v, x, search, backend, a, slip, target, correction)
    va = current_velocity(v, fluid, a)
    ra = current_density(v, fluid, a)
    kernel_ = system_smoothing_kernel(fluid)
    h = smoothing_length(fluid, a)
    radius = compact_support(kernel_, h)
    # This replaces physical compression in both ordinary pair loops. Add it
    # once in the fluid self-interaction, independent of system ordering.
    rate = mapreduce_neighbor(+, x, x, search, backend, a; init=zero(ra)) do i, b, d, r
        r >= radius && return zero(ra)
        vb = current_velocity(v, fluid, b)
        volume = hydrodynamic_mass(fluid, b) / current_density(v, fluid, b)
        grad = corrected_kernel_grad(kernel_, d, r, h, correction, moments, i)
        real = (ra * volume) * dot(va - vb, grad)
        offset = image_displacement(slip, target, d)
        distance = norm(offset)
        distance >= radius && return real
        grad_image = corrected_kernel_grad(kernel_, offset, distance, h, correction,
                                           moments, i)
        image = (ra * volume) *
                dot(va - reflected_velocity(slip, vb, target, x, b), grad_image)
        return real + image
    end
    if terms.continuity
        @inbounds dv[end, a] += rate
    end
    if fluid isa EntropicallyDampedSPHSystem && terms.edac
        c = fluid.sound_speed
        @inbounds dv[ndims(fluid) + 1, a] += c * (c * rate)
    end
    return nothing
end
