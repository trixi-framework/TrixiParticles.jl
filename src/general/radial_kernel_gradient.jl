# The kernel gradient of a radially symmetric kernel is `∇W_ab = factor * r_ab`
# with a scalar `factor` and `r_ab = r_a - r_b`.
# Most terms of the SPH equations are scalar multiples of `∇W_ab` or contain scalar
# products with `∇W_ab`, which are cheaper to compute with the scalar factor, e.g.,
# `factor1 * ∇W_ab + factor2 * ∇W_ab = (factor1 + factor2) * ∇W_ab`.
# Each term is only multiplied by `r_ab` once, when it is added to a vector.
# This allows for the pair interaction loop to be written assuming that the kernel gradient
# is a vector, while the compiled code uses cheaper scalar operations whenever possible.
#
# All functions using a kernel gradient work with both a `RadialKernelGradient` and an
# `SVector`, which is used for corrected kernel gradients that are not radially symmetric.
# All operations that are not defined below convert the kernel gradient to an `SVector`.
# Use `vector` to convert a kernel gradient to an `SVector` explicitly.
struct RadialKernelGradient{T, V}
    factor   :: T
    pos_diff :: V
end

@inline function vector(grad_kernel::RadialKernelGradient)
    return grad_kernel.factor * grad_kernel.pos_diff
end
@inline vector(grad_kernel) = grad_kernel

@inline function Base.zero(grad_kernel::RadialKernelGradient)
    return RadialKernelGradient(zero(grad_kernel.factor), grad_kernel.pos_diff)
end

@inline function Base.getindex(grad_kernel::RadialKernelGradient, i)
    return grad_kernel.factor * grad_kernel.pos_diff[i]
end

@inline Base.length(grad_kernel::RadialKernelGradient) = length(grad_kernel.pos_diff)
@inline Base.eachindex(grad_kernel::RadialKernelGradient) = eachindex(grad_kernel.pos_diff)

# Scalar multiples only change the factor.
@inline function Base.:*(x::Number, grad_kernel::RadialKernelGradient)
    return RadialKernelGradient(x * grad_kernel.factor, grad_kernel.pos_diff)
end

@inline Base.:*(grad_kernel::RadialKernelGradient, x::Number) = x * grad_kernel
@inline Base.:-(grad_kernel::RadialKernelGradient) = -1 * grad_kernel

@inline function Base.:/(grad_kernel::RadialKernelGradient, x::Number)
    return RadialKernelGradient(grad_kernel.factor / x, grad_kernel.pos_diff)
end

# Sums of multiples of the kernel gradient of the same pair only add the factors.
# Note that both gradients must belong to the same pair of particles.
@inline function Base.:+(a::RadialKernelGradient, b::RadialKernelGradient)
    return RadialKernelGradient(a.factor + b.factor, a.pos_diff)
end

@inline function Base.:-(a::RadialKernelGradient, b::RadialKernelGradient)
    return RadialKernelGradient(a.factor - b.factor, a.pos_diff)
end

# All other operations use the kernel gradient as a vector.
@inline Base.:+(a::RadialKernelGradient, b::AbstractVector) = vector(a) + b
@inline Base.:+(a::AbstractVector, b::RadialKernelGradient) = a + vector(b)
@inline Base.:-(a::RadialKernelGradient, b::AbstractVector) = vector(a) - b
@inline Base.:-(a::AbstractVector, b::RadialKernelGradient) = a - vector(b)
@inline Base.:*(A::AbstractMatrix, b::RadialKernelGradient) = A * vector(b)

# Scalar products are scalar products with `pos_diff`.
@inline function LinearAlgebra.dot(x::AbstractVector, grad_kernel::RadialKernelGradient)
    return grad_kernel.factor * dot(x, grad_kernel.pos_diff)
end

@inline function LinearAlgebra.dot(grad_kernel::RadialKernelGradient, x::AbstractVector)
    return dot(x, grad_kernel)
end

# The scalar `(r_ab ⋅ ∇W_ab) / |r_ab|^2` (used by the density diffusion).
# For a radially symmetric kernel gradient `∇W_ab = factor * r_ab`, this is just `factor`,
# since `r_ab ⋅ r_ab = |r_ab|^2` cancels. This saves an expensive division.
@inline function radial_factor(grad_kernel::RadialKernelGradient, pos_diff, distance, h)
    return grad_kernel.factor
end

# Non-radially symmetric kernel gradients.
@inline function radial_factor(grad_kernel, pos_diff, distance, h)
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    # `clamp_distance` makes this safe for `distance == 0` and computes a zero result
    # in that case to avoid branching in the hot loop.
    return div_fast(dot(pos_diff, grad_kernel), clamp_distance(distance, h)^2)
end

# Like `smoothing_kernel_grad`, but returns a `RadialKernelGradient` when the kernel
# gradient is radially symmetric, that is, when the correction does not modify
# the kernel gradient.
@inline function smoothing_kernel_grad_radial(system, pos_diff, distance, particle)
    return corrected_kernel_grad_radial(system_smoothing_kernel(system), pos_diff,
                                        distance, smoothing_length(system, particle),
                                        system_correction(system), system, particle)
end

@inline function corrected_kernel_grad_radial(kernel, pos_diff, distance, h,
                                              correction, system, particle)
    return corrected_kernel_grad(kernel, pos_diff, distance, h, correction,
                                 system, particle)
end

# These corrections do not modify the kernel gradient, so the kernel gradient is
# radially symmetric.
@inline function corrected_kernel_grad_radial(kernel, pos_diff, distance, h,
                                              correction::Union{Nothing,
                                                                AkinciFreeSurfaceCorrection,
                                                                ShepardKernelCorrection},
                                              system, particle)
    return RadialKernelGradient(kernel_deriv_div_r(kernel, distance, h), pos_diff)
end
