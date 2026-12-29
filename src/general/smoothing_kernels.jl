abstract type AbstractSmoothingKernel{NDIMS} end

@inline Base.ndims(::AbstractSmoothingKernel{NDIMS}) where {NDIMS} = NDIMS

# Threshold for distances that are numerically zero, where `h` is the length scale
# of the coordinates (e.g., the smoothing length or the compact support).
# It is used in two ways:
# - As the lower bound of the divisor in `clamp_distance`, which makes the kernel functions
#   and other terms that divide by `distance` safe for zero distances.
# - As a threshold below which a `distance` is considered zero, e.g., to skip interactions
#   of a particle with itself in the surface tension and DEM models.
# Since the coordinates are in the order of `h`, `distance^2` is in the order of `h^2`,
# so the rounding error of `distance^2` is in the order of `eps(h^2) ≈ eps(typeof(h)) * h^2`.
# Hence, we consider `distance` almost zero if `distance^2 < eps(typeof(h)) * h^2`,
# or, equivalently, `distance < sqrt(eps(typeof(h))) * h`.
# Note that `sqrt(eps(h^2)) != eps(h)`.
# Since `sqrt(eps(typeof(h)))` is constant-propagated, this is only a multiplication
# and can be used inside hot loops without precomputing the threshold.
@inline almostzero(h) = sqrt(eps(typeof(h))) * h

# Divisor for terms that are divided by `distance` (or a power of it).
# Terms of the form `g(distance) * pos_diff` are analytically zero for `distance == 0`
# (for example, the kernel gradient between a particle and itself).
# Instead of checking for zero distances and discarding the result, we divide by
# a distance that is never smaller than `almostzero(h)` (see `almostzero`).
# Then, `g` is finite and the result is exactly zero, since `pos_diff` is exactly zero.
# This doesn't branch, so it can be used in SIMD-vectorized loops.
@inline function clamp_distance(distance, h)
    almostzero_ = almostzero(h)
    # `ifelse` compiles to a single `vmaxsd`, `max` needs extra instructions for `NaN`.
    return ifelse(distance < almostzero_, almostzero_, distance)
end

# All kernel functions below are safe for all `r >= 0`. They are zero outside of
# the compact support and don't divide by zero for `r == 0`.
@inline function kernel_grad(kernel, pos_diff, distance, h)
    # Since this is used as `kernel_deriv / distance * pos_diff`, we already divide by `r`
    # (or rather skip a multiplication by `r`) inside `kernel_deriv_div_r`
    # to save expensive divisions.
    return kernel_deriv_div_r(kernel, distance, h) * pos_diff
end

@inline function kernel_deriv(kernel, r::Real, h)
    return kernel_deriv_div_r(kernel, r, h) * r
end

# Kernel gradient with an explicit kernel and smoothing length `h`.
# `system` stores the correction values of `particle` (a system or a boundary model).
@inline function corrected_kernel_grad(kernel, pos_diff, distance, h, correction,
                                       system, particle)
    return kernel_grad(kernel, pos_diff, distance, h)
end

@inline function corrected_kernel_grad(kernel_, pos_diff, distance, h,
                                       ::KernelCorrection, system, particle)
    grad = (kernel_grad(kernel_, pos_diff, distance, h) .-
            kernel(kernel_, distance, h) * dw_gamma(system, particle)) /
           kernel_correction_coefficient(system, particle)

    # Outside of the compact support, `grad` is zero for valid correction values.
    # However, the correction values of a particle without any neighbors (not even itself,
    # e.g., when the interaction of a system with itself is disabled) are `0 / 0`.
    # The gradient of such a particle can still be queried by a system with a larger
    # compact support (e.g., for the asymmetric pressure acceleration), so we select zero
    # outside of the compact support instead of relying on the correction values.
    return ifelse(distance < compact_support(kernel_, h), grad, zero(grad))
end

@inline function corrected_kernel_grad(kernel, pos_diff, distance, h,
                                       corr::BlendedGradientCorrection, system,
                                       particle)
    (; blending_factor) = corr

    grad = kernel_grad(kernel, pos_diff, distance, h)
    return (1 - blending_factor) * grad +
           blending_factor * correction_matrix(system, particle) * grad
end

@inline function corrected_kernel_grad(kernel, pos_diff, distance, h,
                                       ::GradientCorrection, system, particle)
    grad = kernel_grad(kernel, pos_diff, distance, h)
    return correction_matrix(system, particle) * grad
end

@inline function corrected_kernel_grad(kernel, pos_diff, distance, h,
                                       ::MixedKernelGradientCorrection, system,
                                       particle)
    grad = corrected_kernel_grad(kernel, pos_diff, distance, h, KernelCorrection(),
                                 system, particle)
    return correction_matrix(system, particle) * grad
end

@doc raw"""
    GaussianKernel{NDIMS}()

Gaussian kernel given by
```math
W(r, h) = \frac{\sigma_d}{h^d} e^{-r^2/h^2}
```

where ``d`` is the number of dimensions and

- `` \sigma_2 = \frac{1}{\pi} `` for 2D,
- `` \sigma_3 = \frac{1}{\pi^{3/2}} `` for 3D.

This kernel function has an infinite support, but in practice,
it's often truncated at a certain multiple of ``h``, such as ``3h``.

In this implementation, the kernel is truncated at ``3h``,
so this kernel function has a compact support of ``[0, 3h]``.

The smoothing length is typically in the range ``[1.0\delta, 1.5\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).

Note:
This truncation makes this Kernel not conservative,
which is beneficial in regards to stability but makes it less accurate.
"""
struct GaussianKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@inline function kernel(kernel::GaussianKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv
    q2 = -q^2
    # Only use `@fastmath` for the exponential. Make sure not to apply `@fastmath` to `q^2`,
    # or it will translate to a generic power function instead of `q * q` (`literal_pow`)
    # due to a bug in Julia 1.12, see https://github.com/JuliaLang/julia/pull/60640.
    exp_q2 = @fastmath exp(q2)

    # This kernel is not zero at the end of the compact support, so we need to select zero.
    # We compare `r` with the compact support instead of `q` with `3`, so that rounding
    # errors in `q` can't move `r == compact_support(kernel, h)` inside of the support.
    return ifelse(r < compact_support(kernel, h),
                  normalization_factor(kernel, h_inv) * exp_q2, zero(q))
end

@inline function kernel_deriv_div_r(kernel::GaussianKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv
    q2 = -q^2
    # Only use `@fastmath` for the exponential. Make sure not to apply `@fastmath` to `q^2`,
    # or it will translate to a generic power function instead of `q * q` (`literal_pow`)
    # due to a bug in Julia 1.12, see https://github.com/JuliaLang/julia/pull/60640.
    exp_q2 = @fastmath exp(q2)

    # This kernel is not zero at the end of the compact support, so we need to select zero.
    # We compare `r` with the compact support instead of `q` with `3`, so that rounding
    # errors in `q` can't move `r == compact_support(kernel, h)` inside of the support.
    return ifelse(r < compact_support(kernel, h),
                  -2 * normalization_factor(kernel, h_inv) * exp_q2 * h_inv^2, zero(q))
end

@inline compact_support(::GaussianKernel, h) = 3 * h

@inline function normalization_factor(::GaussianKernel{2}, h_inv)
    return oftype(h_inv, 1 / pi) * h_inv^2
end

@inline function normalization_factor(::GaussianKernel{3}, h_inv)
    # 1 / (pi^1.5 * h^3)
    return oftype(h_inv, 0.17958712212516656) * h_inv^3
end

@doc raw"""
    SchoenbergCubicSplineKernel{NDIMS}()

Cubic spline kernel by [Schoenberg (1946)](@cite Schoenberg1946), given by
```math
    W(r, h) = \frac{1}{h^d} w(r/h)
```
with
```math
w(q) = \sigma \begin{cases}
    \frac{1}{4} (2 - q)^3 - (1 - q)^3   & \text{if } 0 \leq q < 1, \\
    \frac{1}{4} (2 - q)^3               & \text{if } 1 \leq q < 2, \\
    0                                   & \text{if } q \geq 2, \\
\end{cases}
```
where ``d`` is the number of dimensions and ``\sigma`` is a normalization constant given by
$\sigma =[\frac{2}{3}, \frac{10}{7 \pi}, \frac{1}{\pi}]$ in $[1, 2, 3]$ dimensions.

This kernel function has a compact support of ``[0, 2h]``.

For an overview of Schoenberg cubic, quartic and quintic spline kernels including
normalization factors, see [Price (2012)](@cite Price2012).
For an analytic formula for higher order Schoenberg kernels, see [Monaghan (1985)](@cite Monaghan1985).
The largest disadvantage of Schoenberg Spline Kernel is the rather non-smooth first derivative,
which can lead to increased noise compared to other kernel variants.

The smoothing length is typically in the range ``[1.1\delta, 1.3\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct SchoenbergCubicSplineKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@inline function kernel(kernel::SchoenbergCubicSplineKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support.
    # `ifelse` compiles to a single `vminsd`, `min` needs extra instructions for `NaN`.
    q = ifelse(q > 2, oftype(q, 2), q)

    result = 1 * (2 - q)^3 / 4 - (q < 1) * (1 - q)^3

    return normalization_factor(kernel, h_inv) * result
end

@inline function kernel_deriv_div_r(kernel::SchoenbergCubicSplineKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see above).
    q = ifelse(q > 2, oftype(q, 2), q)

    result = -3 * (2 - q)^2 / 4 + 3 * (q < 1) * (1 - q)^2
    kernel_deriv = normalization_factor(kernel, h_inv) * result * h_inv

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    # See `clamp_distance` for why this is safe for `r == 0`.
    return div_fast(kernel_deriv, clamp_distance(r, h))
end

@inline compact_support(::SchoenbergCubicSplineKernel, h) = 2 * h

@inline function normalization_factor(::SchoenbergCubicSplineKernel{1}, h_inv)
    return oftype(h_inv, 2 / 3) * h_inv
end

@inline function normalization_factor(::SchoenbergCubicSplineKernel{2}, h_inv)
    return oftype(h_inv, 10 / (pi * 7)) * h_inv^2
end

@inline function normalization_factor(::SchoenbergCubicSplineKernel{3}, h_inv)
    return oftype(h_inv, 1 / pi) * h_inv^3
end

@doc raw"""
    SchoenbergQuarticSplineKernel{NDIMS}()

Quartic spline kernel by [Schoenberg (1946)](@cite Schoenberg1946), given by
```math
    W(r, h) = \frac{1}{h^d} w(r/h)
```
with
```math
w(q) = \sigma \begin{cases}
    \left(5/2 - q \right)^4 - 5\left(3/2 - q \right)^4
    + 10\left(1/2 - q \right)^4 & \text{if } 0 \leq q < \frac{1}{2}, \\
    \left(5/2 - q \right)^4 - 5\left(3/2 - q \right)^4
    & \text{if } \frac{1}{2} \leq q < \frac{3}{2}, \\
    \left(5/2 - q \right)^4 & \text{if } \frac{3}{2} \leq q < \frac{5}{2}, \\
    0 & \text{if } q \geq \frac{5}{2},
\end{cases}
```
where ``d`` is the number of dimensions and ``\sigma`` is a normalization constant given by
$\sigma =[\frac{1}{24}, \frac{96}{1199 \pi}, \frac{1}{20\pi}]$ in $[1, 2, 3]$ dimensions.

This kernel function has a compact support of ``[0, 2.5h]``.

For an overview of Schoenberg cubic, quartic and quintic spline kernels including
normalization factors, see [Price (2012)](@cite Price2012).
For an analytic formula for higher order Schoenberg kernels, see [Monaghan (1985)](@cite Monaghan1985).

The largest disadvantage of Schoenberg Spline Kernel are the rather non-smooth first derivative,
which can lead to increased noise compared to other kernel variants.

The smoothing length is typically in the range ``[1.1\delta, 1.5\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct SchoenbergQuarticSplineKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

# Note that `floating_point_number^integer_literal` is lowered to `Base.literal_pow`.
# Currently, specializations reducing this to simple multiplications exist only up
# to a power of three, see
# https://github.com/JuliaLang/julia/blob/34934736fa4dcb30697ac1b23d11d5ad394d6a4d/base/intfuncs.jl#L327-L339
# By using the `@fastpow` macro, we are consciously trading off some precision in the result
# for enhanced computational speed by using simple multiplications for higher powers.
@fastpow @inline function kernel(kernel::SchoenbergQuarticSplineKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `SchoenbergCubicSplineKernel`).
    q = ifelse(q > 2.5f0, oftype(q, 2.5f0), q)

    # Note: using `5 // 2` here makes it 8x slower on GPUs for some reason
    q5_2 = 2.5f0 - q
    q3_2 = 1.5f0 - q
    q1_2 = 0.5f0 - q

    # Note: `q < 3 // 2` is not working on GPUs.
    # See https://github.com/JuliaGPU/CUDA.jl/issues/2681.
    result = q5_2^4 - 5 * (q < 1.5f0) * q3_2^4 + 10 * (q < 0.5f0) * q1_2^4

    return normalization_factor(kernel, h_inv) * result
end

@inline function kernel_deriv_div_r(kernel::SchoenbergQuarticSplineKernel,
                                    r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `SchoenbergCubicSplineKernel`).
    q = ifelse(q > 2.5f0, oftype(q, 2.5f0), q)

    # Note: using `5 // 2` here makes it 8x slower on GPUs for some reason
    q5_2 = 2.5f0 - q
    q3_2 = 1.5f0 - q
    q1_2 = 0.5f0 - q

    # Note: `q < 3 // 2` is not working on GPUs.
    # See https://github.com/JuliaGPU/CUDA.jl/issues/2681.
    result = -4 * q5_2^3 + 20 * (q < 1.5f0) * q3_2^3 - 40 * (q < 0.5f0) * q1_2^3

    kernel_deriv = normalization_factor(kernel, h_inv) * result * h_inv

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    # See `clamp_distance` for why this is safe for `r == 0`.
    return div_fast(kernel_deriv, clamp_distance(r, h))
end

@inline compact_support(::SchoenbergQuarticSplineKernel, h) = oftype(h, 5 / 2) * h

@inline function normalization_factor(::SchoenbergQuarticSplineKernel{1}, h_inv)
    return oftype(h_inv, 1 / 24) * h_inv
end

@inline function normalization_factor(::SchoenbergQuarticSplineKernel{2}, h_inv)
    return oftype(h_inv, 96 / (pi * 1199)) * h_inv^2
end

@inline function normalization_factor(::SchoenbergQuarticSplineKernel{3}, h_inv)
    return oftype(h_inv, 1 / (pi * 20)) * h_inv^3
end

@doc raw"""
    SchoenbergQuinticSplineKernel{NDIMS}()

Quintic spline kernel by [Schoenberg (1946)](@cite Schoenberg1946), given by
```math
    W(r, h) = \frac{1}{h^d} w(r/h)
```
with
```math
w(q) = \sigma \begin{cases}
    (3 - q)^5 - 6(2 - q)^5 + 15(1 - q)^5    & \text{if } 0 \leq q < 1, \\
    (3 - q)^5 - 6(2 - q)^5                  & \text{if } 1 \leq q < 2, \\
    (3 - q)^5                               & \text{if } 2 \leq q < 3, \\
    0                                       & \text{if } q \geq 3,
\end{cases}
```
where ``d`` is the number of dimensions and ``\sigma`` is a normalization constant given by
$\sigma =[\frac{1}{120}, \frac{7}{478 \pi}, \frac{1}{120\pi}]$ in $[1, 2, 3]$ dimensions.

This kernel function has a compact support of ``[0, 3h]``.

For an overview of Schoenberg cubic, quartic and quintic spline kernels including
normalization factors, see [Price (2012)](@cite Price2012).
For an analytic formula for higher order Schoenberg kernels, see [Monaghan (1985)](@cite Monaghan1985).

The largest disadvantage of Schoenberg Spline Kernel are the rather non-smooth first derivative,
which can lead to increased noise compared to other kernel variants.

The smoothing length is typically in the range ``[1.1\delta, 1.5\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct SchoenbergQuinticSplineKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@fastpow @inline function kernel(kernel::SchoenbergQuinticSplineKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `SchoenbergCubicSplineKernel`).
    q = ifelse(q > 3, oftype(q, 3), q)

    result = (3 - q)^5 - 6 * (q < 2) * (2 - q)^5 + 15 * (q < 1) * (1 - q)^5

    return normalization_factor(kernel, h_inv) * result
end

@fastpow @inline function kernel_deriv_div_r(kernel::SchoenbergQuinticSplineKernel,
                                             r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `SchoenbergCubicSplineKernel`).
    q = ifelse(q > 3, oftype(q, 3), q)

    result = -5 * (3 - q)^4 + 30 * (q < 2) * (2 - q)^4 -
             75 * (q < 1) * (1 - q)^4

    kernel_deriv = normalization_factor(kernel, h_inv) * result * h_inv

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    # See `clamp_distance` for why this is safe for `r == 0`.
    return div_fast(kernel_deriv, clamp_distance(r, h))
end

@inline compact_support(::SchoenbergQuinticSplineKernel, h) = 3 * h

@inline function normalization_factor(::SchoenbergQuinticSplineKernel{1}, h_inv)
    return oftype(h_inv, 1 / (120)) * h_inv
end

@inline function normalization_factor(::SchoenbergQuinticSplineKernel{2}, h_inv)
    return oftype(h_inv, 7 / (pi * 478)) * h_inv^2
end

@inline function normalization_factor(::SchoenbergQuinticSplineKernel{3}, h_inv)
    return oftype(h_inv, 1 / (pi * 120)) * h_inv^3
end

abstract type AbstractWendlandKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

# Compact support for all Wendland kernels
@inline compact_support(::AbstractWendlandKernel, h) = 2 * h

@doc raw"""
    WendlandC2Kernel{NDIMS}()

Wendland C2 kernel [Wendland1995](@cite), a piecewise polynomial function designed
to have compact support and to be twice continuously differentiable everywhere. Given by

```math
 W(r, h) = \frac{1}{h^d} w(r/h)
```

with

```math
w(q) = \sigma \begin{cases}
    (1 - q/2)^4 (2q + 1)  & \text{if } 0 \leq q < 2, \\
    0                     & \text{if } q \geq 2,
\end{cases}
```

where `` d `` is the number of dimensions and `` \sigma `` is a normalization factor dependent on the dimension.
The normalization factor `` \sigma `` is `` 40/7\pi `` in two dimensions or `` 21/2\pi `` in three dimensions.

This kernel function has a compact support of `` [0, 2h] ``.

For a detailed discussion on Wendland functions and their applications in SPH, see [Dehnen (2012)](@cite Dehnen2012).
The smoothness of these functions is also the largest disadvantage as they lose details at sharp corners.

The smoothing length is typically in the range ``[1.2\delta, 2\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct WendlandC2Kernel{NDIMS} <: AbstractWendlandKernel{NDIMS} end

@fastpow @inline function kernel(kernel::WendlandC2Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support.
    # `ifelse` compiles to a single `vminsd`, `min` needs extra instructions for `NaN`.
    q = ifelse(q > 2, oftype(q, 2), q)

    return normalization_factor(kernel, h_inv) * (1 - q / 2)^4 * (2 * q + 1)
end

@inline function kernel_deriv_div_r(kernel::WendlandC2Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see above).
    q = ifelse(q > 2, oftype(q, 2), q)

    return -5 * normalization_factor(kernel, h_inv) * (1 - q / 2)^3 * h_inv^2
end

@inline function normalization_factor(::WendlandC2Kernel{2}, h_inv)
    return oftype(h_inv, 7 / (4 * pi)) * h_inv^2
end
@inline function normalization_factor(::WendlandC2Kernel{3}, h_inv)
    return oftype(h_inv, 21 / (16 * pi)) * h_inv^3
end

@doc raw"""
    WendlandC4Kernel{NDIMS}()

Wendland C4 kernel [Wendland1995](@cite), a piecewise polynomial function designed to have compact support and to
be four times continuously differentiable everywhere. Given by

```math
 W(r, h) = \frac{1}{h^d} w(r/h)
```

with

```math
w(q) = \sigma \begin{cases}
    (1 - q/2)^6 (35q^2 / 12 + 3q + 1)   & \text{if } 0 \leq q < 2, \\
    0                                   & \text{if } q \geq 2,
\end{cases}
```

where `` d `` is the number of dimensions and `` \sigma `` is a normalization factor dependent
on the dimension. The normalization factor `` \sigma `` is `` 9 / \pi `` in two dimensions or `` 495 / 32\pi `` in three dimensions.

This kernel function has a compact support of `` [0, 2h] ``.

For a detailed discussion on Wendland functions and their applications in SPH, see [Dehnen (2012)](@cite Dehnen2012).
The smoothness of these functions is also the largest disadvantage as they lose details at sharp corners.

The smoothing length is typically in the range ``[1.5\delta, 2.3\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct WendlandC4Kernel{NDIMS} <: AbstractWendlandKernel{NDIMS} end

@fastpow @inline function kernel(kernel::WendlandC4Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `WendlandC2Kernel`).
    q = ifelse(q > 2, oftype(q, 2), q)

    result = (1 - q / 2)^6 * (35 * q^2 / 12 + 3 * q + 1)

    return normalization_factor(kernel, h_inv) * result
end

@fastpow @inline function kernel_deriv_div_r(kernel::WendlandC4Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `WendlandC2Kernel`).
    q = ifelse(q > 2, oftype(q, 2), q)

    result = oftype(q, -7 / 3) * (2 + 5 * q) * (1 - q / 2)^5 * h_inv^2

    return normalization_factor(kernel, h_inv) * result
end

@inline function normalization_factor(::WendlandC4Kernel{2}, h_inv)
    return oftype(h_inv, 9 / (pi * 4)) * h_inv^2
end
@inline function normalization_factor(::WendlandC4Kernel{3}, h_inv)
    return oftype(h_inv, 495 / (pi * 256)) * h_inv^3
end

@doc raw"""
    WendlandC6Kernel{NDIMS}()

Wendland C6 kernel [Wendland1995](@cite), a piecewise polynomial function designed to have compact support and
to be six times continuously differentiable everywhere. Given by:

```math
W(r, h) = \frac{1}{h^d} w(r/h)
```

with:

```math
w(q) = \sigma \begin{cases}
    (1 - q / 2)^8 (4q^3 + 25q^2 / 4 + 4q + 1)   & \text{if } 0 \leq q < 2, \\
    0                                           & \text{if } q \geq 2,
\end{cases}
```

where `` d `` is the number of dimensions and `` \sigma `` is a normalization factor dependent
on the dimension. The normalization factor `` \sigma `` is `` 78 / 7 \pi`` in two dimensions or `` 1365 / 64\pi`` in three dimensions.

This kernel function has a compact support of `` [0, 2h] ``.

For a detailed discussion on Wendland functions and their applications in SPH, [Dehnen (2012)](@cite Dehnen2012).
The smoothness of these functions is also the largest disadvantage as they lose details at sharp corners.

The smoothing length is typically in the range ``[1.7\delta, 2.5\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct WendlandC6Kernel{NDIMS} <: AbstractWendlandKernel{NDIMS} end

@fastpow @inline function kernel(kernel::WendlandC6Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `WendlandC2Kernel`).
    q = ifelse(q > 2, oftype(q, 2), q)

    result = (1 - q / 2)^8 * (4 * q^3 + 25 * q^2 / 4 + 4 * q + 1)

    return normalization_factor(kernel, h_inv) * result
end

@fastpow @inline function kernel_deriv_div_r(kernel::WendlandC6Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see `WendlandC2Kernel`).
    q = ifelse(q > 2, oftype(q, 2), q)

    result = oftype(q, -11 / 4) * (8 * q^2 + 7 * q + 2) * (1 - q / 2)^7 * h_inv^2

    return normalization_factor(kernel, h_inv) * result
end

@inline function normalization_factor(::WendlandC6Kernel{2}, h_inv)
    return oftype(h_inv, 39 / (pi * 14)) * h_inv^2
end

@inline function normalization_factor(::WendlandC6Kernel{3}, h_inv)
    return oftype(h_inv, 1365 / (pi * 512)) * h_inv^3
end

@doc raw"""
    Poly6Kernel{NDIMS}()

Poly6 kernel, a commonly used kernel in SPH literature [Mueller2003](@cite),
especially in computer graphics contexts. It is defined as

```math
W(r, h) = \frac{1}{h^d} w(r/h)
```

with

```math
w(q) = \sigma \begin{cases}
    (1 - q^2)^3    & \text{if } 0 \leq q < 1, \\
    0              & \text{if } q \geq 1,
\end{cases}
```

where `` d `` is the number of dimensions and `` \sigma `` is a normalization factor
that depends on the dimension. The normalization factor `` \sigma `` is `` 4 / \pi``
in two dimensions or `` 315 / 64\pi`` in three dimensions.

This kernel function has a compact support of `` [0, h] ``.

Poly6 is well-known for its computational simplicity, though it's worth noting that there are
other kernels that might offer better accuracy for hydrodynamic simulations. Furthermore,
its derivatives are not that smooth, which can lead to stability problems.
It is also susceptible to clumping.

The smoothing length is typically in the range ``[1.5\delta, 2.5\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct Poly6Kernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@inline function kernel(kernel::Poly6Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support.
    # `ifelse` compiles to a single `vminsd`, `min` needs extra instructions for `NaN`.
    q = ifelse(q > 1, oftype(q, 1), q)

    return normalization_factor(kernel, h_inv) * (1 - q^2)^3
end

@inline function kernel_deriv_div_r(kernel::Poly6Kernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see above).
    q = ifelse(q > 1, oftype(q, 1), q)

    # The kernel derivative is `-6 * q * (1 - q^2)^2 * h_inv` times the normalization
    # factor `θ`. The returned result is therefore `θ * (-6 * q * (1 - q^2)^2 * h_inv) / r`.
    # Since `q / r = h_inv`, the division by `r` is only a multiplication by `h_inv`.
    return normalization_factor(kernel, h_inv) * -6 * (1 - q^2)^2 * h_inv^2
end

@inline compact_support(::Poly6Kernel, h) = h

@inline function normalization_factor(::Poly6Kernel{2}, h_inv)
    return oftype(h_inv, 4 / (pi)) * h_inv^2
end

@inline function normalization_factor(::Poly6Kernel{3}, h_inv)
    return oftype(h_inv, 315 / (64 * pi)) * h_inv^3
end

@doc raw"""
    SpikyKernel{NDIMS}()

The Spiky kernel is another frequently used kernel in SPH, especially due to its desirable
properties in preserving features near boundaries in fluid simulations [Mueller2003](@cite).
It is defined as:

```math
 W(r, h) = \frac{1}{h^d} w(r/h)
```

with:

```math
w(q) = \sigma \begin{cases}
    (1 - q)^3    & \text{if } 0 \leq q < 1, \\
    0            & \text{if } q \geq 1,
\end{cases}
```

where `` d `` is the number of dimensions and the normalization factor `` \sigma `` is `` 10 / \pi``
in two dimensions or `` 15 / \pi`` in three dimensions.

This kernel function has a compact support of `` [0, h] ``.

The Spiky kernel is particularly known for its sharp gradients, which can help to preserve
sharp features in fluid simulations, especially near solid boundaries.
These sharp gradients at the boundary are also the largest disadvantage as they can lead to instability.

The smoothing length is typically in the range ``[1.5\delta, 3.0\delta]``,
where ``\delta`` is the typical particle spacing.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct SpikyKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@inline function kernel(kernel::SpikyKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support.
    # `ifelse` compiles to a single `vminsd`, `min` needs extra instructions for `NaN`.
    q = ifelse(q > 1, oftype(q, 1), q)

    return normalization_factor(kernel, h_inv) * (1 - q)^3
end

@inline function kernel_deriv_div_r(kernel::SpikyKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Clamp `q` to the compact support (see above).
    q = ifelse(q > 1, oftype(q, 1), q)

    kernel_deriv = -3 * normalization_factor(kernel, h_inv) * (1 - q)^2 * h_inv

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    # See `clamp_distance` for why this is safe for `r == 0`.
    return div_fast(kernel_deriv, clamp_distance(r, h))
end

@inline compact_support(::SpikyKernel, h) = h

@inline function normalization_factor(::SpikyKernel{2}, h_inv)
    return oftype(h_inv, 10 / pi) * h_inv^2
end

@inline function normalization_factor(::SpikyKernel{3}, h_inv)
    return oftype(h_inv, 15 / pi) * h_inv^3
end

@doc raw"""
    LaguerreGaussKernel{NDIMS}()

Truncated Laguerre-Gauss kernel (fourth-order smoothing) as defined in
[Wang2024](@cite). Its radial form uses ``q = r/h`` and is truncated at
``q = 2`` (compact support ``2h``):

```math
W(r,h) = \frac{C_d}{h^d}
\left(1 - \frac{q^2}{2} + \frac{q^4}{6}\right) e^{-q^2},
\quad q = \frac{r}{h}, \quad 0 \le q \le 2,
```

where the dimension-dependent normalization constants ``C_d`` are chosen so that
the truncated kernel is normalized,

```math
\int_{\lVert x \rVert \le 2h} W(\lVert x \rVert, h)\,\mathrm{d}^d x = 1.
```

Explicitly, for ``d = 1,2,3`` we obtain

```math
C_1 = \frac{1}{
  2\Bigl(\frac{7\sqrt{\pi}}{16}\,\mathrm{erf}(2)
         - \frac{5}{12} e^{-4}\Bigr)}
    \approx 0.6542878,
```

```math
C_2 = \frac{6}{\pi\bigl(5 - 17 e^{-4}\bigr)}
    \approx 0.4073381,
```

```math
C_3 = \frac{1}{
  4\pi\Bigl(\frac{7\sqrt{\pi}}{32}\,\mathrm{erf}(2)
           - \frac{77}{24} e^{-4}\Bigr)}
    \approx 0.2432461.
```

These values differ from the original infinite-support normalization factors in
[Wang2024](@cite) because the kernel is truncated at ``q = 2`` and then
renormalized.

Recommended practical choice from the paper: use ``h \approx 1.3 \Delta x``
and the same cut-off as Wendland (``2h``) for comparable cost. Negative lobes
enforce the vanishing second moment (fourth-order smoothing) while remaining
stable in Eulerian / total Lagrangian SPH with relaxed particles.

For general information and usage see [Smoothing Kernels](@ref smoothing_kernel).
"""
struct LaguerreGaussKernel{NDIMS} <: AbstractSmoothingKernel{NDIMS} end

@fastpow @inline function kernel(kernel::LaguerreGaussKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # Polynomial part
    poly = 1 - q^2 / 2 + q^4 / 6

    q2 = -q^2
    # Only use `@fastmath` for the exponential. Make sure not to apply `@fastmath` to `q^2`,
    # or it will translate to a generic power function instead of `q * q` (`literal_pow`)
    # due to a bug in Julia 1.12, see https://github.com/JuliaLang/julia/pull/60640.
    exp_q2 = @fastmath exp(q2)

    # This kernel is not zero at the end of the compact support, so we need to select zero.
    # We compare `r` with the compact support instead of `q` with `2`, so that rounding
    # errors in `q` can't move `r == compact_support(kernel, h)` inside of the support.
    return ifelse(r < compact_support(kernel, h),
                  normalization_factor(kernel, h_inv) * poly * exp_q2, zero(q))
end

@inline function kernel_deriv_div_r(kernel::LaguerreGaussKernel, r::Real, h)
    h_inv = 1 / h
    q = r * h_inv

    # dg/dq = (q / 3) * (-q^4 + 5q^2 - 9) * exp(-q^2), but we already divide by `r``
    poly = (h_inv / 3) * ((-q^2 + 5) * q^2 - 9)

    q2 = -q^2
    # Only use `@fastmath` for the exponential. Make sure not to apply `@fastmath` to `q^2`,
    # or it will translate to a generic power function instead of `q * q` (`literal_pow`)
    # due to a bug in Julia 1.12, see https://github.com/JuliaLang/julia/pull/60640.
    exp_q2 = @fastmath exp(q2)

    # This kernel is not zero at the end of the compact support, so we need to select zero.
    # We compare `r` with the compact support instead of `q` with `2`, so that rounding
    # errors in `q` can't move `r == compact_support(kernel, h)` inside of the support.
    return ifelse(r < compact_support(kernel, h),
                  normalization_factor(kernel, h_inv) * poly * exp_q2 * h_inv, zero(q))
end

@inline compact_support(::LaguerreGaussKernel, h) = 2 * h

# Original normalization factors as in Wang2024:
# 1D: (8 / (5 * sqrt(pi))) / h
# 2D: (3 / (pi)) / (h^2)
# 3D: (8 / (pi^(3 / 2))) / (h^3)

# Renormalized to the truncated integral over [0,2h]
@inline function normalization_factor(kernel::LaguerreGaussKernel{1}, h_inv)
    # C = 1 / (2 * ((7 * sqrt(pi) / 16) * erf(2) - (5 / 12) * exp(-4)))
    C = oftype(h_inv, 0.65428780253539)
    # C' = C / h
    return C * h_inv
end

@inline function normalization_factor(kernel::LaguerreGaussKernel{2}, h_inv)
    # C = 2 * pi * (5 - 17 * exp(-4)) / 12
    C_inv = oftype(h_inv, 0.4073380990128333)
    # C' = 1 / (h^2 * C)
    return C_inv * h_inv^2
end

@inline function normalization_factor(kernel::LaguerreGaussKernel{3}, h_inv)
    # C = (7 * sqrt(pi) / 32) * erf(2) - (77 / 24) * exp(-4)
    # C_ = 1 / (4 * pi * C)
    C_ = oftype(h_inv, 0.24324613836999895)

    # C' = 1 / (4 * pi * h^3 * C) = C_ / (h^3)
    return C_ * h_inv^3
end
