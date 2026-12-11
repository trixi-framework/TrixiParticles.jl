@testset verbose=true "Smoothing Kernels" begin
    # Don't show all kernel tests in the final overview
    @testset verbose=false "Integral" begin
        # All smoothing kernels should integrate to something close to 1.
        # We integrate slightly beyond the compact support to verify that the kernel is
        # correctly evaluating to zero there.
        function integrate_kernel_2d(smk)
            integral_2d_radial,
            _ = quadgk(r -> r * TrixiParticles.kernel(smk, r, 1.0), 0,
                       TrixiParticles.compact_support(smk, 1.0) * 1.1,
                       rtol=1e-15)
            return 2 * pi * integral_2d_radial
        end

        function integrate_kernel_1d(smk)
            integral_1d_half,
            _ = quadgk(r -> TrixiParticles.kernel(smk, r, 1.0), 0,
                       TrixiParticles.compact_support(smk, 1.0) * 1.1,
                       rtol=1e-15)
            return 2 * integral_1d_half
        end

        function integrate_kernel_3d(smk)
            integral_3d_radial,
            _ = quadgk(r -> r^2 * TrixiParticles.kernel(smk, r, 1.0), 0,
                       TrixiParticles.compact_support(smk, 1.0) * 1.1,
                       rtol=1e-15)
            return 4 * pi * integral_3d_radial
        end

        # Treat the truncated Gaussian kernel separately
        @testset "GaussianKernel" begin
            error_2d = abs(integrate_kernel_2d(GaussianKernel{2}()) - 1.0)
            error_3d = abs(integrate_kernel_3d(GaussianKernel{3}()) - 1.0)

            # Large error due to truncation
            @test 1e-4 < error_2d < 1e-3
            @test 1e-4 < error_3d < 1e-3
        end

        # All other kernels
        kernels = [
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            WendlandC2Kernel,
            WendlandC4Kernel,
            WendlandC6Kernel,
            SpikyKernel,
            Poly6Kernel,
            LaguerreGaussKernel
        ]

        kernels_1d = [
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            LaguerreGaussKernel
        ]

        @testset "$kernel" for kernel in kernels
            # The integral should be 1 for all kernels
            error_2d = abs(integrate_kernel_2d(kernel{2}()) - 1.0)
            error_3d = abs(integrate_kernel_3d(kernel{3}()) - 1.0)

            @test error_2d <= 1e-15
            @test error_3d <= 1e-15

            if kernel in kernels_1d
                error_1d = abs(integrate_kernel_1d(kernel{1}()) - 1.0)
                @test error_1d <= 1e-15
            end
        end
    end

    # Don't show all kernel tests in the final overview
    @testset verbose=false "Kernel Derivative" begin
        # Test `kernel_deriv` against automatic differentiation of `kernel`
        kernels = [
            GaussianKernel,
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            WendlandC2Kernel,
            WendlandC4Kernel,
            WendlandC6Kernel,
            SpikyKernel,
            Poly6Kernel,
            LaguerreGaussKernel
        ]

        kernels_1d = [
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            LaguerreGaussKernel
        ]

        # Truncated kernels are not zero at the end of the compact support
        truncated_kernels = [GaussianKernel, LaguerreGaussKernel]

        # Test 4 smoothing lengths that are exactly representable in binary
        # and 2 that are not.
        smoothing_lengths = (0.25, 0.5, 0.75, 1.0, 0.09, 0.11)

        for ndims in 1:3
            kernels_ndims = ndims == 1 ? kernels_1d : kernels

            @testset "$kernel_type{$ndims}" for kernel_type in kernels_ndims
                kernel_ = kernel_type{ndims}()

                for ELTYPE in (Float64, Float32), h in ELTYPE.(smoothing_lengths)
                    compact_support_ = TrixiParticles.compact_support(kernel_, h)
                    # Test 16 different radii, including radii outside of the compact
                    # support, where the kernel and its derivative must be exactly zero.
                    radii = collect(0:(compact_support_ / 10):(compact_support_ * 3 / 2))
                    # Also test the end of the compact support and a very large radius,
                    # for which no factor of the kernel may overflow.
                    append!(radii,
                            (prevfloat(compact_support_), compact_support_,
                             nextfloat(compact_support_), floatmax(h) / 2))

                    if kernel_ isa SpikyKernel
                        # The Spiky kernel is not differentiable at r=0,
                        # but its derivative must not divide by zero.
                        @test isfinite(TrixiParticles.kernel_deriv_div_r(kernel_, zero(h),
                                                                         h))
                        radii = radii[2:end]
                    end

                    for r in radii
                        # Automatic differentation of `kernel`
                        fun = x -> TrixiParticles.kernel(kernel_, x, h)
                        automatic_deriv = TrixiParticles.ForwardDiff.derivative(fun, r)

                        # Analytical derivative with `kernel_deriv`
                        analytic_deriv = TrixiParticles.kernel_deriv(kernel_, r, h)

                        # This should work with very tight tolerances.
                        # The kernel derivative scales with `h^-(ndims + 1)`.
                        @test isapprox(analytic_deriv, automatic_deriv,
                                       rtol=25 * eps(ELTYPE),
                                       atol=4 * eps(ELTYPE) / h^(ndims + 1))

                        # At the end of the compact support, the other kernels are
                        # continuous and can be nonzero in the order of the rounding
                        # error of `r / h`.
                        if r > compact_support_ ||
                           (r == compact_support_ && kernel_type in truncated_kernels)
                            @test iszero(TrixiParticles.kernel(kernel_, r, h))
                            @test iszero(analytic_deriv)
                        end
                    end
                end
            end
        end
    end

    @testset verbose=false "Return Type" begin
        # Test that the return type of the kernel and kernel derivative preserve
        # the input type. We don't want to return `Float64` when working with `Float32`.
        kernels = [
            GaussianKernel,
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            WendlandC2Kernel,
            WendlandC4Kernel,
            WendlandC6Kernel,
            SpikyKernel,
            Poly6Kernel,
            LaguerreGaussKernel
        ]

        kernels_1d = [
            SchoenbergCubicSplineKernel,
            SchoenbergQuarticSplineKernel,
            SchoenbergQuinticSplineKernel,
            LaguerreGaussKernel
        ]

        # Test different smoothing length types
        smoothing_lengths = (0.5, 0.5f0)

        for ndims in 1:3
            kernels_ndims = ndims == 1 ? kernels_1d : kernels

            @testset "$kernel_type{$ndims}" for kernel_type in kernels_ndims
                kernel_ = kernel_type{ndims}()

                for h in smoothing_lengths
                    result = TrixiParticles.kernel(kernel_, h / 2, h)
                    @test typeof(result) == typeof(h)

                    result = TrixiParticles.kernel_deriv(kernel_, h / 2, h)
                    @test typeof(result) == typeof(h)

                    # Integer radii are valid inputs.
                    result = TrixiParticles.kernel_deriv(kernel_, 0, h)
                    @test typeof(result) == typeof(h)

                    # The gradient of a particle with itself is exactly zero.
                    pos_diff = zero(SVector{ndims, typeof(h)})
                    result = TrixiParticles.kernel_grad(kernel_, pos_diff, zero(h), h)
                    @test iszero(result)
                    @test eltype(result) == typeof(h)
                end
            end
        end
    end
end;
