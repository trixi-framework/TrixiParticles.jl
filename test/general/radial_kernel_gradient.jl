@testset verbose=true "`RadialKernelGradient`" begin
    RadialKernelGradient = TrixiParticles.RadialKernelGradient
    vector = TrixiParticles.vector
    radial_factor = TrixiParticles.radial_factor

    pos_diff = SVector(0.3, -0.2, 0.1)
    factor = -1.7
    grad_kernel = RadialKernelGradient(factor, pos_diff)
    grad_vector = factor * pos_diff
    x = SVector(1.0, 2.0, 3.0)
    A = [1.0 4.0 7.0; 2.0 5.0 8.0; 3.0 6.0 9.0]

    @test isapprox(vector(grad_kernel), grad_vector)
    @test vector(grad_vector) === grad_vector
    @test isapprox([grad_kernel[i] for i in eachindex(grad_kernel)], grad_vector)
    @test length(grad_kernel) == 3

    # Operations that keep the radial representation.
    @test vector(zero(grad_kernel)) == zero(pos_diff)
    @test isapprox(vector(2.0 * grad_kernel), 2.0 * grad_vector)
    @test isapprox(vector(grad_kernel * 2.0), 2.0 * grad_vector)
    @test isapprox(vector(grad_kernel / 2.0), grad_vector / 2.0)
    @test isapprox(vector(-grad_kernel), -grad_vector)
    @test isapprox(vector(grad_kernel + 3.0 * grad_kernel), 4.0 * grad_vector)
    @test isapprox(vector(grad_kernel - 3.0 * grad_kernel), -2.0 * grad_vector)
    @test 2.0 * grad_kernel isa RadialKernelGradient
    @test grad_kernel + grad_kernel isa RadialKernelGradient

    # Operations that convert to a vector.
    @test isapprox(grad_kernel + x, grad_vector + x)
    @test isapprox(x + grad_kernel, x + grad_vector)
    @test isapprox(grad_kernel - x, grad_vector - x)
    @test isapprox(x - grad_kernel, x - grad_vector)
    @test isapprox(A * grad_kernel, A * grad_vector)
    @test isapprox(dot(x, grad_kernel), dot(x, grad_vector))
    @test isapprox(dot(grad_kernel, x), dot(grad_vector, x))

    # `(r_ab ⋅ ∇W_ab) / |r_ab|^2`.
    distance = norm(pos_diff)
    @test radial_factor(grad_kernel, pos_diff, distance, 0.1) == factor
    @test isapprox(radial_factor(grad_vector, pos_diff, distance, 0.1), factor)
    @test isapprox(radial_factor(x, pos_diff, distance, 0.1),
                   dot(pos_diff, x) / dot(pos_diff, pos_diff))
    @test iszero(radial_factor(zero(grad_vector), zero(pos_diff), 0.0, 0.1))

    # The radial kernel gradient is only used when the correction does not modify
    # the kernel gradient.
    coordinates = [0.0 0.1; 0.0 0.0]
    initial_condition = InitialCondition(; coordinates, mass=1.0, density=1000.0)
    state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                       exponent=1)
    smoothing_kernel = WendlandC2Kernel{2}()
    smoothing_length = 0.12
    pos_diff = SVector(0.1, 0.0)
    distance = 0.1

    system = WeaklyCompressibleSPHSystem(initial_condition; smoothing_kernel,
                                         smoothing_length, state_equation,
                                         density_calculator=ContinuityDensity())
    grad_kernel = TrixiParticles.smoothing_kernel_grad_radial(system, pos_diff,
                                                              distance, 1)
    @test grad_kernel isa RadialKernelGradient
    @test isapprox(vector(grad_kernel),
                   TrixiParticles.smoothing_kernel_grad(system, pos_diff, distance, 1))

    # The gradient is not radially symmetric with `GradientCorrection`.
    system = WeaklyCompressibleSPHSystem(initial_condition; smoothing_kernel,
                                         smoothing_length, state_equation,
                                         density_calculator=SummationDensity(),
                                         correction=GradientCorrection())
    grad_kernel = TrixiParticles.smoothing_kernel_grad_radial(system, pos_diff,
                                                              distance, 1)
    @test grad_kernel isa SVector
end
