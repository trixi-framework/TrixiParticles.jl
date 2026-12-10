@trixi_testset "Taylor–Green initial conditions and timestep bounds" begin
    example = joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl")
    dx = 1 / 12 # too few cells for a periodic grid during relaxation
    trixi_include(@__MODULE__, example; particle_spacing=dx, ode=nothing, sol=nothing)
    @test particle_layout === :relaxed
    x = copy(fluid.coordinates)
    @test fluid.pressure ≈ initial_pressure_function.(eachcol(x))
    @test fluid.velocity ≈ reduce(hcat, initial_velocity_function.(eachcol(x)))
    @test dt_max * (sound_speed + U) / smoothing_length ≈ 0.25

    trixi_include(@__MODULE__, example; particle_spacing=dx, sound_speed=20.0,
                  ode=nothing, sol=nothing)
    @test x == fluid.coordinates
    @test dt_max * (sound_speed + U) / smoothing_length ≈ 0.25

    for perturb in (false, true)
        trixi_include(@__MODULE__, example; particle_spacing=dx,
                      perturb_coordinates=perturb,
                      reynolds_number=1.0, ode=nothing, sol=nothing)
        @test particle_layout === (perturb ? :perturbed : :lattice)
        @test dt_max ≈ smoothing_length^2 / (8nu)
    end

    for scheme in (false, true)
        trixi_include(@__MODULE__, example; wcsph=scheme, particle_spacing=dx,
                      density_calculator=SummationDensity(),
                      density_correction=ShepardKernelCorrection(),
                      gradient_correction=GradientCorrection(), tspan=(0.0, 0.002),
                      info_callback=nothing, saving_callback=nothing)
        @test TrixiParticles.correction_density(fluid_system.correction) isa
              ShepardKernelCorrection
        @test TrixiParticles.system_correction(fluid_system) isa GradientCorrection
        @test sol.retcode == ReturnCode.Success
    end
end
