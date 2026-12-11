module HydrostaticSurface

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using Statistics: mean
using LinearAlgebra: dot

const TP = TrixiParticles

# The atmosphere fixes p=0 at y=1. Integrate dp/d(depth)=ρg for the linear
# WCSPH EOS; EDAC has an independently evolved pressure and constant reference density.
function reference(y, solver, gravity, sound_speed)
    depth = max(1-y, 0.0)
    if solver === :wcsph
        q = gravity * depth / sound_speed^2
        return (; density=exp(q), pressure=sound_speed^2 * expm1(q))
    end
    return (; density=1.0, pressure=gravity*depth)
end

function column(n, solver, mode, corrected, gravity, sound_speed, stop; wave_amplitude=0.0)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    solver in (:wcsph, :edac) && mode in (:summation, :continuity) ||
        throw(ArgumentError("unknown free-surface configuration"))
    dx = 1/n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    radius = TP.compact_support(kernel, h)
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, false),
                           n_layers=ceil(Int, radius/dx))
    k = 2pi
    omega = sqrt(gravity * k * tanh(k))
    # Linear finite-depth standing wave at its flat-surface, maximum-velocity phase.
    v0(x) = wave_amplitude * omega / sinh(k) *
            SVector(-sinpi(2x[1]) * cosh(k*x[2]), cospi(2x[1]) * sinh(k*x[2]))
    state(x) = reference(x[2], solver, gravity, sound_speed)
    initial = InitialCondition(; coordinates=tank.fluid.coordinates, particle_spacing=dx,
                               velocity=v0, density=x -> state(x).density,
                               pressure=x -> state(x).pressure)
    summation = mode === :summation
    common = (; smoothing_kernel=kernel, smoothing_length=h, acceleration=(0.0, -gravity),
              viscosity=ArtificialViscosityMonaghan(alpha=0.02, beta=0.0),
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation ? ShepardKernelCorrection() : nothing,
              gradient_correction=corrected ? GradientCorrection() : nothing,
              shifting_technique=nothing)
    fluid = if solver === :edac
        EntropicallyDampedSPHSystem(initial; common..., sound_speed, alpha=0.5,
                                    average_pressure_reduction=false)
    else
        eos = StateEquationCole(; sound_speed, reference_density=1.0, exponent=1,
                                clip_negative_pressure=true)
        diffusion = summation ? nothing : DensityDiffusionMolteniColagrossi(delta=0.1)
        WeaklyCompressibleSPHSystem(initial; common..., state_equation=eos,
                                    density_diffusion=diffusion)
    end
    model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                        boundary_density_calculator=AdamiPressureExtrapolation())
    bottom = WallBoundarySystem(tank.boundary, model)
    box = PeriodicBox(min_corner=(0.0, -1.0), max_corner=(1.0, 2.0))
    semi = Semidiscretization(fluid, bottom; parallelization_backend=SerialBackend(),
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
    return semidiscretize(semi, (0.0, stop); reset_threads=false)
end

function run_case(n, solver, mode, corrected, gravity, sound_speed, stop, intervals)
    ode = column(n, solver, mode, corrected, gravity, sound_speed, stop)
    semi = ode.p.semi
    fluid = first(semi.systems)
    h = TP.initial_smoothing_length(fluid)
    radius = TP.compact_support(fluid.smoothing_kernel, h)
    y0 = view(fluid.initial_condition.coordinates, 2, :)
    surface = findall(y -> y > 1-radius, y0)
    bulk = findall(y -> radius <= y <= 1-radius, y0)
    top = findall(==(maximum(y0)), y0)
    function rms(q, indices)
        m = view(fluid.mass, indices)
        return sqrt(dot(m, abs2.(q[indices])) / sum(m))
    end
    v0, u0 = ode.u0.x
    dv = zero(v0)
    TP.kick!(dv, v0, u0, ode.p, 0.0)
    surface_acceleration,
    bulk_acceleration = GC.@preserve dv begin
        df = TP.wrap_v(dv, fluid, semi)
        a = [sqrt(sum(abs2, TP.current_velocity(df, fluid, i)))
             for i in eachindex(fluid.mass)]
        rms(a, surface)/gravity, rms(a, bulk)/gravity
    end
    times = range(0.0, stop; length=intervals+1)
    sol = solve(ode, RDPK3SpFSAL49(); dtmax=h/(4sound_speed), abstol=1e-8, reltol=1e-4,
                tstops=times, saveat=times, save_everystep=false)
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete free-surface solve: $(sol.retcode)")
    history = map(eachindex(sol.t)) do j
        t = sol.t[j]
        v, u = sol.u[j].x
        TP.update_systems_and_nhs(v, u, semi, t)
        GC.@preserve v u begin
            vf = TP.wrap_v(v, fluid, semi)
            y = view(TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid), 2, :)
            ref = [reference(yi, solver, gravity, sound_speed) for yi in y]
            dp = TP.current_pressure(vf, fluid) - getproperty.(ref, :pressure)
            density = TP.current_density(vf, fluid)
            drho = density - getproperty.(ref, :density)
            speed = [sqrt(sum(abs2, TP.current_velocity(vf, fluid, i)))
                     for i in eachindex(y)]
            (; t, surface_pressure=rms(dp, surface)/gravity,
             bulk_pressure=rms(dp, bulk)/gravity,
             surface_density=rms(drho, surface), bulk_density=rms(drho, bulk),
             surface_speed=rms(speed, surface)/sqrt(gravity), min_density=minimum(density),
             surface_height=mean(y[top]) + 0.5/n, min_y=minimum(y))
        end
    end
    return (; n, solver, mode, corrected, gravity, sound_speed, stop, surface_acceleration,
            bulk_acceleration,
            max_surface_pressure=maximum(r -> r.surface_pressure, history),
            max_surface_density=maximum(r -> r.surface_density, history),
            max_surface_speed=maximum(r -> r.surface_speed, history),
            max_height_change=maximum(r -> abs(r.surface_height-1), history)), history
end

function standing_wave(n, solver, corrected, gravity, sound_speed, amplitude, samples)
    k = 2pi
    omega = sqrt(gravity * k * tanh(k))
    stop = pi / (2omega) # first crest at a quarter period
    ode = column(n, solver, :continuity, corrected, gravity, sound_speed, stop;
                 wave_amplitude=amplitude)
    semi = ode.p.semi
    fluid = first(semi.systems)
    initial = fluid.initial_condition.coordinates
    y = maximum(view(initial, 2, :))
    top = findall(==(y), view(initial, 2, :))
    cosine = cospi.(2 .* initial[1, top])
    # The material top-row centers start half a spacing below the true interface.
    crest = amplitude * sinh(k*y) / sinh(k)
    times = range(0.0, stop; length=samples+1)
    sol = solve(ode, RDPK3SpFSAL49();
                dtmax=TP.initial_smoothing_length(fluid)/(4sound_speed),
                reltol=1e-4, abstol=1e-8, saveat=times, tstops=times, save_everystep=false)
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete gravity wave: $(sol.retcode)")
    history = map(eachindex(sol.t)) do j
        t = sol.t[j]
        u = sol.u[j].x[2]
        fitted = GC.@preserve u begin
            coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
            dot(cosine, coords[2, top] .- y) / sum(abs2, cosine)
        end
        exact = crest * sin(omega*t)
        (; t, fitted, exact, error=(fitted-exact)/crest)
    end
    return (; n, solver, corrected, gravity, sound_speed, amplitude, stop, crest,
            crest_ratio=(last(history).fitted/crest),
            max_error=maximum(r -> abs(r.error), history)), history
end

end # module HydrostaticSurface
