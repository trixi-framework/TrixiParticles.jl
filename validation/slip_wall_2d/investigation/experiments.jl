module SlipWallExperiments

using TrixiParticles, CSV
using LinearAlgebra: dot, norm
using Statistics: mean
using Random: Xoshiro

include("../study.jl")
const TP = TrixiParticles
const S = SlipWallStudy
const V = SlipWallVortex
const CORRECTIONS = (:none, :kernel, :blended, :gradient, :mixed)
const SEEDS = (0, 1234, 5678, 9012)

function correction(name)
    name === :none && return nothing
    name === :kernel && return KernelCorrection()
    name === :blended && return BlendedGradientCorrection(0.5)
    name === :gradient && return GradientCorrection()
    name === :mixed && return MixedKernelGradientCorrection()
    throw(ArgumentError("unknown correction $name"))
end

# Additional controls for the same vortex. Keep the published driver intact so that
# the intermediate-grid batches can be merged with the original measurements.
analytic_viscous_force(x, v, rho, p, t) = (-8pi^2*0.01) * V.velocity(x, t, 0.01)

function setup(n, solver, gradient; wall_gradient=gradient, ratio=2.5, seed=0,
               geometry=:wall, depth=1, moving=false, viscosity=moving, diffusion=true,
               shifting=moving, uniform=false, summation=false, mirror_mass=false,
               analytic_viscosity=false)
    dx, h = 1/n, ratio/n
    radius = 2h
    layers = depth * ceil(Int, 2ratio)
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true), n_layers=layers)
    coords = copy(tank.fluid.coordinates)
    if seed != 0
        coords .+= (rand(Xoshiro(seed), Float64, size(coords)) .- 0.5) .* (0.2dx)
    end
    eos = StateEquationCole(; sound_speed=10.0, reference_density=1.0, exponent=1)
    p(x) = uniform ? 0.0 : V.pressure(x, 0.0, 0.01)
    rho(x) = solver === :wcsph ? TP.inverse_state_equation(eos, p(x)) : 1.0
    velocity = moving ? (x -> V.velocity(x, 0.0, 0.01)) : (0.0, 0.0)
    ic = InitialCondition(; coordinates=coords, density=rho, pressure=p, velocity,
                          particle_spacing=dx)
    common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=h,
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation ? ShepardKernelCorrection() : nothing,
              gradient_correction=correction(gradient),
              viscosity=viscosity && !analytic_viscosity ? ViscosityAdami(nu=0.01) :
                        nothing,
              source_terms=analytic_viscosity ? analytic_viscous_force : nothing,
              shifting_technique=shifting ? ConsistentShiftingSun2019() : nothing,
              pressure_acceleration=TP.inter_particle_averaged_pressure)
    fluid = if solver === :edac
        EntropicallyDampedSPHSystem(ic; sound_speed=10.0, alpha=diffusion ? 0.5 : 0.0,
                                    average_pressure_reduction=true, common...)
    elseif solver === :wcsph
        dd = diffusion && !summation ? DensityDiffusionMolteniColagrossi(delta=0.1) :
             nothing
        WeaklyCompressibleSPHSystem(ic; state_equation=eos, density_diffusion=dd, common...)
    else
        throw(ArgumentError("unknown solver"))
    end
    systems,
    pad = if geometry === :periodic
        (fluid,), 0.0
    elseif geometry === :wall
        # Analytical extension is even in y. This is a frozen diagnostic, not a
        # moving boundary law: a fixed dummy mass cannot follow the evolving pressure.
        mass = mirror_mass ? dx^2 .* rho.(eachcol(tank.boundary.coordinates)) :
               tank.boundary.mass
        model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                            hydrodynamic_mass=mass,
                                            gradient_correction=correction(wall_gradient))
        (fluid, WallBoundarySystem(tank.boundary, model)), layers * dx + radius
    else
        throw(ArgumentError("unknown geometry"))
    end
    box = PeriodicBox(min_corner=(0.0, -pad), max_corner=(1.0, 1+pad))
    semi = Semidiscretization(systems...; parallelization_backend=SerialBackend(),
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
    return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
end

# Return owned snapshots. wrap_v can refer directly to the ODE's flat storage.
function rates(ode, field=nothing)
    v, u = ode.u0.x
    semi = ode.p.semi
    f = first(semi.systems)
    dv = zero(v)
    GC.@preserve v dv begin
        if !isnothing(field)
            vf = TP.wrap_v(v, f, semi)
            for (i, x) in enumerate(eachcol(f.initial_condition.coordinates))
                vf[1:2, i] .= field(x)
            end
        end
        TP.kick!(dv, v, u, ode.p, 0.0)
        df = TP.wrap_v(dv, f, semi)
        return (; a=S.accelerations(dv, f, semi), drho=collect(df[end, :]),
                dp=f isa EntropicallyDampedSPHSystem ? collect(df[3, :]) : nothing)
    end
end

function masks(ode)
    f = first(ode.p.semi.systems)
    d = V.distance_to_wall.(f.initial_condition.coordinates[2, :])
    band = d .< 2TP.initial_smoothing_length(f)
    return (; wall=band, interior=(.!band), whole=trues(length(d)))
end

function relative(x, ref, m, mask)
    return S.rms(norm.(x[mask] - ref[mask]), m[mask]) / S.rms(norm.(ref[mask]), m[mask])
end

function save_table(path, rows)
    isempty(rows) && error("empty campaign")
    all(!(x isa AbstractFloat) || isfinite(x) for r in rows for x in r) ||
        error("nonfinite value")
    CSV.write(path, rows)
    println(path, ": ", length(rows), " rows")
end

function manufactured(n, solver, gradient, geometry, ratio, seed)
    ode = setup(n, solver, gradient; geometry, ratio, seed, uniform=true, viscosity=true,
                diffusion=false)
    f = first(ode.p.semi.systems)
    x = eachcol(f.initial_condition.coordinates)
    # Nonzero divergence, compatible with slip and periodic boundaries. At rho=1
    # and zero pressure, the momentum rows give pure physical viscosity.
    compression(z) = SVector(sinpi(2z[1]), 0.5sinpi(2z[2]))
    rho_ref = [-2pi*(cospi(2z[1])+0.5cospi(2z[2])) for z in x]
    const_rate = rates(ode, _ -> SVector(1.0, 0.0)).drho
    affine = rates(ode, z -> SVector(z[1]+0.3z[2], 0.2z[1]+0.5z[2])).drho
    drho = rates(ode, compression).drho
    shear(z) = SVector(cospi(2z[2]), 0.0)
    shear_a = rates(ode, shear).a
    shear_ref = (-0.01*4pi^2) .* shear.(x)
    vortex(z) = V.velocity(z, 0.0, 0.01)
    tgv = rates(ode, vortex)
    visc_ref = (-0.01*8pi^2) .* vortex.(x)
    # An affine field is not periodic. Evaluate it only on stencils that do not
    # cross either seam or include a stationary dummy particle.
    safe = [all(y -> V.distance_to_wall(y) >= 2ratio/n, z) for z in x]
    affine_max = maximum(abs, affine[safe] .+ 1.5)
    rows = NamedTuple[]
    for (region, mask) in pairs(masks(ode))
        err(y, ref) = relative(y, ref, f.mass, mask)
        # Both components share the vector reference; a vanishing normal component
        # at a slip wall would make a component-wise relative error misleading.
        visc_scale = S.rms(norm.(visc_ref[mask]), f.mass[mask])
        residual = tgv.a[mask] - visc_ref[mask]
        push!(rows,
              (; n, solver, gradient, geometry, ratio, seed, region, affine_max,
               constant_rms=S.rms(const_rate[mask], f.mass[mask]),
               compression=err(drho, rho_ref),
               solenoidal_rms=S.rms(tgv.drho[mask], f.mass[mask]),
               visc_normal=S.rms(last.(residual), f.mass[mask])/visc_scale,
               visc_shear=err(shear_a, shear_ref), visc_vortex=err(tgv.a, visc_ref)))
    end
    return rows
end

function operators(path, solver; grids=(32, 64, 128), ratios=(1.3, 1.6, 2.0, 2.5),
                   seeds=SEEDS,
                   gradients=CORRECTIONS)
    rows = NamedTuple[]
    for g in gradients, geometry in (:periodic, :wall), n in grids, ratio in ratios,
        seed in seeds
        append!(rows, manufactured(n, solver, g, geometry, ratio, seed))
    end
    save_table(path, rows)
end

# At fixed volumes the production force is linear in its pressure inputs.
# a[p] = p_a * a[1] + sum_b F_ab(0, p_b-p_a). The first term tests the
# constant-pressure moment of the actual pair law, not the one-sided gradient.
function pressure_test(n, solver, gradient, wall_gradient; depth=1, ratio=2.5)
    ode = setup(n, solver, gradient; wall_gradient, depth, ratio)
    native = rates(ode).a
    v, u = ode.u0.x
    semi = ode.p.semi
    f, w = semi.systems
    x = eachcol(f.initial_condition.coordinates)
    ref = V.pressure_force.(x)
    p = [V.pressure(z, 0.0, 0.01) for z in x]
    dv = zero(v)
    GC.@preserve v u begin
        forces = Dict(S.replay_forces(v, u, semi, 0.01, native))
        exact = forces[:exact_both]
        # Test net momentum of the fluid-fluid subsystem without external wall traction.
        TP.interact!(dv, v, u, f, f, semi)
        internal = f.mass .* S.accelerations(dv, f, semi)
        balance = norm(sum(internal)) / sum(norm, internal)
        # The vortex has zero mean. Leave the EDAC pressure reference at this value:
        # recomputing it on a uniform field would subtract the very moment being tested.
        @assert maximum(i->abs(TP.pressure_reference(f, i)), eachindex(p)) < 1e-12
        for system in semi.systems
            fill!(TP.current_pressure(TP.wrap_v(v, system, semi), system), 1.0)
        end
        fill!(dv, 0)
        TP.system_interaction!(dv, v, u, semi)
        unit = S.accelerations(dv, f, semi)
        bias = p .* unit
        mask = masks(ode).wall
        err(a) = relative(a, ref, f.mass, mask)
        scale = S.rms(norm.(ref[mask]), f.mass[mask])
        return (; n, solver, gradient, wall_gradient, depth, ratio, native=err(native),
                exact=err(exact), constant_rms=S.rms(norm.(unit[mask]), f.mass[mask]),
                weighted_bias=S.rms(norm.(bias[mask]), f.mass[mask])/scale,
                difference=err(exact-bias), balance)
    end
end

function pressure_sweep(path, solver; grids=(32, 64, 128, 256))
    rows = NamedTuple[]
    for n in grids, fluid in (:none, :gradient), wall in (:none, :gradient)
        push!(rows, pressure_test(n, solver, fluid, wall))
        if wall === :gradient
            push!(rows, pressure_test(n, solver, fluid, wall; depth=2))
        end
    end
    save_table(path, rows)
end

# With zero velocity and no shift the EDAC pressure and WCSPH density slots
# contain only diffusion. Normalize by the actual coefficient on each grid.
function diffusion_test(n, solver, gradient, geometry, ratio)
    ode = setup(n, solver, gradient; geometry, ratio)
    result = rates(ode)
    fluid = first(ode.p.semi.systems)
    edac = solver === :edac
    coefficient = edac ? fluid.nu_edac : fluid.density_diffusion.delta*10ratio/n
    p = [V.pressure(z, 0.0, 0.01) for z in eachcol(fluid.initial_condition.coordinates)]
    ref = (-16pi^2*coefficient/(edac ? 1 : 100)) .* p
    rhs = edac ? result.dp : result.drho
    return [(; n, solver, gradient, geometry, ratio, region, coefficient,
             diffusion=relative(rhs, ref, fluid.mass, mask),
             absolute_rms=S.rms(rhs[mask]-ref[mask], fluid.mass[mask]))
            for (region, mask) in pairs(masks(ode))]
end

function diffusion_sweep(path, solver; grids=(32, 64, 128, 256))
    rows = NamedTuple[]
    for g in (:none, :gradient), geometry in (:periodic, :wall), n in grids,
        ratio in (1.6, 2.5)
        append!(rows, diffusion_test(n, solver, g, geometry, ratio))
    end
    save_table(path, rows)
end

const DENSITY_CONTROLS = (:baseline, :mirror_mass, :reconstruction_only, :force_only,
                          :exact_predictor, :mirror_predictor, :exact_volumes, :reset_fluid)

# Replay the production pipeline around the density-correction stage. Each trial
# starts from a fresh problem; every substitution is confined to this initial RHS.
function density_test(n, control)
    control in DENSITY_CONTROLS || throw(ArgumentError("unknown control"))
    mirror_mass = control in (:mirror_mass, :reconstruction_only, :mirror_predictor,
                              :exact_volumes)
    ode = setup(n, :wcsph, :gradient; summation=true, mirror_mass)
    semi = ode.p.semi
    f, w = semi.systems
    v, u = ode.u0.x
    production = rates(ode).a
    x = eachcol(f.initial_condition.coordinates)
    rho = f.initial_condition.density
    rp = 1 .+ [V.pressure(z, 0.0, 0.01) for z in eachcol(w.coordinates)] ./ 100
    first_row = V.distance_to_wall.(f.initial_condition.coordinates[2, :]) .< 1/n
    first_dummy = abs.(V.distance_to_wall.(w.coordinates[2, :])) .< 1/n
    phase!(fn) =
        TP.foreach_system_wrapped(semi, v, u) do system, vs, us
            fn(system, vs, us, v, u, semi, 0.0)
        end
    # Positions and neighbor lists are already current from kick! above.
    phase!(TP.update_quantities!)
    raw = copy(f.cache.density)
    TP.predict_boundary_densities!(semi, v, u, 0.0)
    pred = w.boundary_model.cache.density
    pred_rms = S.rms((pred-rp)[first_dummy], ones(count(first_dummy)))
    if control in (:exact_predictor, :mirror_predictor, :exact_volumes)
        copyto!(pred, rp)
    end
    control === :exact_volumes && copyto!(f.cache.density, rho)
    phase!(TP.update_density_correction_values!)
    copyto!(f.cache.density, raw)
    phase!(TP.update_density_correction!)
    control === :reset_fluid && copyto!(f.cache.density, rho)
    phase!(TP.update_pressure!)
    phase!(TP.update_boundary_interpolation!)
    if control === :reconstruction_only
        fill!(w.boundary_model.hydrodynamic_mass, 1/n^2)
    elseif control === :force_only
        w.boundary_model.hydrodynamic_mass .= rp ./ n^2
    end
    phase!(TP.update_gradient_correction!)
    dv = zero(v)
    TP.system_interaction!(dv, v, u, semi)
    a = S.accelerations(dv, f, semi)
    if control in (:baseline, :mirror_mass)
        isapprox(a, production; rtol=1e-12) ||
            error("reconstruction replay differs from kick!")
    end
    first_rms(e) = S.rms(e[first_row], f.mass[first_row])
    density = f.cache.density
    p_error = f.pressure .- [V.pressure(z, 0.0, 0.01) for z in x]
    ref = V.pressure_force.(x)
    return (; n, control, raw_rms=first_rms(raw-rho), pred_rms,
            density_rms=first_rms(density-rho), pressure_rms=first_rms(p_error),
            force_first_rms=first_rms(norm.(a-ref)),
            force_wall=relative(a, ref, f.mass, masks(ode).wall))
end

function density_sweep(path; grids=(32, 64, 128, 256))
    save_table(path, [density_test(n, c) for n in grids for c in DENSITY_CONTROLS])
end

const GROUPS = (endpoints=(:both, :fluid_only, :wall_only, :neither),
                boundary=(:deep, :short, :short_raw),
                transport=(:no_diffusion, :no_viscosity, :neither_term),
                oracle=(:exact_viscosity, :exact_viscosity_no_diffusion),
                other=(:no_shift, :periodic, :periodic_no_diffusion))

function coupled(n, solver, variant; tight=false)
    variant in Iterators.flatten(values(GROUPS)) || throw(ArgumentError("unknown variant"))
    fluid = variant in (:neither, :wall_only, :short_raw) ? :none : :gradient
    wall = variant in (:neither, :fluid_only, :short_raw) ? :none : :gradient
    viscosity = !(variant in (:no_viscosity, :neither_term))
    diffusion = !(variant in (:no_diffusion, :neither_term, :periodic_no_diffusion,
                              :exact_viscosity_no_diffusion))
    geometry = variant in (:periodic, :periodic_no_diffusion) ? :periodic : :wall
    nu = viscosity ? 0.01 : 0.0 # inviscid solutions use the non-decaying reference
    ratio = variant in (:short, :short_raw) ? 1.6 : 2.5
    ode = setup(n, solver, fluid; wall_gradient=wall, depth=variant===:deep ? 2 : 1,
                geometry, viscosity, diffusion, analytic_viscosity=variant in GROUPS.oracle,
                shifting=variant!==:no_shift, ratio,
                moving=true)
    times = range(0.0, 0.1; length=11)
    # h/(4(c+1)) remains the active cap when nu=0.
    sol = V.integrate(ode, nu, 10.0, times; dt_factor=tight ? 0.5 : 1.0,
                      tol_factor=tight ? 0.1 : 1.0)
    sol.retcode == TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete solve for $solver $variant $n: $(sol.retcode) through $(last(sol.t))")
    metrics, history = S.moving_measurements(sol, (; nu, geometry))
    metric(region, field,
           stat) = only(r.value
                        for r in metrics
                        if
                        (r.region, r.metric, r.statistic)==(region, field, stat))
    clearance = minimum(r.clearance for r in history)*n
    clearance >= 0 || error("wall crossing for $solver $variant $n")
    return (; n, solver, variant, tight, fluid, wall, nu, diffusion, geometry, ratio,
            steps=sol.stats.naccept, clearance,
            normal=metric(:wall, :normal, :peak), pressure=metric(:wall, :pressure, :peak),
            velocity=metric(:whole, :velocity, :time_rms),
            normal_strip=metric(:strip, :normal, :peak),
            pressure_rms=metric(:whole, :pressure, :time_rms),
            interior=metric(:interior, :velocity, :time_rms))
end

function trajectories(path, solver, group; grids=(32, 64, 128), tight=false)
    isfile(path) && error("use a new output file: $path")
    for variant in GROUPS[group], n in grids
        @info "moving vortex" solver variant n tight
        row = coupled(n, solver, variant; tight)
        CSV.write(path, [row]; append=isfile(path))
    end
end

end
