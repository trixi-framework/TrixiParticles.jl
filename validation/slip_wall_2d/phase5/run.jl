module SlipWallPhase5

using TrixiParticles, CSV
using LinearAlgebra: dot, norm, transpose
using Statistics: mean
include("../slip_wall_vortex.jl")
const V = SlipWallVortex
const TP = TrixiParticles
const NU = 0.01
const ACOUSTIC_P = 0.02
const ACCELERATION = 0.02
const OMEGA = 4pi

function fluid(solver, ic, kernel, h, c; viscosity=nothing, source_terms=nothing,
               shifting=nothing, diffusion=false)
    kwargs = (; smoothing_kernel=kernel, smoothing_length=h,
              density_calculator=ContinuityDensity(),
              gradient_correction=GradientCorrection(),
              viscosity, source_terms, shifting_technique=shifting,
              pressure_acceleration=TP.inter_particle_averaged_pressure)
    if solver === :edac
        return EntropicallyDampedSPHSystem(ic; sound_speed=c,
                                           alpha=diffusion ? 0.5*10/c : 0.0,
                                           average_pressure_reduction=true, kwargs...)
    end
    eos = StateEquationCole(; sound_speed=c, reference_density=1.0, exponent=1)
    dd = diffusion ? DensityDiffusionMolteniColagrossi(delta=0.1*10/c) : nothing
    return WeaklyCompressibleSPHSystem(ic; state_equation=eos, density_diffusion=dd,
                                       kwargs...)
end

function problem(f, boundary, slip, ends; box=nothing, motion=nothing,
                 backend=SerialBackend())
    model = BoundaryModelDummyParticles(boundary; fluid_system=f,
                                        gradient_correction=nothing,
                                        boundary_density_calculator=AdamiPressureExtrapolation())
    wall = WallBoundarySystem(boundary, model; free_slip=slip, prescribed_motion=motion)
    semi = Semidiscretization(f, wall; parallelization_backend=backend,
                              neighborhood_search=GridNeighborhoodSearch{ndims(f)}(;
                                                                                   periodic_box=box))
    return semidiscretize(semi, (0.0, ends); reset_threads=false)
end

function rhs(ode, t=0.0)
    v, u = ode.u0.x
    dv = zero(v)
    ode.p.semi.update_callback_used[] = true
    TP.kick!(dv, v, u, ode.p, t)
    GC.@preserve dv return Array(TP.wrap_v(dv, first(ode.p.semi.systems), ode.p.semi))
end

function flow(ode, time, c; count=11, tight=false)
    times = range(0.0, time; length=count)
    result = @timed V.integrate(ode, NU, c, times; dt_factor=tight ? 0.5 : 1.0,
                                tol_factor=tight ? 0.1 : 1.0)
    sol = result.value
    sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete solve $(sol.retcode) through $(last(sol.t))")
    return sol, (; seconds=result.time, steps=sol.stats.naccept,
                 rejected=sol.stats.nreject)
end

function rel(values, reference, weight)
    sqrt(dot(weight, abs2.(values-reference)) / dot(weight, abs2.(reference)))
end
rms(values, weight) = sqrt(dot(weight, abs2.(values)) / sum(weight))
function time_rms(values)
    sqrt((sum(abs2, values) - (first(values)^2+last(values)^2)/2)/(length(values)-1))
end

function vortex_setup(n, solver, kind, dim, c; backend=SerialBackend())
    dim in (2, 3) || error("expected dimension 2 or 3")
    dx = 1/n
    # Keep a whole tangential period across the oblique torus and a normal gap
    # greater than the full dummy and kernel band. The unrotated case uses
    # the same particle labels, masses and tangential period.
    tangent = dim == 2 ? 3.0 : 4.0
    pad_factor = dim == 2 ? 2.5 : 1.6
    h = pad_factor*dx
    kernel = WendlandC6Kernel{dim}()
    tank_size = dim==2 ? (tangent, 1.0) : (1.0, 1.0, tangent)
    tank = RectangularTank(dx, tank_size, tank_size, 1.0;
                           faces=dim==2 ? (false, false, true, true) :
                                 (false, false, true, true, false, false),
                           n_layers=ceil(Int, 2pad_factor))
    j = inv(sqrt(2.0))
    Q = if dim == 2
        kind === :rotated ? TP.SMatrix{2, 2}(j, j, -j, j) : one(TP.SMatrix{2, 2, Float64})
    else
        kind === :rotated ? TP.SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, j, j, 0.0, -j, j) :
        one(TP.SMatrix{3, 3, Float64})
    end
    rotate(x) = Q * x
    local_coords(x) = transpose(Q)*x
    v_ref(x,
          t) = rotate(SVector{dim}(ntuple(i -> i<=2 ?
                                               V.velocity(local_coords(x), t, NU)[i] : 0.0,
                                          dim)))
    p_ref(x, t) = V.pressure(local_coords(x), t, NU)
    p(x) = p_ref(x, 0.0)
    ic = InitialCondition(; coordinates=Q*tank.fluid.coordinates, pressure=p,
                          velocity=x->v_ref(x, 0.0),
                          density=x -> solver===:edac ? 1.0 : 1+p(x)/c^2,
                          particle_spacing=dx)
    boundary = InitialCondition(; coordinates=Q*tank.boundary.coordinates, density=1.0,
                                particle_spacing=dx)
    f = fluid(solver, ic, kernel, h, c; viscosity=ViscosityAdami(nu=NU),
              shifting=ConsistentShiftingSun2019(sound_speed_factor=Float64(0.1f0)*10/c),
              diffusion=true)
    normal = Q[:, 2]
    geometry = ParallelPlanes(normal, 0.0, 1.0)
    opts = (; reflect_continuity=true, reflect_edac=solver===:edac)
    slip = kind===:planar ? PlanarFreeSlip(; axis=2, lower=0, upper=1, opts...) :
           FreeSlip(geometry; opts...)
    pad = (ceil(Int, 2pad_factor))*dx+2h
    side = tangent/sqrt(2)
    if kind===:rotated
        # A single Cartesian-period shift also changes the normal coordinate
        # by tangent/2. Keep the corresponding translated fluid strips apart.
        tangent/2 > 1+pad || error("rotated channel's normal periodic gap is too small")
        box = PeriodicBox(min_corner=dim==2 ? (0.0, 0.0) : (0.0, 0.0, 0.0),
                          max_corner=dim==2 ? (side, side) : (1.0, side, side))
    else
        box = PeriodicBox(min_corner=dim==2 ? (0.0, -pad) : (0.0, -pad, 0.0),
                          max_corner=dim==2 ? (tangent, 1+pad) : (1.0, 1+pad, tangent))
    end
    ends = dim==2 ? 0.1 : 0.05
    ode = problem(f, boundary, slip, ends; box, backend)
    return ode, Q, v_ref, p_ref, ends
end

function vortex(n, solver, kind, dim, c; tight=false, backend=SerialBackend(),
                end_time=nothing)
    ode, Q, v_ref, p_ref, ends = vortex_setup(n, solver, kind, dim, c; backend)
    if !isnothing(end_time)
        ends = end_time
        ode = TP.SciMLBase.remake(ode; tspan=(0.0, ends))
    end
    f = first(ode.p.semi.systems)
    mass = f.mass
    data = rhs(ode)
    acceleration = sum((mass[i] * SVector{dim}(data[1:dim, i]) for i in eachindex(mass))) /
                   sum(mass)
    sol, stats = flow(ode, ends, c; tight)
    normal = Q[:, 2]
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        semi = ode.p.semi
        TP.update_systems_and_nhs(v, u, semi, t)
        GC.@preserve v u begin
            coords = TP.wrap_u(u, f, semi)
            vf = TP.wrap_v(v, f, semi)
            dp = TP.current_pressure(vf, f)-[p_ref(x, t) for x in eachcol(coords)]
            dp .-= dot(dp, mass)/sum(mass)
            pr = [p_ref(x, t) for x in eachcol(coords)]
            d = [V.distance_to_wall(dot(normal, x)) for x in eachcol(coords)]
            mask = d .< TP.compact_support(f, f)
            vel = [v_ref(x, t) for x in eachcol(coords)]
            err = [TP.current_velocity(vf, f, i)-vel[i] for i in eachindex(mass)]
            speed = norm.(vel)
            vr = rms(norm.(err), mass)/rms(speed, mass)
            en = dot.(err, Ref(normal))
            et = norm.(err .- en .* Ref(normal))
            nr = rms(en[mask], mass[mask])/rms(speed[mask], mass[mask])
            tr = rms(et[mask], mass[mask])/rms(speed[mask], mass[mask])
            return (; t, velocity=vr, normal=nr, tangential=tr,
                    pressure=rms(dp[mask], mass[mask])/rms(pr[mask], mass[mask]),
                    clearance=minimum(d)*n)
        end
    end
    return (; n, solver, kind, dim, c, tight, end_time=ends, fluid_particles=length(mass),
            stats...,
            velocity=time_rms([r.velocity for r in rows]),
            normal=maximum(r->r.normal, rows),
            tangential=maximum(r->r.tangential, rows),
            pressure=maximum(r->r.pressure, rows),
            clearance=minimum(r->r.clearance, rows), net_acceleration=norm(acceleration)),
           rows
end

function wave_setup(n, solver, kind, oscillating; backend=SerialBackend(),
                    end_time=oscillating ? 0.5 : 0.6)
    dx = 1/n
    c = 10.0
    width = 0.5
    time = end_time
    d(t) = oscillating ? ACCELERATION*(1-cos(OMEGA*t))/OMEGA^2 : 0.0
    u(t) = oscillating ? ACCELERATION*sin(OMEGA*t)/OMEGA : 0.0
    motion = oscillating ? PrescribedMotion((x, t)->x+SVector(0, d(t)), t->true) : nothing
    tank = RectangularTank(dx, (width, 1.0), (width, 1.0), 1.0;
                           faces=(false, false, true, true), n_layers=5)
    p(x) = oscillating ? 0.0 : ACOUSTIC_P*cospi(x[2])
    ic = InitialCondition(; coordinates=tank.fluid.coordinates, pressure=p,
                          density=x->solver===:edac ? 1.0 : 1+p(x)/c^2, particle_spacing=dx)
    f = fluid(solver, ic, WendlandC6Kernel{2}(), 2.5dx, c)
    g = ParallelPlanes((0.0, 1.0), 0.0, 1.0)
    opts = (; reflect_viscosity=false, reflect_continuity=true, reflect_edac=solver===:edac)
    slip = if kind===:planar
        PlanarFreeSlip(; axis=2, lower=0.0, upper=1.0, opts...)
    elseif kind===:geometry
        FreeSlip(g; opts...)
    else
        nothing
    end
    box = PeriodicBox(min_corner=(0.0, -0.5), max_corner=(width, 1.5))
    return problem(f, tank.boundary, slip, time; box, motion, backend), d, u, time, c
end

function wave(n, solver, kind, oscillating; tight=false, backend=SerialBackend(),
              end_time=oscillating ? 0.5 : 0.6, samples=121)
    ode, d, u, time, c = wave_setup(n, solver, kind, oscillating; backend, end_time)
    sol, stats = flow(ode, time, c; count=samples, tight)
    semi = ode.p.semi
    f = first(semi.systems)
    mass = f.mass
    rows = map(sol.u, sol.t) do state, t
        v, x = state.x
        TP.update_systems_and_nhs(v, x, semi, t)
        GC.@preserve v x begin
            coords = TP.wrap_u(x, f, semi)
            vf = TP.wrap_v(v, f, semi)
            y = coords[2, :] .- d(t)
            w = vf[2, :] .- u(t)
            p = [TP.current_pressure(vf, f, i) for i in eachindex(mass)]
            p .-= dot(p, mass)/sum(mass)
            yc, ys = cospi.(y), sinpi.(y)
            m1 = dot(p .* mass, yc)/dot(mass, abs2.(yc))
            m2 = dot(w .* mass, ys)/dot(mass, abs2.(ys))
            pref,
            wref = if oscillating
                # Forced linear acoustics in the translating frame. The sine
                # expansion of the uniform frame acceleration uses odd modes.
                pe, we = zero(p), zero(w)
                for k in 1:2:63
                    omega = c*k*pi
                    b = 4ACCELERATION/(k*pi)/(omega^2-OMEGA^2)
                    pe .+= (c^2*k*pi*b*(cos(OMEGA*t)-cos(omega*t))) .* cospi.(k*y)
                    we .+= (b*(OMEGA*sin(OMEGA*t)-omega*sin(omega*t))) .* sinpi.(k*y)
                end
                pe .-= dot(pe, mass)/sum(mass)
                pe, we
            else
                ACOUSTIC_P*cospi(c*t) .* yc, (ACOUSTIC_P/c)*sinpi(c*t) .* ys
            end
            scale = oscillating ? ACCELERATION : ACOUSTIC_P
            # Two-row wall extrapolation in the moving reference frame.
            leakage = 0.0
            for side in (0, 1)
                dist = abs.(y .- side)
                r1, r2 = dist .< 1/n, (dist .>= 1/n) .& (dist .< 2/n)
                v1, v2 = mean(w[r1]), mean(w[r2])
                d1, d2 = mean(dist[r1]), mean(dist[r2])
                leakage = max(leakage, abs((d2*v1-d1*v2)/(d2-d1))*c/scale)
            end
            return (; t, p_mode=m1, u_mode=m2, amplitude=hypot(m1, c*m2)/scale,
                    phase_error=oscillating ? 0.0 : angle(complex(m1, c*m2)*cis(-c*pi*t)),
                    p_error=rms(p-pref, mass)/scale, u_error=c*rms(w-wref, mass)/scale,
                    tangential=c*rms(vf[1, :], mass)/scale,
                    leakage, clearance=minimum(V.distance_to_wall.(y))*n)
        end
    end
    return (; n, solver, kind, oscillating, tight, end_time=time, c, stats...,
            amplitude=last(rows).amplitude, phase_error=last(rows).phase_error,
            max_phase=maximum(r->abs(r.phase_error), rows),
            pressure=time_rms([r.p_error for r in rows]),
            velocity=time_rms([r.u_error for r in rows]),
            leakage=maximum(r->r.leakage, rows), tangential=maximum(r->r.tangential, rows),
            clearance=minimum(r->r.clearance, rows)), rows
end

function polar_cloud(n, rmin, rmax)
    dx = 1/n
    ml = round(Int, (rmax-rmin)*n)
    xx = SVector{2, Float64}[]
    volumes = Float64[]
    for k in 1:ml
        r = rmin + (k-0.5)*dx
        m = max(3, round(Int, 2pi*r*n))
        for i in 1:m
            s, c = sincospi(2(i-0.5)/m)
            push!(xx, SVector(r*c, r*s))
            push!(volumes, 2pi*r*dx/m)
        end
    end
    return stack(xx), volumes
end

const ANGULAR_COEFFS = (0.7, 0.0, -0.6, 0.4)

function sampled_radius(radius, n)
    # Keep the polygon edge length of order Δx. A fitted circle is deliberately
    # a one-parameter comparison of geometric error, not a facet-wall solver.
    m = ceil(Int, 2pi*radius*n)
    direction(phi) = SVector(cos(phi), sin(phi))
    vertices = stack([radius*direction(2pi*i/m) for i in 0:(m - 1)])
    samples = [(radius+r/n)*direction(2pi*(i+0.37)/m) for i in 0:(m - 1)
               for r in (-1.5, -0.5, 0.5, 1.5)]
    elapsed = @elapsed sdf = TP.SignedDistanceField(TP.Polygon(vertices), 1/n;
                                                    points=samples)
    coordinates = sdf.positions .- sdf.distances .* sdf.normals
    fit = mean(norm, coordinates)
    return (; n, radius, facets=m, samples=length(sdf.positions), fitted_radius=fit,
            signed_distance_rms=sqrt(mean(abs2,
                                          sdf.distances .- (norm.(sdf.positions) .- radius))),
            normal_rms=sqrt(mean(abs2,
                                 norm.(sdf.normals .- sdf.positions ./ norm.(sdf.positions)))),
            projection_rms=sqrt(mean(abs2,
                                     norm.(coordinates .-
                                           radius .* sdf.positions ./ norm.(sdf.positions)))),
            build_seconds=elapsed)
end

function shell_setup(n, kind, swirl; frozen=false, backend=SerialBackend(),
                     viscosity=true, viscous_operator=:adami, curvature_pressure=false,
                     wall_geometry=nothing)
    dx = 1/n
    inner, outer = swirl ? 0.5 : 0.0, 1.0
    coords, volumes = polar_cloud(n, inner, outer)
    boundary_coords, boundary_vol = polar_cloud(n, outer, outer+4dx)
    if swirl
        y, v = polar_cloud(n, inner-4dx, inner)
        boundary_coords = hcat(boundary_coords, y)
        append!(boundary_vol, v)
    end
    boundary = InitialCondition(; coordinates=boundary_coords, density=1.0,
                                mass=boundary_vol, particle_spacing=dx)
    s(r) = (r-inner)/(outer-inner)
    omega(r) = swirl ? evalpoly(s(r), ANGULAR_COEFFS) : 0.7
    velocity(x) = omega(norm(x))*SVector(-x[2], x[1])
    # Integrate dp/dr = r*omega² from the inner radius. Uniform-density EDAC
    # with zero numerical pressure diffusivity admits this steady solution.
    function pressure(x)
        frozen && return 0.0
        r = norm(x)
        swirl || return 0.7^2*r^2/2
        w = outer-inner
        y = s(r)
        return sum(ANGULAR_COEFFS[i] * ANGULAR_COEFFS[j] * w *
                   (inner*y^(i+j-1)/(i+j-1)+w*y^(i+j)/(i+j)) for i in 1:4, j in 1:4)
    end
    function viscous(x)
        swirl || return zero(x)
        r = norm(x)
        y = s(r)
        w = outer-inner
        lap = 3*(-1.2y+1.2y^2)/w + r*(-1.2+2.4y)/w^2
        return NU*lap*SVector(-x[2], x[1])/r
    end
    ic = InitialCondition(; coordinates=coords, density=1.0, mass=volumes,
                          pressure, velocity, particle_spacing=dx)
    source(x, v, rho, p, t) = -viscous(x)
    f = fluid(:edac, ic, WendlandC6Kernel{2}(), 2dx, 10.0;
              viscosity=viscosity ? ViscosityAdami(nu=NU) : nothing,
              source_terms=swirl && !frozen ? source : nothing)
    geometry = RadialShell((0.0, 0.0), outer; inner)
    g = if !isnothing(wall_geometry)
        wall_geometry
    elseif kind===:sampled
        ri = swirl ? sampled_radius(inner, n).fitted_radius : 0.0
        RadialShell((0.0, 0.0), sampled_radius(outer, n).fitted_radius; inner=ri)
    else
        geometry
    end
    slip = kind in (:geometry, :sampled) ?
           FreeSlip(g; reflect_continuity=true, reflect_edac=true,
                    viscous_operator, curvature_pressure) : nothing
    return problem(f, boundary, slip, 0.1; backend), geometry, pressure, velocity, viscous
end

function no_slip_couette(n; tight=false, backend=SerialBackend())
    dx = 1/n
    ri, ro = 0.5, 1.0
    wi, wo = 0.6, 0.1
    a = (wo*ro^2-wi*ri^2)/(ro^2-ri^2)
    b = (wi-wo)*ri^2*ro^2/(ro^2-ri^2)
    vel(x) = (a+b/sum(abs2, x))*SVector(-x[2], x[1])
    p(x) = a^2*(sum(abs2, x)-ri^2)/2 + 2a*b*log(norm(x)/ri) + b^2*(1/ri^2-1/sum(abs2, x))/2
    function setup(frozen)
        coords, volumes = polar_cloud(n, ri, ro)
        ic = InitialCondition(; coordinates=coords, density=1.0, mass=volumes,
                              pressure=frozen ? 0.0 : p, velocity=vel, particle_spacing=dx)
        f = fluid(:edac, ic, WendlandC6Kernel{2}(), 2dx, 10.0;
                  viscosity=ViscosityAdami(nu=NU))
        walls = map(((ri-4dx, ri, wi), (ro, ro+4dx, wo))) do (rmin, rmax, omega)
            x, volume = polar_cloud(n, rmin, rmax)
            boundary = InitialCondition(; coordinates=x, density=1.0, mass=volume,
                                        particle_spacing=dx)
            model = BoundaryModelDummyParticles(boundary; fluid_system=f,
                                                gradient_correction=nothing,
                                                viscosity=ViscosityAdami(nu=NU))
            function rotate(x, t)
                s, c = sincos(omega*t)
                return SVector(c*x[1]-s*x[2], s*x[1]+c*x[2])
            end
            motion = PrescribedMotion(rotate, t->true)
            WallBoundarySystem(boundary, model; prescribed_motion=motion)
        end
        semi = Semidiscretization(f, walls...; parallelization_backend=backend,
                                  neighborhood_search=GridNeighborhoodSearch{2}())
        return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    end
    frozen = setup(true)
    semi = frozen.p.semi
    f, iw, ow = semi.systems
    v, u = frozen.u0.x
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    torques = map((iw, ow)) do wall
        dv = zero(v)
        TP.interact!(dv, v, u, f, wall, semi)
        GC.@preserve dv begin
            rates = TP.wrap_v(dv, f, semi)
            sum(f.mass[i]*cross2(f.initial_condition.coordinates[:, i], rates[1:2, i])
                for i in eachindex(f.mass))
        end
    end
    ode = setup(false)
    f = first(ode.p.semi.systems)
    sol, stats = flow(ode, 0.1, 10.0; tight)
    g = RadialShell((0.0, 0.0), ro; inner=ri)
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        TP.update_systems_and_nhs(v, u, ode.p.semi, t)
        GC.@preserve v u begin
            vf = TP.wrap_v(v, f, ode.p.semi)
            x = [SVector{2}(z) for z in eachcol(TP.wrap_u(u, f, ode.p.semi))]
            speed = vel.(x)
            ve = [TP.current_velocity(vf, f, i) for i in eachindex(f.mass)]-speed
            pr = p.(x)
            dp = TP.current_pressure(vf, f)-pr
            dp .-= dot(dp, f.mass)/sum(f.mass)
            pr .-= dot(pr, f.mass)/sum(f.mass)
            return (; t, velocity=rms(norm.(ve), f.mass)/rms(norm.(speed), f.mass),
                    pressure=rms(dp, f.mass)/rms(pr, f.mass),
                    clearance=n*minimum(z->wall_state(g, z).distance, x))
        end
    end
    return (; n, kind=:no_slip, tight, stats..., inner_torque=torques[1],
            outer_torque=torques[2],
            reference_torque=4pi*NU*b, velocity=time_rms([r.velocity for r in rows]),
            pressure=maximum(r->r.pressure, rows), clearance=minimum(r->r.clearance, rows)),
           rows
end

cross2(x, y) = x[1]*y[2]-x[2]*y[1]

function curved(n, kind, swirl; tight=false, backend=SerialBackend(),
                viscous_operator=:adami, curvature_pressure=false)
    ode, g, p_ref, v_ref,
    a_ref = shell_setup(n, kind, swirl; backend,
                        viscous_operator, curvature_pressure)
    frozen, _, _, _, _ = shell_setup(n, kind, swirl; frozen=true, backend, viscous_operator)
    f = first(ode.p.semi.systems)
    x = eachcol(f.initial_condition.coordinates)
    mass = f.mass
    band = [wall_state(g, SVector{2}(z)).distance < TP.compact_support(f, f) for z in x]
    da = rhs(frozen)
    target = a_ref.(x)
    computed = [SVector(da[1, i], da[2, i]) for i in eachindex(mass)]
    scale = NU*rms(norm.(v_ref.(x)), mass)
    viscous = rms(norm.(computed-target)[band], mass[band])/scale
    viscous_torque = abs(sum(mass .* cross2.(SVector{2}.(x), computed)))/sum(mass)
    sol, stats = flow(ode, 0.1, 10.0; tight)
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        semi = ode.p.semi
        TP.update_systems_and_nhs(v, u, semi, t)
        GC.@preserve v u begin
            vf = TP.wrap_v(v, f, semi)
            x = [SVector{2}(z) for z in eachcol(TP.wrap_u(u, f, semi))]
            vel = [TP.current_velocity(vf, f, i) for i in eachindex(mass)]
            ve = vel-v_ref.(x)
            vr = rms(norm.(ve), mass)/rms(norm.(v_ref.(x)), mass)
            radial = rms(dot.(ve, x ./ norm.(x)), mass)/rms(norm.(v_ref.(x)), mass)
            p = p_ref.(x)
            dp = TP.current_pressure(vf, f)-p
            dp .-= dot(dp, mass)/sum(mass)
            p .-= dot(p, mass)/sum(mass)
            pressure = rms(dp, mass)/rms(p, mass)
            angular = dot(mass, cross2.(x, vel))/sum(mass)
            return (; t, velocity=vr, radial, pressure, angular,
                    clearance=n*minimum(z->wall_state(g, z).distance, x))
        end
    end
    return (; n, kind, swirl, tight, stats..., viscous, viscous_torque,
            velocity=time_rms([r.velocity for r in rows]),
            radial=maximum(r->r.radial, rows),
            pressure=maximum(r->r.pressure, rows), clearance=minimum(r->r.clearance, rows),
            angular_drift=(last(rows).angular-first(rows).angular)/first(rows).angular),
           rows
end

function save(path, row, history)
    ispath(path) && error("use a fresh directory: $path")
    mkpath(path)
    CSV.write(joinpath(path, "result.csv"), [row])
    CSV.write(joinpath(path, "history.csv"), history)
    all(x->!(x isa AbstractFloat) || isfinite(x), row) || error("nonfinite metrics")
    row.clearance >= 0 || error("sampled wall crossing: $(row.clearance)")
    return nothing
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    P = SlipWallPhase5
    length(ARGS)==8 || error("usage: run.jl path case n solver variant dimension c tight")
    path, case, n, solver, kind, dim, c, tight = ARGS
    n, dim, c, tight = parse(Int, n), parse(Int, dim), parse(Float64, c), parse(Bool,
                                                                                tight)
    backend = Threads.nthreads() == 1 ? P.SerialBackend() : P.TP.ThreadsStaticBackend()
    results = if case=="vortex"
        P.vortex(n, Symbol(solver), Symbol(kind), dim, c; tight, backend)
    elseif case in ("acoustic", "oscillation")
        P.wave(n, Symbol(solver), Symbol(kind), case=="oscillation"; tight, backend)
    elseif case in ("disk", "couette")
        P.curved(n, Symbol(kind), case=="couette"; tight, backend)
    elseif case=="couette_noslip"
        P.no_slip_couette(n; tight, backend)
    else
        error("unknown case $case")
    end
    P.save(path, results...)
end
