module SlipWallPhase6

using TrixiParticles, CSV
using LinearAlgebra: dot, norm
include("../phase5/run.jl")
const P5 = SlipWallPhase5
const TP = TrixiParticles
const RI, RO = 0.5, 1.0
const WI, WO = 0.6, 0.1
const NU = P5.NU
const A = (WO*RO^2-WI*RI^2)/(RO^2-RI^2)
const B = (WI-WO)*RI^2*RO^2/(RO^2-RI^2)
const EXACT_TORQUE = 4pi*NU*B

turn(x) = SVector(-x[2], x[1])
couette_velocity(x) = (A+B/sum(abs2, x))*turn(x)
function couette_pressure(x)
    A^2*(sum(abs2, x)-RI^2)/2 + 2A*B*log(norm(x)/RI) +
    B^2*(1/RI^2-1/sum(abs2, x))/2
end
surface_velocity(x) = (norm(x)<(RI+RO)/2 ? WI : WO)*turn(x)
trapz(y, t) = sum((y[i]+y[i-1])*(t[i]-t[i-1])/2 for i in 2:length(t))

function fluid_wall_acceleration(f, w, v, u, semi)
    dv = zero(v)
    TP.interact!(dv, v, u, f, w, semi)
    GC.@preserve dv begin
        return Array(TP.wrap_v(dv, f, semi)[1:2, :])
    end
end

function couette_setup(n, kind; frozen=false)
    dx = 1/n
    coords, vol = P5.polar_cloud(n, RI, RO)
    ic = InitialCondition(; coordinates=coords, density=1.0, mass=vol,
                          velocity=couette_velocity,
                          pressure=frozen ? 0.0 : couette_pressure, particle_spacing=dx)
    f = P5.fluid(:edac, ic, WendlandC6Kernel{2}(), 2dx, 10.0;
                 viscosity=ViscosityAdami(nu=NU))
    faces = map(((RI-4dx, RI, WI), (RO, RO+4dx, WO))) do (rmin, rmax, omega)
        x, area = P5.polar_cloud(n, rmin, rmax)
        boundary = InitialCondition(; coordinates=x, density=1.0, mass=area,
                                    particle_spacing=dx)
        return boundary, omega
    end
    if kind in (:image, :image_pressure)
        slip = NoSlip(RadialShell((0.0, 0.0), RO; inner=RI); wall_velocity=surface_velocity,
                      reflect_continuity=true, reflect_edac=true,
                      curvature_pressure=kind === :image_pressure)
        return P5.problem(f, union(first(faces[1]), first(faces[2])), slip, 0.1)
    end
    walls = map(faces) do (boundary, omega)
        model = BoundaryModelDummyParticles(boundary; fluid_system=f,
                                            gradient_correction=nothing,
                                            viscosity=kind === :zero ? nothing :
                                                      ViscosityAdami(nu=NU))
        function rotate(x, t)
            s, c = sincos(omega*t)
            return c*x+s*turn(x)
        end
        WallBoundarySystem(boundary, model;
                           prescribed_motion=PrescribedMotion(rotate, t->true))
    end
    semi = Semidiscretization(f, walls...; neighborhood_search=GridNeighborhoodSearch{2}(),
                              parallelization_backend=SerialBackend())
    return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
end

# The physical wall traction is mu*r*d(u_theta/r)/dr. Fit the angular velocity
# profile near the wall, anchored to the prescribed value at the physical radius.
function strain_torque(x, v, masses, dx, radius, omega, sign)
    rs = norm.(x)
    idx = findall(r -> abs(r-radius)<3.2dx, rs)
    s = (rs[idx] .- radius) ./ dx
    delta = [P5.cross2(x[i], v[i])/rs[i]^2-omega for i in idx]
    w = masses[idx] .* (1 .- abs.(s) ./ 3.2) .^ 2
    a, b, c = dot(w, s .^ 2), dot(w, s .^ 3), dot(w, s .^ 4)
    D = a*c-b^2
    D > eps()*a*c || error("deficient torque probe at r=$radius")
    gradient = (c * dot(w, s .* delta) - b * dot(w, s .^ 2 .* delta)) / (D * dx)
    return sign*2pi*NU*radius^3*gradient
end

function couette(n, kind; tight=false)
    ode = couette_setup(n, kind)
    semi = ode.p.semi
    f = first(semi.systems)
    frozen = couette_setup(n, kind; frozen=true)
    fs = frozen.p.semi
    v, u = frozen.u0.x
    TP.update_systems_and_nhs(v, u, fs, 0.0)
    fn = first(fs.systems)
    x0 = [SVector{2}(z) for z in eachcol(fn.initial_condition.coordinates)]
    if kind in (:image, :image_pressure)
        a = fluid_wall_acceleration(fn, last(fs.systems), v, u, fs)
        rate = fn.mass .* P5.cross2.(x0, eachcol(a))
        inner = norm.(x0) .< (RI+RO)/2
        pair = (sum(rate[inner]), sum(rate[.!inner]))
    else
        pair = map(Base.tail(fs.systems)) do w
            accel = fluid_wall_acceleration(fn, w, v, u, fs)
            dot(fn.mass, P5.cross2.(x0, eachcol(accel)))
        end
    end
    ref = RadialShell((0.0, 0.0), RO; inner=RI)
    sol, stats = P5.flow(ode, 0.1, 10.0; tight)
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        TP.update_systems_and_nhs(v, u, semi, t)
        GC.@preserve v u begin
            x = [SVector{2}(z) for z in eachcol(TP.wrap_u(u, f, semi))]
            vf = TP.wrap_v(v, f, semi)
            vel = [TP.current_velocity(vf, f, i) for i in eachindex(x)]
            target = couette_velocity.(x)
            pr = couette_pressure.(x)
            dp = TP.current_pressure(vf, f)-pr
            dp .-= dot(f.mass, dp)/sum(f.mass)
            pr .-= dot(f.mass, pr)/sum(f.mass)
            inner = strain_torque(x, vel, f.mass, 1/n, RI, WI, -1)
            outer = strain_torque(x, vel, f.mass, 1/n, RO, WO, 1)
            return (; t,
                    velocity=P5.rms(norm.(vel-target),
                                    f.mass)/P5.rms(norm.(target), f.mass),
                    pressure=P5.rms(dp, f.mass)/P5.rms(pr, f.mass), inner, outer,
                    power=WI*inner+WO*outer,
                    clearance=n*minimum(z->wall_state(ref, z).distance, x))
        end
    end
    return (; n, kind, tight, stats..., pair_inner=pair[1], pair_outer=pair[2],
            reference=EXACT_TORQUE,
            inner_error=maximum(r->abs(r.inner/EXACT_TORQUE-1), rows),
            outer_error=maximum(r->abs(r.outer/EXACT_TORQUE+1), rows),
            work=trapz(getproperty.(rows, :power), sol.t),
            velocity=P5.time_rms(getproperty.(rows, :velocity)),
            pressure=maximum(r->r.pressure, rows),
            clearance=minimum(r->r.clearance, rows)), rows
end

function stokes(n, solver, kind; tight=false, capture=identity, end_time=0.25)
    dx, nu, ends = 1/n, 0.1, end_time
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true), n_layers=5,
                           velocity=x->SVector(sinpi(x[2]), 0.0))
    viscosity = ViscosityAdami(nu=nu)
    f = P5.fluid(solver, tank.fluid, WendlandC6Kernel{2}(), 2.5dx, 10.0; viscosity)
    boundary = BoundaryModelDummyParticles(tank.boundary; fluid_system=f,
                                           gradient_correction=nothing,
                                           viscosity=kind===:adami ? viscosity : nothing)
    slip = kind===:image ?
           NoSlip(ParallelPlanes((0.0, 1.0), 0.0, 1.0);
                  reflect_continuity=true, reflect_edac=solver===:edac) : nothing
    w = WallBoundarySystem(tank.boundary, boundary; free_slip=slip)
    box = PeriodicBox(min_corner=(0.0, -0.5), max_corner=(1.0, 1.5))
    semi = Semidiscretization(f, w;
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box),
                              parallelization_backend=SerialBackend())
    ode = semidiscretize(semi, (0.0, ends); reset_threads=false)
    v, u = ode.u0.x
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    drag_ratio = dot(f.mass, fluid_wall_acceleration(f, w, v, u, semi)[1, :])/(-2nu*pi)
    times = range(0.0, ends; length=21)
    sol = P5.V.integrate(ode, nu, 10.0, times; dt_factor=tight ? 0.5 : 1.0,
                         tol_factor=tight ? 0.1 : 1.0)
    sol.retcode==TP.SciMLBase.ReturnCode.Success && sol.t ≈ times ||
        error("incomplete Stokes solve")
    capture(sol)
    momentum0 = sum(f.mass .* sinpi.(f.initial_condition.coordinates[2, :]))
    rows = map(sol.u, sol.t) do state, t
        v, u = state.x
        GC.@preserve v u begin
            y = TP.wrap_u(u, f, semi)[2, :]
            vf = TP.wrap_v(v, f, semi)
            expected = exp(-nu*pi^2*t)
            ref = expected .* sinpi.(y)
            ux = [TP.current_velocity(vf, f, i)[1] for i in eachindex(y)]
            uy = [TP.current_velocity(vf, f, i)[2] for i in eachindex(y)]
            velocity = sqrt(sum(f.mass .* (abs2.(ux-ref)+abs2.(uy))) /
                            sum(f.mass .* abs2.(ref)))
            (; t, velocity, momentum=sum(f.mass .* ux)/momentum0, expected,
             clearance=n*minimum(P5.V.distance_to_wall.(y)))
        end
    end
    return (; n, solver, kind, tight, steps=sol.stats.naccept, rejected=sol.stats.nreject,
            drag_ratio,
            velocity=P5.time_rms(getproperty.(rows, :velocity)),
            momentum_error=maximum(r->abs(r.momentum-r.expected), rows),
            clearance=minimum(r->r.clearance, rows)), rows
end

function cavity_work(n, solver, kind; tight=false, periods=1)
    ode, d, u, time, c = P5.wave_setup(n, solver, kind, true; end_time=0.5periods)
    sol, stats = P5.flow(ode, time, c; count=120periods+1, tight)
    semi = ode.p.semi
    f, w = semi.systems
    rows = map(sol.u, sol.t) do state, t
        v, x = state.x
        TP.update_systems_and_nhs(v, x, semi, t)
        a = fluid_wall_acceleration(f, w, v, x, semi)
        force = dot(f.mass, a[2, :])
        GC.@preserve v x begin
            vf = TP.wrap_v(v, f, semi)
            coords = TP.wrap_u(x, f, semi)
            y = coords[2, :] .- d(t)
            p = [TP.current_pressure(vf, f, i) for i in eachindex(y)]
            p .-= dot(f.mass, p)/sum(f.mass)
            kinetic = dot(f.mass, abs2.(vf[1, :])+abs2.(vf[2, :]))/2
            elastic = dot(f.mass, abs2.(p))/(2c^2)
            force_ref = -0.5sum(k -> begin
                                    omega = c*k*pi
                                    b = 4P5.ACCELERATION/(k*pi)/(omega^2-P5.OMEGA^2)
                                    -2c^2*k*pi*b*(cos(P5.OMEGA*t)-cos(omega*t))
                                end, 1:2:63)
            (; t, force, force_ref, power=force*u(t), energy=kinetic+elastic,
             clearance=n*minimum(P5.V.distance_to_wall.(y)))
        end
    end
    work = trapz(getproperty.(rows, :power), sol.t)
    reference = getproperty.(rows, :force_ref)
    error = norm(getproperty.(rows, :force)-reference)/norm(reference)
    return (; n, solver, kind, tight, stats..., work,
            energy_change=(last(rows).energy-first(rows).energy),
            force_error=error, clearance=minimum(r->r.clearance, rows)), rows
end

function rigid_case(n; tight=false, capture=identity)
    dx, radius, g = 1/n, 0.18, 1.0
    center = SVector(0.5, 0.55)
    p0(x) = g*(1-x[2])
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true), n_layers=4)
    all_x = tank.fluid.coordinates
    body = map(x -> norm(x-center)<radius, eachcol(all_x))
    initial = InitialCondition(; coordinates=all_x[:, .!body], density=1.0, pressure=p0,
                               particle_spacing=dx)
    material = InitialCondition(; coordinates=all_x[:, body], density=1.2,
                                particle_spacing=dx,
                                velocity=x->0.5turn(x-center))
    kernel = WendlandC6Kernel{2}()
    h = 2dx
    f = EntropicallyDampedSPHSystem(initial; smoothing_kernel=kernel, smoothing_length=h,
                                    sound_speed=10.0, alpha=0.1,
                                    average_pressure_reduction=false,
                                    density_calculator=ContinuityDensity(),
                                    gradient_correction=GradientCorrection(),
                                    acceleration=(0.0, -g), viscosity=ViscosityAdami(nu=NU))
    model = BoundaryModelDummyParticles(material; fluid_system=f,
                                        initial_density=ones(count(body)),
                                        hydrodynamic_mass=fill(dx^2, count(body)),
                                        gradient_correction=nothing,
                                        viscosity=ViscosityAdami(nu=NU))
    rotor = RigidBodySystem(material; boundary_model=model, acceleration=(0.0, -g),
                            particle_spacing=dx)
    walls = WallBoundarySystem(tank.boundary,
                               BoundaryModelDummyParticles(tank.boundary; fluid_system=f,
                                                           gradient_correction=nothing))
    box = PeriodicBox(min_corner=(0.0, -0.5), max_corner=(1.0, 1.5))
    semi = Semidiscretization(f, rotor, walls;
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box),
                              parallelization_backend=SerialBackend())
    ode = semidiscretize(semi, (0.0, 0.05); reset_threads=false)
    sol, stats = P5.flow(ode, 0.05, 10.0; count=21, tight)
    capture(sol)
    history = map(sol.u, sol.t) do state, t
        v, u = state.x
        TP.update_systems_and_nhs(v, u, semi, t)
        af = fluid_wall_acceleration(f, rotor, v, u, semi)
        ds = zero(v)
        TP.reset_interaction_caches!(rotor)
        TP.interact!(ds, v, u, rotor, f, semi)
        ff = af*f.mass
        rf = rotor.force_per_particle
        fr = vec(sum(rf; dims=2))
        scale = max(norm(ff)+norm(fr), eps())
        GC.@preserve v u begin
            xf = TP.wrap_u(u, f, semi)
            xr = TP.wrap_u(u, rotor, semi)
            vf = TP.wrap_v(v, f, semi)
            vr = TP.wrap_v(v, rotor, semi)
            torque_f = dot(f.mass, P5.cross2.(eachcol(xf), eachcol(af)))
            torque_r = sum(P5.cross2.(eachcol(xr), eachcol(rf)))
            power_f = sum(f.mass[i]*dot(view(af, :, i), TP.current_velocity(vf, f, i))
                          for i in eachindex(f.mass))
            power_r = sum(dot(view(rf, :, i), TP.current_velocity(vr, rotor, i))
                          for i in eachindex(rotor.mass))
            energy_r = sum(rotor.mass[i]*(sum(abs2,
                                              TP.current_velocity(vr, rotor, i))/2+g*xr[2,
                                                                                        i])
                           for i in eachindex(rotor.mass))
            (; t, fluid_force_y=ff[2], body_force_y=fr[2], closure=norm(ff+fr)/scale,
             torque_f, torque_r,
             torque_residual=abs(torque_f+torque_r)/max(abs(torque_f)+abs(torque_r), eps()),
             power_f, power_r, energy_r,
             clearance=minimum(P5.V.distance_to_wall.(xr[2, :]))*n)
        end
    end
    work = trapz(getproperty.(history, :power_r), sol.t)
    return (; n, tight, stats..., closure=maximum(r->r.closure, history),
            torque_residual=maximum(r->r.torque_residual, history),
            peak_body_torque=maximum(r->abs(r.torque_r), history),
            body_work=work, fluid_work=trapz(getproperty.(history, :power_f), sol.t),
            body_energy_change=(last(history).energy_r-first(history).energy_r),
            initial_buoyancy_ratio=(first(history).body_force_y/(g*count(body)*dx^2)),
            material_mass=sum(rotor.mass), hydrodynamic_mass=sum(model.hydrodynamic_mass),
            clearance=minimum(r->r.clearance, history)), history
end

function run(out, phase, solver)
    mkpath(out)
    path = joinpath(out, "$phase-$solver.csv")
    ispath(path) && error("use a fresh directory")
    phase in (:couette, :cavity, :stokes, :rigid) || throw(ArgumentError("unknown phase"))
    ns = phase===:couette ? (24, 32, 48) : phase===:cavity ? (32, 64, 96) : (16, 32, 64)
    kinds = phase===:cavity ? (:ordinary, :geometry) :
            phase===:rigid ? (:rigid,) :
            phase===:couette ? (:adami, :image, :image_pressure, :zero) :
            (:adami, :image, :zero)
    for n in ns, kind in kinds, tight in (false, true)
        tight &&
            !(phase === :cavity ? (kind===:geometry && n>=64) :
              (kind in (:image, :image_pressure, :rigid) && n in ns[2:3])) && continue
        row, history = if phase===:couette
            couette(n, kind; tight)
        elseif phase===:cavity
            cavity_work(n, solver, kind; tight)
        elseif phase===:rigid
            rigid_case(n; tight)
        else
            stokes(n, solver, kind; tight)
        end
        row.clearance >= 0 && all(x->!(x isa AbstractFloat) || isfinite(x), row) ||
            error("invalid result $row")
        CSV.write(joinpath(out, "$(phase)-$(solver)-$(n)-$(kind)-$(tight).csv"), history)
        CSV.write(path, [row]; append=isfile(path))
    end
end

function long_cavity(out)
    mkpath(out)
    path = joinpath(out, "cavity_long-edac.csv")
    ispath(path) && error("use a fresh directory")
    for n in (32, 64), kind in (:ordinary, :geometry)
        row, history = cavity_work(n, :edac, kind; periods=2)
        CSV.write(joinpath(out, "cavity_long-edac-$n-$kind-false.csv"), history)
        CSV.write(path, [row]; append=isfile(path))
    end
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("usage: run.jl output couette|stokes|cavity|rigid edac|wcsph")
    if ARGS[2] == "cavity_long"
        SlipWallPhase6.long_cavity(ARGS[1])
    else
        SlipWallPhase6.run(ARGS[1], Symbol(ARGS[2]), Symbol(ARGS[3]))
    end
end
