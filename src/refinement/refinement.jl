# Parameters of particle refinement after Haftu et al. (2022). A fluid system with
# `particle_refinement=ParticleRefinement(...)` stores one smoothing length per particle.
struct ParticleRefinement{ELTYPE, RC, SP, SC}
    # Largest ratio (> 1) between the target spacings of neighboring particles
    spacing_ratio::ELTYPE
    # Smallest target spacing. This is not enforced for static boundaries or solution
    # criteria (only the default number of startup rounds uses it), while
    # `OpenBoundarySystem` spacings in `SpatialRefinementCriterion` are clamped to
    # `[min_spacing, max_spacing]`.
    min_spacing             :: ELTYPE
    max_spacing             :: ELTYPE # Largest target spacing
    smoothing_length_factor :: ELTYPE # Smoothing length divided by the particle spacing
    # Converts a particle mass into a particle spacing. Also the `ρ₀` of the EOS term of
    # the EDAC pressure evolution, so it must be the rest density of the fluid.
    reference_density   :: ELTYPE
    refinement_criteria :: RC     # Tuple of refinement criteria
    splitting_pattern   :: SP     # How a particle is split (e.g., `HexagonalSplitting`)
    # Particles heavier than `max_mass_factor * m_ref` are split, where `m_ref` is the mass
    # that corresponds to the target spacing of the particle (see `reference_mass`).
    max_mass_factor     :: ELTYPE
    min_mass_factor     :: ELTYPE # Merge limit after splitting, see `merge_particles!`
    refinement_shifting :: SC     # Shifting after splitting and merging, see `shift_particles!`
end

"""
    ParticleRefinement(; spacing_ratio, min_spacing, max_spacing, reference_density,
                       smoothing_length_factor=1.2,
                       refinement_criteria=SpatialRefinementCriterion(),
                       splitting_pattern=HexagonalSplitting(),
                       max_mass_factor=1.05, min_mass_factor=0.5,
                       refinement_shifting=ShiftingHaftu())

Adaptive particle refinement for fluid systems following
[Haftu et al. (2022)](@cite Haftu2022), to be passed as `particle_refinement` to an
[`EntropicallyDampedSPHSystem`](@ref) or a [`WeaklyCompressibleSPHSystem`](@ref).

Every particle has a target spacing of at most `max_spacing`.
The refinement criteria set the target spacing in some regions, and the target spacing of
all other particles is graded from there (Alg. 1 and 4 in Haftu et al.).
Particles that are too heavy for their target spacing are split, and light particles are
merged (Alg. 2 and 3). The particles are then shifted to a regular distribution, and
their smoothing lengths are computed from the masses of their neighbors (Eq. 35).
The mass of a particle with spacing `Δs` is `reference_density * Δs^ndims`.

Refinement is applied by the [`ParticleRefinementCallback`](@ref), which also builds the
graded particle distribution before the time integration starts.
Without this callback, the particles are not refined.
The fluid system needs a `buffer_size`, since splitting activates buffer particles.

With a [`FullGridCellList`](@ref), the cells of the neighborhood searches that store the
particles of a fluid with refinement hold many more particles than without refinement,
since the cell size is determined by the coarsest particles. Therefore, the
`max_points_per_cell` of these cell lists is increased automatically to seven times the
number of particles in a cell with a uniform distribution at `min_spacing`.
A larger `max_points_per_cell` passed to the cell list is kept.

# Keywords
- `spacing_ratio`:           Largest ratio between the target spacings of neighboring
                             particles. The target spacing of a particle in a uniform
                             region grows by this factor per refinement call, up to
                             `max_spacing`.
- `min_spacing`:             Smallest spacing the simulation is meant to resolve. It is only
                             used for the default `n_startup_rounds` of the
                             [`ParticleRefinementCallback`](@ref); the target spacing is
                             not limited by it, so a refinement criterion can request a
                             smaller spacing.
- `max_spacing`:             Largest target spacing.
- `reference_density`:       Density that relates the mass of a particle to its spacing.
- `smoothing_length_factor`: Ratio between smoothing length and particle spacing.
- `refinement_criteria`:     A refinement criterion or a tuple of refinement criteria that
                             set the target spacing, see [`SpatialRefinementCriterion`](@ref)
                             and [`SolutionRefinementCriterion`](@ref).
- `splitting_pattern`:       Pattern for splitting a particle, see
                             [`HexagonalSplitting`](@ref) and [`TriangularSplitting`](@ref).
- `max_mass_factor`:         Particles heavier than `max_mass_factor` times the reference mass
                             of their target spacing are split. Before splitting, particles
                             lighter than this can merge (see `min_mass_factor`).
- `min_mass_factor`:         After splitting, particles lighter than `min_mass_factor`
                             times the reference mass of their target spacing are merged.
- `refinement_shifting`:     Shifting of the particles after splitting and merging, see
                             [`ShiftingHaftu`](@ref). With `nothing`, the particles are
                             not shifted, but their smoothing lengths are still updated.

!!! warning "Experimental Implementation"
    This is an experimental feature and may change in any future releases.
    It is only implemented in 2D. A 3D simulation, corrections and `restart_with!` are
    rejected with particle refinement. A simulation with particle refinement can be restarted
    from its VTK files with `restart_with` in [`semidiscretize`](@ref).
"""
function ParticleRefinement(; spacing_ratio, min_spacing, max_spacing,
                            smoothing_length_factor=6 // 5, reference_density,
                            refinement_criteria=SpatialRefinementCriterion(),
                            splitting_pattern=HexagonalSplitting(),
                            max_mass_factor=21 // 20, min_mass_factor=1 // 2,
                            refinement_shifting=ShiftingHaftu())
    if !(refinement_criteria isa Tuple)
        refinement_criteria = (refinement_criteria,)
    end

    if !(max_mass_factor > 1)
        throw(ArgumentError("`max_mass_factor` must be larger than 1"))
    end

    # Merging after splitting only merges particles below `min_mass_factor * m_ref`
    if !(0 < min_mass_factor <= max_mass_factor)
        throw(ArgumentError("`min_mass_factor` must be positive and not larger than " *
                            "`max_mass_factor`"))
    end

    if !(spacing_ratio > 1)
        throw(ArgumentError("`spacing_ratio` must be larger than 1"))
    end

    if !(0 < min_spacing <= max_spacing)
        throw(ArgumentError("`min_spacing` must be positive and not larger than " *
                            "`max_spacing`"))
    end

    if !(smoothing_length_factor > 0)
        throw(ArgumentError("`smoothing_length_factor` must be positive"))
    end

    if !(reference_density > 0)
        throw(ArgumentError("`reference_density` must be positive"))
    end

    # An empty tuple or another type would fail inside the refinement kernel
    if isempty(refinement_criteria) ||
       !all(criterion -> criterion isa AbstractRefinementCriterion, refinement_criteria)
        throw(ArgumentError("`refinement_criteria` must be a refinement criterion or a " *
                            "non-empty tuple of refinement criteria"))
    end

    # Promote, so that e.g. an integer `reference_density` works with float spacings.
    # The default factors are `Rational`s, so they don't turn `Float32` values into `Float64`.
    # The fluid system converts all values to its element type
    # (see `convert_refinement_eltype`).
    (spacing_ratio, min_spacing, max_spacing, smoothing_length_factor, reference_density,
     max_mass_factor,
     min_mass_factor) = promote(spacing_ratio, min_spacing, max_spacing,
                                smoothing_length_factor, reference_density,
                                max_mass_factor, min_mass_factor)

    return ParticleRefinement(spacing_ratio, min_spacing, max_spacing,
                              smoothing_length_factor, reference_density,
                              refinement_criteria, splitting_pattern, max_mass_factor,
                              min_mass_factor, refinement_shifting)
end

# The default number of refinement rounds of the startup in the `ParticleRefinementCallback`.
# Every round refines all systems, so use the number of the system that needs the most.
function default_n_startup_rounds(systems::Tuple)
    return maximum(system -> default_n_startup_rounds(get_refinement(system)), systems)
end

default_n_startup_rounds(::Nothing) = 0

# The spacing changes by at most `spacing_ratio` per call of Alg. 1, so it takes
# `log(max_spacing / min_spacing) / log(spacing_ratio)` calls to build the full band.
# As in the reference code, use three times this number.
function default_n_startup_rounds(refinement::ParticleRefinement)
    (; spacing_ratio, min_spacing, max_spacing) = refinement

    n_levels = log(max_spacing / min_spacing) / log(spacing_ratio)

    # When `max_spacing / min_spacing` is a power of `spacing_ratio`, rounding errors
    # can put `n_levels` just above the exact integer, which would add a level
    n_levels_ = ceil(Int, n_levels - sqrt(eps(n_levels)))

    return 3 * max(n_levels_, 1)
end

# The largest smoothing length a particle can have with this refinement.
# Eq. 35 computes the smoothing length from the average mass of the neighbors.
# Particles above `max_mass_factor` times the reference mass are split, and the target
# spacing of the reference mass is at most `max_spacing`.
@inline function max_smoothing_length(system)
    (; max_spacing, max_mass_factor) = get_refinement(system)

    # `root_ndims` keeps the element type, see below
    max_spacing_ = root_ndims(max_mass_factor, Val(ndims(system))) * max_spacing

    return spacing_to_smoothing_length(system, max_spacing_)
end

# The smoothing length that determines the search radius of the neighborhood searches
@inline function search_smoothing_length(system)
    return search_smoothing_length(system, get_refinement(system))
end

@inline search_smoothing_length(system, ::Nothing) = initial_smoothing_length(system)

@inline function search_smoothing_length(system, refinement)
    # The initial particles can be coarser than `max_spacing`.
    # They are split in `refinement_startup!`.
    return max(initial_smoothing_length(system), max_smoothing_length(system))
end

# The cells of a neighborhood search that stores the particles of a fluid with refinement
# hold many more particles than the cells of a fluid without refinement. The cell size
# is the compact support of the largest smoothing length (see `search_smoothing_length`),
# but the cells can be filled with particles of the minimum spacing.
# Right after splitting, the new particles are even denser than a uniform distribution at
# the minimum spacing, until they are merged and shifted. Before splitting, a cell holds
# at most about as many particles as a uniform distribution at the minimum spacing. If one
# refinement call splits all of them, each into the 7 particles of a 2D hexagonal split,
# the cell holds up to 7 times as many. Such bursts happen: in a vortex street, one call
# split 22 of the 27 particles of a cell into 155 particles, more than a factor of 4 allows.
const REFINEMENT_POINTS_PER_CELL_FACTOR = 7

# Increase the cell capacity of `neighborhood_search` if it stores the particles
# of `neighbor` and `neighbor` is a fluid with refinement.
# Otherwise, return `neighborhood_search` unchanged.
# Note that the capacity is only increased and never decreased, so a larger capacity
# that is passed by the user is kept. `resize_systems!` keeps the capacity as well.
function ensure_refinement_cell_capacity(neighborhood_search, neighbor, n_query_points)
    return neighborhood_search
end

function ensure_refinement_cell_capacity(neighborhood_search::GridNeighborhoodSearch,
                                         neighbor, n_query_points)
    return ensure_refinement_cell_capacity(neighborhood_search,
                                           neighborhood_search.cell_list, neighbor,
                                           n_query_points)
end

ensure_refinement_cell_capacity(nhs, cell_list, neighbor, n_query_points) = nhs

# Only the `DynamicVectorOfVectors` backend has a fixed capacity per cell.
# TODO: Upstream a public "copy with capacity" helper to PointNeighbors.jl.
function ensure_refinement_cell_capacity(nhs,
                                         cell_list::FullGridCellList{<:PointNeighbors.DynamicVectorOfVectors},
                                         neighbor, n_query_points)
    n_required = refinement_points_per_cell(neighbor, nhs.cell_size)
    n_required <= PointNeighbors.max_points_per_cell(cell_list.cells) && return nhs

    # Create a template with the required capacity and copy it
    # with the same search radius and numbers of points
    template_cell_list = FullGridCellList(; cell_list.min_corner, cell_list.max_corner,
                                          backend=typeof(cell_list.cells),
                                          max_points_per_cell=n_required)
    template = GridNeighborhoodSearch{ndims(nhs)}(; cell_list=template_cell_list,
                                                  nhs.periodic_box, nhs.update_strategy)

    return copy_neighborhood_search(template, PointNeighbors.search_radius(nhs),
                                    n_query_points, nparticles(neighbor))
end

@inline refinement_points_per_cell(system, cell_size) = 0

@inline function refinement_points_per_cell(system::AbstractFluidSystem, cell_size)
    return refinement_points_per_cell(system, get_refinement(system), cell_size)
end

@inline refinement_points_per_cell(system, ::Nothing, cell_size) = 0

function refinement_points_per_cell(system, refinement, cell_size)
    # A search radius of zero is used for neighborhood searches that are never used
    any(iszero, cell_size) && return 0

    # The number of particles in a cell with a uniform distribution at the minimum spacing
    n_uniform = prod(cell_size ./ refinement.min_spacing)

    return ceil(Int, REFINEMENT_POINTS_PER_CELL_FACTOR * n_uniform)
end

# Warn if a neighborhood search of a fluid with refinement has a smaller search radius
# than the compact support of the largest smoothing length a particle can have, and
# validate open boundary spacings.
# Such a search silently misses neighbors of the coarsest particles.
# The search radius is only chosen when the neighborhood searches are created, since
# `update_nhs!` and `resize_systems!` keep it. So it is enough to check it here.
#
# Note that this does not cover all particles. Some particles can still exceed
# `max_smoothing_length` at runtime, and nothing checks this yet:
# - Particles whose split is skipped near a boundary (see `split_particles!`) keep their
#   mass. This only exceeds the maximum if the initial particles are coarser than
#   `max_mass_factor^(1 / ndims) * max_spacing`. The search radius covers this case,
#   since it also uses the initial particle spacing (see `search_smoothing_length`).
# - Particles that enter from an open boundary carry its smoothing length and mass, and
#   their target spacing follows from the mass. This stays within `max_smoothing_length`,
#   since an open boundary coarser than `max_spacing` is rejected (see
#   `check_open_boundary_spacing`).
# - The smoothing length of a merged particle (Eq. 34) is only replaced by Eq. 35
#   in `shift_particles!`.
function check_refinement_setup(semi)
    foreach_system(semi) do system
        check_open_boundary_spacing(system)

        isnothing(get_refinement(system)) && return

        # The initial smoothing lengths are passed by the user and are not limited
        # by the refinement, so they are checked as well.
        h_max = max(max_smoothing_length(system), maximum(smoothing_length(system)))
        required_radius = compact_support(system_smoothing_kernel(system), h_max)

        foreach_system(semi) do neighbor
            # Interactions in both directions need the support of the fluid particles
            for (system_, neighbor_) in ((system, neighbor), (neighbor, system))
                nhs = get_neighborhood_search(system_, neighbor_, semi)
                search_radius = PointNeighbors.search_radius(nhs)

                # A search radius of zero is used for neighborhood searches that are never used
                if 0 < search_radius < required_radius
                    # The constructors only accept smoothing lengths that the search radius
                    # covers, so this is a bug and not a problem of the setup
                    @warn "the neighborhood search of system " *
                          "$(system_indices(system_, semi)) " *
                          "(`$(nameof(typeof(system_)))`) with neighbor system " *
                          "$(system_indices(neighbor_, semi)) " *
                          "(`$(nameof(typeof(neighbor_)))`) has the search radius " *
                          "$search_radius, but particle refinement requires at least " *
                          "$required_radius. Neighbors of the coarsest particles will be " *
                          "missed. Please report this as a bug."
                end
            end
        end
    end

    return semi
end

check_open_boundary_spacing(system) = nothing

# Reject an open boundary that is coarser than the `max_spacing` of its fluid.
#
# The mirroring of the open boundary queries the fluid around the ghost nodes with the
# support of the open boundary particle, and the fluid interacts with the open boundary
# with the average smoothing length of the pair. With an open boundary coarser than
# `max_spacing`, this support exceeds the search radius of the neighborhood searches,
# which is chosen from `max_spacing`. The `GridNeighborhoodSearch` has cells of the size
# of its search radius, so a query radius above it silently misses neighbors.
#
# TODO: This restriction is only needed for the grid neighborhood search. A tree-based
# neighborhood search, which is intended for refinement, has no cell size and can
# answer queries with any radius.
function check_open_boundary_spacing(system::OpenBoundarySystem)
    refinement = get_refinement(system.fluid_system)
    isnothing(refinement) && return

    (; max_spacing) = refinement
    open_boundary_spacing = system.initial_condition.particle_spacing

    # Allow for rounding errors
    if open_boundary_spacing > max_spacing * (1 + 1000 * eps(max_spacing))
        throw(ArgumentError("the open boundary has the particle spacing " *
                            "$open_boundary_spacing, which is larger than the " *
                            "`max_spacing` $max_spacing of the particle refinement of " *
                            "its fluid system. The neighborhood searches are created " *
                            "with a search radius from `max_spacing` and would miss " *
                            "neighbors of the open boundary. Use an open boundary " *
                            "with a particle spacing of at most `max_spacing`."))
    end

    return
end

# Apply one round of particle refinement to all fluid systems with particle refinement.
# Note that this can change the length of `v_ode` and `u_ode` (see `resize_systems!`).
function refinement!(semi, v_ode, u_ode)
    # Update all NHS with the current coordinates. The NHS can be outdated when particles
    # were moved, activated or deactivated after the last right-hand side evaluation,
    # e.g., by the open boundaries in the `UpdateCallback`.
    update_nhs!(semi, u_ode)

    foreach_system(semi) do system
        isnothing(get_refinement(system)) && return

        # Set the target spacing near boundaries (spatial criteria)
        apply_spatial_criteria!(system, v_ode, u_ode, semi)

        # Update the target spacing of all other particles (Alg. 1)
        update_target_spacing!(system, v_ode, u_ode, semi)

        # Apply solution criteria as an upper bound on non-boundary-fixed particles
        apply_solution_criteria!(system, v_ode, u_ode, semi)
    end

    # Merge before splitting, every particle below `m_max` is a candidate (Alg. 3).
    # Merging and splitting update all neighborhood searches.
    merge_particles!(semi, v_ode, u_ode, before_splitting=true)

    # Split the particles (Alg. 2)
    split_particles!(semi, v_ode, u_ode)

    # Merge after splitting, only particles below `m_min` are candidates (Alg. 3)
    merge_particles!(semi, v_ode, u_ode)

    # Shift the particles and correct the particle properties.
    # This also updates the smoothing lengths (Eq. 35) and all neighborhood searches.
    shift_particles!(semi, v_ode, u_ode)

    return semi
end

# Build the graded spacing field and the matching particle distribution
# before the time integration starts.
function refinement_startup!(semi, v_ode, u_ode, n_rounds)
    for _ in 1:n_rounds
        refinement!(semi, v_ode, u_ode)
    end

    return semi
end

function Base.show(io::IO, refinement::ParticleRefinement)
    @nospecialize refinement # reduce precompilation time

    (; spacing_ratio, min_spacing, max_spacing) = refinement
    print(io, "ParticleRefinement(spacing_ratio=", spacing_ratio,
          ", min_spacing=", min_spacing, ", max_spacing=", max_spacing, ")")
end

function Base.show(io::IO, ::MIME"text/plain", refinement::ParticleRefinement)
    @nospecialize refinement # reduce precompilation time

    if get(io, :compact, false)
        show(io, refinement)
    else
        setup = [
            "spacing ratio" => refinement.spacing_ratio,
            "min spacing" => refinement.min_spacing,
            "max spacing" => refinement.max_spacing,
            "smoothing length factor" => refinement.smoothing_length_factor,
            "reference density" => refinement.reference_density,
            "refinement criteria" => join(map(c -> nameof(typeof(c)),
                                              refinement.refinement_criteria),
                                          ", "),
            "splitting pattern" => nameof(typeof(refinement.splitting_pattern)),
            "max mass factor" => refinement.max_mass_factor,
            "min mass factor" => refinement.min_mass_factor,
            "shifting technique" => refinement.refinement_shifting
        ]
        summary_box(io, "ParticleRefinement", setup)
    end
end

# Convert all values to the element type of the fluid system. Otherwise, a `Float64`
# refinement would turn the computations of a `Float32` system into `Float64` computations,
# which are slow or not supported on GPUs.
convert_refinement_eltype(::Nothing, ELTYPE) = nothing

function convert_refinement_eltype(refinement::ParticleRefinement, ELTYPE)
    (; spacing_ratio, min_spacing, max_spacing, smoothing_length_factor,
     reference_density, refinement_criteria, splitting_pattern, max_mass_factor,
     min_mass_factor, refinement_shifting) = refinement

    return ParticleRefinement(convert(ELTYPE, spacing_ratio), convert(ELTYPE, min_spacing),
                              convert(ELTYPE, max_spacing),
                              convert(ELTYPE, smoothing_length_factor),
                              convert(ELTYPE, reference_density), refinement_criteria,
                              convert_splitting_eltype(splitting_pattern, ELTYPE),
                              convert(ELTYPE, max_mass_factor),
                              convert(ELTYPE, min_mass_factor),
                              convert_shifting_eltype(refinement_shifting, ELTYPE))
end

convert_shifting_eltype(::Nothing, ELTYPE) = nothing

# `x^(1 / NDIMS)` and `x^NDIMS`, e.g., to convert between particle volume and spacing.
# With `Float32` arguments, `^` computes in `Float64` on the CPU, which some GPUs don't
# support, and `x^NDIMS` is only a multiplication for a literal exponent.
@inline root_ndims(x, ::Val{1}) = x
@inline root_ndims(x, ::Val{2}) = sqrt(x)
@inline root_ndims(x, ::Val{3}) = cbrt(x)

@inline power_ndims(x, ::Val{NDIMS}) where {NDIMS} = Base.literal_pow(^, x, Val(NDIMS))

# With refinement, the particle spacing follows from the mass of the particle.
# The particles of an `OpenBoundarySystem` carry a mass as well.
@propagate_inbounds function particle_spacing(system::Union{AbstractFluidSystem,
                                                            OpenBoundarySystem},
                                              refinement::ParticleRefinement, particle)
    (; reference_density) = refinement
    volume = hydrodynamic_mass(system, particle) / reference_density

    return root_ndims(volume, Val(ndims(system)))
end

# The smoothing length that a fluid system stores: the passed value without refinement,
# and one value per particle with refinement.
create_smoothing_length(h, ::Nothing, initial_condition, n_particles, ELTYPE) = h

function create_smoothing_length(h, refinement::ParticleRefinement, initial_condition,
                                 n_particles, ELTYPE)
    # The neighborhood search and `initial_smoothing_length` use the smoothing length that
    # follows from the particle spacing. If the passed value were larger, neighbors within
    # the compact support would be missing.
    h_refinement = spacing_to_smoothing_length(refinement,
                                               initial_condition.particle_spacing)
    if !isapprox(h, h_refinement)
        throw(ArgumentError("with particle refinement, `smoothing_length` ($h) must be " *
                            "`smoothing_length_factor * particle_spacing` ($h_refinement)"))
    end

    return fill(convert(ELTYPE, h), n_particles)
end

@inline function spacing_to_smoothing_length(refinement::ParticleRefinement,
                                             particle_spacing)
    return refinement.smoothing_length_factor * particle_spacing
end

create_cache_refinement(initial_condition, ::Nothing) = (;)

function create_cache_refinement(initial_condition, refinement)
    (; reference_density) = refinement
    n_particles = nparticles(initial_condition)
    NDIMS = ndims(initial_condition)
    ELTYPE = eltype(initial_condition)

    # The target spacing persists between refinement calls (see `update_target_spacing!`).
    # Initialize it with the spacing that corresponds to the initial mass.
    # A particle that is activated gets its target spacing from the code that activates it:
    # splitting copies the one of the split particle, and a particle that enters from an
    # open boundary gets the one of its mass (`initialize_refined_particle!`).
    # The refinement has the element type of the fluid system, while the initial condition
    # can be `Float64`. `root_ndims` keeps the element type (`^` with `1 / ndims` would
    # give `Float64` on the CPU).
    volume = convert.(typeof(reference_density), initial_condition.mass) ./
             reference_density
    target_spacing = root_ndims.(volume, Val(NDIMS))
    target_spacing_tmp = similar(target_spacing)

    # Particles whose target spacing was set by a criterion in this refinement call.
    # Use `zeros(Bool, n)` instead of `falses(n)`, since writing to a `BitVector`
    # is not thread-safe.
    is_fixed = zeros(Bool, n_particles)

    # Particles that are split in this refinement call
    split_candidate = zeros(Bool, n_particles)

    # The merge partner of each particle in the current merge round, 0 without a partner
    merge_partner = zeros(Int, n_particles)

    # The particles that merge with their partner in this round (the one with the smaller
    # index of each pair)
    merge_pair = zeros(Bool, n_particles)

    # Shifting after splitting and merging (see `shift_particles!`).
    # Vectors are stored as flat vectors with `NDIMS` entries per particle.

    # The shift of the current iteration
    shift = zeros(ELTYPE, NDIMS * n_particles)
    # The sum of the shifts of all iterations
    total_shift = zeros(ELTYPE, NDIMS * n_particles)
    # The shift of the current iteration divided by the smoothing length
    relative_shift = zeros(ELTYPE, n_particles)

    # The corrections of the particle properties after shifting (Eq. 37)
    velocity_correction = zeros(ELTYPE, NDIMS * n_particles)
    pressure_correction = zeros(ELTYPE, n_particles)
    density_correction = zeros(ELTYPE, n_particles)

    # Vorticity criterion (see `VorticityRefinementCriterion`)
    has_vorticity = any(c -> c isa VorticityRefinementCriterion,
                        refinement.refinement_criteria)
    n_vorticity = has_vorticity ? n_particles : 0
    vorticity = zeros(ELTYPE, n_vorticity_components(NDIMS) * n_vorticity)
    smoothed_vorticity = zeros(ELTYPE, n_vorticity)

    # Whether the initial condition still has to be graded by `refinement_startup!`.
    # `semidiscretize` sets this to `false` when restarting from a graded distribution
    # (see `restore_previous_state!`).
    needs_startup = Ref(true)

    return (; target_spacing, target_spacing_tmp, is_fixed, split_candidate, merge_partner,
            merge_pair, shift, total_shift, relative_shift, velocity_correction,
            pressure_correction, density_correction, vorticity, smoothed_vorticity,
            needs_startup)
end

# Whether any system of `semi` needs the startup rounds of `refinement_startup!`
function any_needs_refinement_startup(semi)
    needs_startup = false
    foreach_system(semi) do system
        needs_startup |= needs_refinement_startup(system)
    end

    return needs_startup
end

@inline needs_refinement_startup(system) = false

@inline function needs_refinement_startup(system::AbstractFluidSystem)
    isnothing(get_refinement(system)) && return false

    return system.cache.needs_startup[]
end

@inline set_needs_refinement_startup!(system, needs_startup) = system

@inline function set_needs_refinement_startup!(system::AbstractFluidSystem, needs_startup)
    isnothing(get_refinement(system)) && return system

    system.cache.needs_startup[] = needs_startup

    return system
end

resize_cache_refinement!(cache, ::Nothing, system, n, spacing) = cache

# The new particles get the target spacing `spacing`
function resize_cache_refinement!(cache, refinement, system, n, spacing)
    (; target_spacing, target_spacing_tmp, is_fixed, split_candidate, merge_partner,
     merge_pair, shift, total_shift, relative_shift, velocity_correction,
     pressure_correction, density_correction, vorticity, smoothed_vorticity) = cache
    ELTYPE = eltype(target_spacing)
    NDIMS = ndims(system)

    resize_and_fill!(target_spacing, n, spacing)
    resize_and_fill!(target_spacing_tmp, n, spacing)
    resize_and_fill!(is_fixed, n, false)
    resize_and_fill!(split_candidate, n, false)
    resize_and_fill!(merge_partner, n, 0)
    resize_and_fill!(merge_pair, n, false)

    resize_and_fill!(shift, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(total_shift, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(relative_shift, n, zero(ELTYPE))
    resize_and_fill!(velocity_correction, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(pressure_correction, n, zero(ELTYPE))
    resize_and_fill!(density_correction, n, zero(ELTYPE))

    if !isempty(smoothed_vorticity)
        resize_and_fill!(vorticity, n_vorticity_components(NDIMS) * n, zero(ELTYPE))
        resize_and_fill!(smoothed_vorticity, n, zero(ELTYPE))
    end

    return cache
end

# The mass that corresponds to the target spacing of `particle`
@propagate_inbounds function reference_mass(system, particle)
    (; reference_density) = get_refinement(system)

    spacing = system.cache.target_spacing[particle]

    return reference_density * power_ndims(spacing, Val(ndims(system)))
end

# A particle that is activated in a fluid system, e.g. by an inflow, gets the target spacing
# that corresponds to its mass. Otherwise, it would keep the values of the buffer slot.
@inline initialize_refined_particle!(system, particle) = system

@propagate_inbounds function initialize_refined_particle!(system::AbstractFluidSystem,
                                                          particle)
    return initialize_refined_particle!(system, get_refinement(system), particle)
end

@inline initialize_refined_particle!(system, ::Nothing, particle) = system

@propagate_inbounds function initialize_refined_particle!(system, refinement, particle)
    (; target_spacing, is_fixed) = system.cache

    target_spacing[particle] = particle_spacing(system, refinement, particle)
    is_fixed[particle] = false

    return system
end

include("refinement_criteria.jl")
include("spacing.jl")
include("split_pattern.jl")
include("splitting.jl")
include("merging.jl")
include("shifting.jl")
include("resize.jl")
