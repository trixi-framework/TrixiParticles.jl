# This is the data format returned by `load(file)` when used with `.asc` files
struct Polygon{NDIMS, ELTYPE}
    vertices          :: Vector{SVector{NDIMS, ELTYPE}}
    edge_vertices     :: Vector{NTuple{2, SVector{NDIMS, ELTYPE}}}
    vertex_normals    :: Vector{NTuple{2, SVector{NDIMS, ELTYPE}}}
    edge_normals      :: Vector{SVector{NDIMS, ELTYPE}}
    edge_vertices_ids :: Vector{NTuple{2, Int}}
    min_corner        :: SVector{NDIMS, ELTYPE}
    max_corner        :: SVector{NDIMS, ELTYPE}

    function Polygon(vertices)
        NDIMS = size(vertices, 1)

        return Polygon{NDIMS}(vertices)
    end

    # Function barrier to make `NDIMS` static and therefore `SVector`s type-stable
    function Polygon{NDIMS}(vertices_) where {NDIMS}
        n_vertices = size(vertices_, 2)
        ELTYPE = eltype(vertices_)

        min_corner = SVector{NDIMS}(minimum(vertices_, dims=2))
        max_corner = SVector{NDIMS}(maximum(vertices_, dims=2))

        vertices = reinterpret(reshape, SVector{NDIMS, ELTYPE}, vertices_)

        # Sum over all the edges and determine if the vertices are in clockwise order
        # to make sure that all normals pointing outwards.
        # To do so, we compute the signed area of the polygon by the shoelace formula, which
        # is positive for counter-clockwise ordering and negative for clockwise ordering of the vertices.
        # https://en.wikipedia.org/wiki/Polygon
        polygon_area = 0.0
        for i in 1:(n_vertices - 1)
            v1 = vertices[i]
            v2 = vertices[i + 1]
            polygon_area += (v1[1] * v2[2] - v2[1] * v1[2])
        end

        if polygon_area == 0.0
            throw(ArgumentError("polygon is not correctly defined"))
        elseif polygon_area > 0.0
            # Curve is counter-clockwise
            reverse!(vertices)
        end

        edge_vertices = Vector{NTuple{2, SVector{NDIMS, ELTYPE}}}()
        edge_vertices_ids = Vector{NTuple{2, Int}}()
        edge_normals = Vector{SVector{NDIMS, ELTYPE}}()

        for i in 1:(n_vertices - 1)
            v1 = vertices[i]
            v2 = vertices[i + 1]
            if isapprox(v1, v2)
                continue
            end

            edge = v2 - v1

            edge_normal = SVector{NDIMS}(normalize([-edge[2], edge[1]]))

            push!(edge_vertices, (v1, v2))
            push!(edge_vertices_ids, (i, i + 1))
            push!(edge_normals, edge_normal)
        end

        vertex_normals = vertex_normals_from_edges(edge_vertices, edge_normals)

        return new{NDIMS, ELTYPE}(vertices, edge_vertices, vertex_normals, edge_normals,
                                  edge_vertices_ids, min_corner, max_corner)
    end

    function Polygon{NDIMS, ELTYPE}(vertices, edge_vertices, vertex_normals,
                                    edge_normals, edge_vertices_ids,
                                    min_corner, max_corner) where {NDIMS, ELTYPE}
        return new{NDIMS, ELTYPE}(vertices, edge_vertices, vertex_normals, edge_normals,
                                  edge_vertices_ids, min_corner, max_corner)
    end
end

function vertex_normals_from_edges(edge_vertices, edge_normals)
    VERTEX = eltype(edge_normals)
    normal_sums = Dict{VERTEX, VERTEX}()

    for (edge, edge_normal) in zip(edge_vertices, edge_normals)
        for vertex in edge
            normal_sums[vertex] = get(normal_sums, vertex, zero(edge_normal)) + edge_normal
        end
    end

    # Store both endpoint pseudo-normals per edge for `calculate_signed_distances!`.
    return map(edge_vertices, edge_normals) do edge, edge_normal
        normals = map(edge) do vertex
            normal_sum = normal_sums[vertex]
            normal_norm = norm(normal_sum)

            return iszero(normal_norm) ? edge_normal : normal_sum / normal_norm
        end

        return Tuple(normals)
    end
end

function Base.show(io::IO, geometry::Polygon)
    @nospecialize geometry # reduce precompilation time

    print(io, "Polygon{$(ndims(geometry)), $(eltype(geometry))}()")
end

function Base.show(io::IO, ::MIME"text/plain", geometry::Polygon)
    @nospecialize geometry # reduce precompilation time

    if get(io, :compact, false)
        show(io, system)
    else
        summary_header(io, "Polygon{$(ndims(geometry)), $(eltype(geometry))}")
        summary_line(io, "#edges", "$(nfaces(geometry))")
        summary_footer(io)
    end
end

@inline Base.ndims(::Polygon{NDIMS}) where {NDIMS} = NDIMS

@inline Base.eltype(::Polygon{NDIMS, ELTYPE}) where {NDIMS, ELTYPE} = ELTYPE

"""
    delete_faces(geometry, indices)

Return a geometry with the faces at `indices` removed and derived geometry data rebuilt.
"""
@inline function delete_faces(polygon::Polygon{NDIMS, ELTYPE},
                              indices) where {NDIMS, ELTYPE}
    edge_vertices = copy(polygon.edge_vertices)
    edge_normals = copy(polygon.edge_normals)
    edge_vertices_ids = copy(polygon.edge_vertices_ids)

    deleteat!(edge_vertices, indices)
    deleteat!(edge_normals, indices)
    deleteat!(edge_vertices_ids, indices)

    if isempty(edge_vertices)
        throw(ArgumentError("cannot delete all polygon edges"))
    end

    vertex_normals = vertex_normals_from_edges(edge_vertices, edge_normals)
    endpoints = Iterators.flatten(edge_vertices)
    min_corner = reduce((a, b) -> min.(a, b), endpoints)
    max_corner = reduce((a, b) -> max.(a, b), endpoints)

    return Polygon{NDIMS, ELTYPE}(polygon.vertices, edge_vertices, vertex_normals,
                                  edge_normals, edge_vertices_ids, min_corner, max_corner)
end

@inline nfaces(mesh::Polygon) = length(mesh.edge_normals)

@inline function face_vertices(edge, geometry::Polygon)
    v1 = geometry.edge_vertices[edge][1]
    v2 = geometry.edge_vertices[edge][2]

    return v1, v2
end

@inline face_normal(edge, geometry::Polygon) = geometry.edge_normals[edge]

# Although "volume" is typically associated with 3D objects, the function name
# is intentionally kept as `volume` to maintain consistency between 2D and 3D cases.
# This allows seamless handling of both cases without requiring differentiation
# between dimensions in the calling code.
# Note that this function is not part of the public API.
function volume(polygon::Polygon)

    # Compute the area of the polygon by the shoelace formula.
    # https://en.wikipedia.org/wiki/Polygon
    volume = sum(polygon.edge_vertices_ids, init=zero(eltype(polygon))) do edge
        v1 = polygon.vertices[edge[1]]
        v2 = polygon.vertices[edge[2]]

        return (v1[1] * v2[2] - v2[1] * v1[2])
    end
    return abs(volume) / 2
end
