# mesh.jl — the blob's geometry.


const V2 = SVector{2,Float64}        # 2d point / vector
const M2 = SMatrix{2,2,Float64,4}    # 2×2 matrix

struct Mesh
    X::Vector{V2}                    # rest positions of the nodes
    tris::Vector{NTuple{3,Int}}      # triangles as three node indices (counter-clockwise)
    Dminv::Vector{M2}                # inverse rest edge matrix per triangle
    area::Vector{Float64}            # rest area per triangle
    m::Vector{Float64}               # each node's share of the area (mass when density = 1)
    pinned::BitVector                # glued to the table?
    bedges::Vector{NTuple{2,Int}}    # free-surface edges (the tool can touch these)
    hmin::Float64                    # shortest edge (sets the stable time step)
end

# make_dome -> approximate half-disk made through smooth curvilinear grid (square grid into stretched triangles)
function make_dome(nu::Int, nv::Int; R = 1.0)
    X = V2[]
    for j in 0:nv, i in 0:nu
        u = -1 + 2i / nu
        v = j / nv
        push!(X, R * V2(u * sqrt(1 - v^2 / 2), v * sqrt(1 - u^2 / 2))) # smooth curvilinear grid
    end
    W = nu + 1                                   # nodes per row
    tris = NTuple{3,Int}[]
    for j in 0:nv-1, i in 0:nu-1
        a = j * W + i + 1                        # bottom-left corner of this square
        b = a + 1                                # bottom-right
        c = a + W + 1                            # top-right
        d = a + W                                # top-left
        push!(tris, (a, b, c), (a, c, d))        # two triangles per square
    end
    Dminv = M2[]; area = Float64[]; m = zeros(length(X))
    for (a, b, c) in tris
        Dm = hcat(X[b] - X[a], X[c] - X[a])
        A = det(Dm) / 2
        @assert A > 0 "triangle is upside down"
        push!(Dminv, inv(M2(Dm))); push!(area, A)
        for k in (a, b, c); m[k] += A / 3; end
    end
    pinned = BitVector([X[k][2] < 1e-9 for k in eachindex(X)])
    # an edge used by only one triangle is on the boundary; drop the base edges
    count = Dict{NTuple{2,Int},Int}()
    for (a, b, c) in tris, (p, q) in ((a, b), (b, c), (c, a))
        e = minmax(p, q); count[e] = get(count, e, 0) + 1
    end
    bedges = [e for (e, n) in count if n == 1 && !(pinned[e[1]] && pinned[e[2]])]
    hmin = minimum(norm(X[p] - X[q]) for (a, b, c) in tris for (p, q) in ((a, b), (b, c), (c, a)))
    Mesh(X, tris, Dminv, area, m, pinned, bedges, hmin)
end

# point in material 
struct MatPoint
    tri::Int           # which triangle it belongs to 
    w::V2              # weights of corners 2 and 3 (corner 1 gets the rest)
end


# locating a point in mesh in terms triangles
function locate(mesh::Mesh, p::V2)
    best, bestscore, bestw = 0, -Inf, V2(0, 0)
    for (t, (a, _, _)) in enumerate(mesh.tris)
        w = mesh.Dminv[t] * (p - mesh.X[a])
        score = min(w[1], w[2], 1 - w[1] - w[2])     # ≥ 0 means inside
        if score > bestscore
            best, bestscore, bestw = t, score, w
        end
    end
    bestscore < -0.05 && @warn "point $p is well outside the mesh; snapped to the nearest triangle"
    w = max.(bestw, 0.0)   # gets at least weight of 0.0 if the point is not inside of any triangle
    s = w[1] + w[2]
    s > 1 && (w = w / s)
    MatPoint(best, w)
end

# finding the position of a material point given pos of nodes of triangle
@inline function eval_point(mesh::Mesh, x::Vector{V2}, mp::MatPoint)
    a, b, c = mesh.tris[mp.tri]
    (1 - mp.w[1] - mp.w[2]) * x[a] + mp.w[1] * x[b] + mp.w[2] * x[c]
end

# K dots evenly spaced around the curved surface 
surface_dot_positions(K; R = 1.0) = [R * V2(cos(φ), sin(φ)) for φ in range(0, π; length = K)]

# All surface dots stacked as one vector: x1, y1, x2, y2, …
surface_dots(mesh::Mesh, x::Vector{V2}, surf::Vector{MatPoint}) =
    reduce(vcat, [Vector(eval_point(mesh, x, p)) for p in surf])

# Height of the free surface at horizontal position px (for placing a force-mode tool)
function surface_height(mesh::Mesh, x::Vector{V2}, px::Float64)
    best = 0.0
    for (a, b) in mesh.bedges
        xa, xb = x[a][1], x[b][1]
        lo, hi = minmax(xa, xb)
        if hi > lo && lo <= px <= hi
            s = (px - xa) / (xb - xa)
            best = max(best, x[a][2] + s * (x[b][2] - x[a][2]))
        end
    end
    best
end
