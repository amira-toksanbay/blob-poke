# physics.jl — the simulator. Everything that moves the blob goes through ONE function, step_frame.
#
#   elastic_forces!    each triangle's push on its three corners (neo-Hookean material)
#   BlobState          everything needed to continue a simulation: nodes, velocities, time, tool
#   step_frame         advance the blob and the tool by one 10 ms frame
#   settled_shape      the blob's resting shape under gravity (computed once per stiffness, cached)
#   initial_state      the state a poke starts from: settled blob, tool in its starting place
#   simulate_poke      a whole poke, frame by frame, recording what an observer sees
#   simulate_cached    the same, remembered, for the probabilistic model
#
# simulate_poke, settled_shape and the tracker (tracker.jl) all call step_frame, so the physics
# exists in exactly one place.


# adds each triangle's elastic forces into f; returns false if a triangle nearly flipped
function elastic_forces!(f, mesh, x, μ, λ)
    ok = true
    @inbounds for (t, (a, b, c)) in enumerate(mesh.tris)
        Ds = hcat(x[b] - x[a], x[c] - x[a])
        F = M2(Ds) * mesh.Dminv[t] # calculating the deformation gradient
        J = det(F) # calculating ratio of current to rest area
        if J < 0.05                     # squashed to 5 % of its area -> give up
            ok = false; J = 0.05
        end
        FinvT = inv(F)'
        P = μ * (F - FinvT) + λ * log(J) * FinvT # calculating the stress of neo-Hookean material
        H = -mesh.area[t] * P * mesh.Dminv[t]' # turns stress into force exerted on corners b and c 
        f1 = V2(H[1, 1], H[2, 1]); f2 = V2(H[1, 2], H[2, 2])
        f[b] += f1; f[c] += f2; f[a] -= f1 + f2
    end
    ok
end

# state of a blob and tool at this moment
struct BlobState
    x::Vector{V2}       # node positions
    v::Vector{V2}       # node velocities
    t::Float64          # time since the poke started
    ty::Float64         # height of the tool's center
    tv::Float64         # vertical velocity of the tool (force mode)
end

# substeps per frame
function substeps(mesh::Mesh, mat::Material)
    μ, λ = lame(mat)
    ceil(Int, FRAME_DT / min(DT_MAX, CFL * mesh.hmin / sqrt((λ + 2μ) / mat.ρ)))
end

"""
    step_frame(mesh, mat, poke, s) -> (new_state, ok)

Advance the blob and the tool by one frame. Each substep: move the tool (on its path, or by
Newton's law in force mode), add up the forces on every node (elastic, gravity, damping, tool
contact), then update velocities and positions. Pinned nodes never move.
"""
function step_frame(mesh::Mesh, mat::Material, poke::Poke, s::BlobState)
    μ, λ = lame(mat)
    k = substeps(mesh, mat); dt = FRAME_DT / k
    x = copy(s.x); v = copy(s.v); f = fill(V2(0, 0), length(x))   # never modify the old state
    m = mat.ρ .* mesh.m
    ty, tv = s.ty, s.tv
    ok = true
    for sub in 0:k-1
        t = s.t + sub * dt
        τ = t - poke.settle                                       # time since the tool started
        
        # TOOL'S Y: DISPLACEMENT MODE
        poke.mode == :displacement && (ty = tool_y(poke, t))
        
        # FORCES 
        # 1. elastic forces
        fill!(f, V2(0, 0))
        ok &= elastic_forces!(f, mesh, x, μ, λ)

        # 2. gravity and damping
        @inbounds for i in eachindex(x)
            f[i] += m[i] * V2(0, -G) - mat.α * m[i] * v[i]        
        end

        # 3. tool's contact forces
        reaction = 0.0                                            # blob's upward push on the tool
        c = V2(poke.x, ty)                                        # tool's x and y positions
        @inbounds for (a, b) in mesh.bedges                       
            e = x[b] - x[a]
            sp = clamp(dot(c - x[a], e) / dot(e, e), 0.0, 1.0)    # closest point on the edge
            d = x[a] + sp * e - c                                 # arrow from the tool's center to closest point on edge
            dist = norm(d)
            if dist < poke.r && dist > 1e-12
                fc = K_CONTACT * (poke.r - dist) * (d / dist)     # overlap -> push
                f[a] += (1 - sp) * fc; f[b] += sp * fc            # force depends on how much the point is closer
                reaction -= fc[2]                                 # equal and opposite on the tool
            end
        end
        
        # TOOL'S Y: FORCE MODE
        if poke.mode == :force && τ > 0
            if τ <= poke.ramp + poke.hold                         # pushing: Newton's law
                F_now = poke.F * min(1.0, τ / poke.ramp)
                tv += dt * ((reaction - F_now) / TOOL_MASS - TOOL_DAMP * tv)
                ty += dt * tv
            else                                                  # pulling away
                tv = 0.0; ty = min(Y_START, ty + RETRACT_SPEED * dt)
            end
        end
        
        # UPDATE NODES
        @inbounds for i in eachindex(x)
            mesh.pinned[i] && continue                            # skip pinned nodes
            v[i] += dt * f[i] / m[i]
            x[i] += dt * v[i]
        end
        ok &= all(p -> isfinite(p[1]) && isfinite(p[2]), x)
        ok || break
    end
    BlobState(x, v, s.t + FRAME_DT, ty, tv), ok
end

# ------------------------------------------------------------------------------------------------
# Starting from the settled shape
# ------------------------------------------------------------------------------------------------

const SETTLE_CACHE = Dict{Any,Vector{V2}}()
const PARKED = Poke(x = 10.0, settle = 1e9)          # a tool far away that never moves


# settled shape before tool interaction - needed to escape wobbling with the gravity
function settled_shape(mesh::Mesh, mat::Material; T = 2.0)
    get!(SETTLE_CACHE, (objectid(mesh), mat.E, mat.ν, mat.ρ)) do
        μ, _ = lame(mat)
        calm = Material(E = mat.E, α = 2sqrt(μ / mat.ρ) / R_BLOB, ν = mat.ν, ρ = mat.ρ)
        s = BlobState(copy(mesh.X), fill(V2(0, 0), length(mesh.X)), 0.0, Y_START, 0.0)
        for _ in 1:round(Int, T / FRAME_DT)
            s, ok = step_frame(mesh, calm, PARKED, s)
            ok || break
        end
        s.x
    end
end

# the settled blob at rest and the tool in its starting place
function initial_state(mesh::Mesh, mat::Material, poke::Poke)
    x0 = copy(settled_shape(mesh, mat))
    ty0 = poke.mode == :force ? surface_height(mesh, x0, poke.x) + poke.r + 0.002 : Y_START
    BlobState(x0, fill(V2(0, 0), length(x0)), 0.0, ty0, 0.0)
end

# ------------------------------------------------------------------------------------------------
# A whole poke
# ------------------------------------------------------------------------------------------------

struct SimResult
    surf::Matrix{Float64}       # 2K × frames: x1, y1, x2, y2, … per frame (frame f at t = (f-1)·10 ms)
    marker::Matrix{Float64}     # 2 × frames: the hidden marker
    tool::Vector{Float64}       # tool centre height per frame
    ok::Bool                    # false if the simulation failed
    nodes::Vector{Vector{V2}}   # every node per frame (only if record = true)
end


function simulate_poke(mesh::Mesh, mat::Material, poke::Poke, surf::Vector{MatPoint},
                       marker::MatPoint; record = false)
    nf = n_frames(poke)
    S = fill(1e3, 2length(surf), nf); Mk = fill(1e3, 2, nf); Ty = fill(NaN, nf) #surface dots, hidden marker, tool's height over time
    nodes = Vector{V2}[]
    s = initial_state(mesh, mat, poke); ok = true
    for fr in 1:nf
        if fr > 1
            s, ok = step_frame(mesh, mat, poke, s)
            ok || break
        end
        S[:, fr] = surface_dots(mesh, s.x, surf)
        Mk[:, fr] = eval_point(mesh, s.x, marker)
        Ty[fr] = s.ty
        record && push!(nodes, s.x)          # step_frame makes a fresh array every frame
    end
    SimResult(S, Mk, Ty, ok, nodes)
end

# helper -> run poke j of a scene
simulate_poke(sc::Scene, mat::Material, j::Int = 1; record = false) =
    simulate_poke(sc.mesh, mat, sc.pokes[j], sc.surf, sc.marker; record = record)

# helper -> handling cache for lookup
const SIM_CACHE = Dict{Any,SimResult}()

simulate_cached(sc::Scene, mat::Material, j::Int, p::Poke = sc.pokes[j]) =
    get!(() -> simulate_poke(sc.mesh, mat, p, sc.surf, sc.marker), SIM_CACHE,
         (sc.name, mat.E, mat.α, j, p.F))

# Forget every stored simulation and settled shape (after editing the physics)
clear_caches!() = (empty!(SIM_CACHE); empty!(SETTLE_CACHE); nothing)
