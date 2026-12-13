# viz.jl — drawing and animation helpers (Plots.jl).
#
#   mesh_edges, wire_xy   the mesh as one line series
#   draw_frame            one picture: table, mesh, surface dots, tool, marker, predictions
#   animate_sim           a GIF of a recorded simulation
#   top_height, times     the top dot's height over time, and the matching time axis
#   plot_posterior        histograms of inferred stiffness and damping

function mesh_edges(mesh::Mesh)
    E = Set{NTuple{2,Int}}()
    for (a, b, c) in mesh.tris, (p, q) in ((a, b), (b, c), (c, a))
        push!(E, minmax(p, q))
    end
    collect(E)
end

function wire_xy(edges, x::Vector{V2})
    xs = Float64[]; ys = Float64[]
    for (p, q) in edges
        push!(xs, x[p][1], x[q][1], NaN); push!(ys, x[p][2], x[q][2], NaN)
    end
    xs, ys
end

circle_xy(c, r; n = 40) = (c[1] .+ r .* cos.(range(0, 2π; length = n)),
                           c[2] .+ r .* sin.(range(0, 2π; length = n)))

function draw_frame(mesh::Mesh, x::Vector{V2}, ty, poke::Poke; edges = mesh_edges(mesh),
                    dots = nothing, marker = nothing, preds = [], title = "")
    plt = plot(; aspect_ratio = :equal, xlims = (-1.3, 1.3), ylims = (-0.05, 1.45),
               legend = :topright, title = title, grid = false, size = (560, 360))
    plot!(plt, [-1.3, 1.3], [0, 0]; color = :gray30, lw = 3, label = false)            # table
    plot!(plt, wire_xy(edges, x)...; color = :steelblue, lw = 0.6, alpha = 0.6, label = false)
    dots === nothing || scatter!(plt, dots[1:2:end], dots[2:2:end]; ms = 3, color = :black,
                                 label = "surface dots")
    isnan(ty) || plot!(plt, circle_xy((poke.x, ty), poke.r)...; seriestype = :shape,
                       color = :gray60, label = "tool")
    marker === nothing || scatter!(plt, [marker[1]], [marker[2]]; ms = 6, color = :red,
                                   markerstrokewidth = 0, label = "hidden marker")
    for (i, (lab, p)) in enumerate(preds)
        scatter!(plt, [p[1]], [p[2]]; ms = 6, shape = (:diamond, :utriangle, :square)[mod1(i, 3)],
                 label = lab)
    end
    plt
end

function animate_sim(mesh::Mesh, res::SimResult, poke::Poke; every = 2, title = "", preds = [])
    @assert !isempty(res.nodes) "simulate with record = true to animate"
    edges = mesh_edges(mesh)
    @animate for f in 1:every:length(res.nodes)
        draw_frame(mesh, res.nodes[f], res.tool[f], poke; edges = edges, dots = res.surf[:, f],
                   marker = (res.marker[1, f], res.marker[2, f]),
                   preds = [lab => (P[1, f], P[2, f]) for (lab, P) in preds],
                   title = @sprintf("%s  t = %.2f s", title, (f - 1) * FRAME_DT))
    end
end

# height of the middle (top) surface dot in every frame
top_height(S::Matrix) = S[2 * ((size(S, 1) ÷ 2 + 1) ÷ 2), :]

times(nframes) = (0:nframes-1) .* FRAME_DT

# histograms of stiffness (on a log₁₀ axis) and damping from a particle filter state
function plot_posterior(state; E_true = nothing, α_true = nothing)
    trs = Gen.sample_unweighted_traces(state, 200)
    E = [exp(t[:logE]) for t in trs]; α = [exp(t[:logα]) for t in trs]
    pE = histogram(log10.(E); bins = 40, xlabel = "log₁₀ stiffness E", label = "posterior")
    E_true === nothing || vline!(pE, [log10(E_true)]; lw = 3, label = "truth")
    pα = histogram(α; bins = 40, xlabel = "damping α", label = "posterior")
    α_true === nothing || vline!(pα, [α_true]; lw = 3, label = "truth")
    plot(pE, pα; size = (900, 300))
end
