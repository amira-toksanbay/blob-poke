# predict.jl — predicting where the hidden marker goes during a new poke.
#
#   mvc_weights, predict_marker_mvc   the surface heuristic: no physics, a blend of the visible dots
#   predict_marker_physics            physics predicting blind: simulate under each posterior particle
#   point_path                        any material point's path from a recorded simulation
#   marker_rmse, marker_error         how far a prediction is from the truth
#
# The third observer, the physics tracker, is in tracker.jl.

#Mean-value coordinates of point x with respect to the closed polygon P
function mvc_weights(P::Vector{V2}, x::V2)
    m = length(P)
    s = [p - x for p in P]; r = norm.(s)
    any(<(1e-12), r) && return [Float64(i == argmin(r)) for i in 1:m]
    α = [atan(s[i][1] * s[mod1(i + 1, m)][2] - s[i][2] * s[mod1(i + 1, m)][1],
              dot(s[i], s[mod1(i + 1, m)])) for i in 1:m]
    w = [(tan(α[mod1(i - 1, m)] / 2) + tan(α[i] / 2)) / r[i] for i in 1:m]
    w ./ sum(w)
end


# surface heuristics -> marker = weighted blend of the surface dots -> apply same weights to the observed dots
# assumption: the marker keeps the same relative position among the surface dots throughout the poke.
function predict_marker_mvc(obs::Matrix{Float64}, marker0::V2)
    K = size(obs, 1) ÷ 2
    dots(f) = [V2(obs[2k-1, f], obs[2k, f]) for k in 1:K] # helper function
    w = mvc_weights(dots(1), marker0)
    reduce(hcat, [Vector(sum(w[k] * dots(f)[k] for k in 1:K)) for f in 1:size(obs, 2)]) #apply the same weights to every frame
end


function predict_marker_physics(sc_test::Scene, state; j = 1)
    w = normalized_weights(state)
    sum(wi * simulate_cached(sc_test, Material(E = exp(tr[:logE]), α = exp(tr[:logα])), j).marker
        for (tr, wi) in zip(state.traces, w))
end

#Path of material point mp in a recorded simulation
point_path(mesh::Mesh, res::SimResult, mp::MatPoint) =
    reduce(hcat, [Vector(eval_point(mesh, x, mp)) for x in res.nodes])

#Root-mean-square distance between a predicted and a true path over all frames
marker_rmse(pred, truth) = sqrt(mean(sum(abs2, pred .- truth; dims = 1)))

# Distance between a predicted and a true path, frame by frame
marker_error(pred, truth) = vec(sqrt.(sum(abs2, pred .- truth; dims = 1)))
