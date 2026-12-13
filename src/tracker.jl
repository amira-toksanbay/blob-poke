# tracker.jl — the third observer: physics that keeps checking against what it sees.
#
#   track_kernel           one frame: a small smooth nudge to the velocities, physics, observe
#   prior_from_posterior   a narrow material prior centred on what tempered SMC inferred
#   run_tracker            a bootstrap particle filter over the frames of one poke
#
# Each particle is a whole blob: its own material, node positions and velocities, and tool.

@gen function track_kernel(s::BlobState, mesh::Mesh, mat::Material, poke::Poke,
                           surf::Vector{MatPoint}, σ::Float64, σv::Float64)
    # 1. a small, smooth random nudge to the velocities (the model admitting its physics is approximate)
    g = zeros(6)
    for i in 1:6
        g[i] = {(:g, i)} ~ normal(0.0, σv)
    end
    v = [mesh.pinned[i] ? s.v[i] :
         s.v[i] + V2(g[1] + g[2] * s.x[i][1] + g[3] * s.x[i][2],
                     g[4] + g[5] * s.x[i][1] + g[6] * s.x[i][2]) for i in eachindex(s.v)]
    # 2. one frame of physics
    s1, ok = step_frame(mesh, mat, poke, BlobState(s.x, v, s.t, s.ty, s.tv))
    # 3. what the observer sees (a failed simulation explains nothing)
    dots = ok ? surface_dots(mesh, s1.x, surf) : fill(1e3, 2length(surf))
    surf_obs ~ broadcasted_normal(dots, fill(σ, length(dots)))
    return ok ? s1 : BlobState(s.x, s.v, s1.t, s1.ty, s1.tv)   # never pass on a broken state
end


function prior_from_posterior(state; sE_min = 0.05, sα_min = 0.10)
    s = summarize(state)
    (μE = log(s.E_med), sE = max((log(s.E_hi) - log(s.E_lo)) / 3.3, sE_min),
     μα = log(s.α_med), sα = max((log(s.α_hi) - log(s.α_lo)) / 3.3, sα_min))
end

draw_material(pr) = Material(E = exp(pr.μE + pr.sE * randn()), α = exp(pr.μα + pr.sα * randn()))

#N evenly spaced draws through the cumulative weights.
function systematic_resample(w)
    N = length(w); c = cumsum(w); c[end] = 1.0
    u = (rand() .+ (0:N-1)) ./ N
    idx = Vector{Int}(undef, N); j = 1
    for i in 1:N
        while u[i] > c[j]; j += 1; end
        idx[i] = j
    end
    idx
end


function run_tracker(mesh::Mesh, poke::Poke, surf::Vector{MatPoint}, marker_mp::MatPoint,
                     obs::Matrix{Float64}; prior, N = 100, σ = 0.01, σv = 0.03)
    T = size(obs, 2) - 1                               # column 1 is the starting frame
    mats   = [draw_material(prior) for _ in 1:N]
    states = [initial_state(mesh, mats[i], poke) for i in 1:N]
    logw   = zeros(N)
    marker = zeros(2, T + 1)
    marker[:, 1] = sum(eval_point(mesh, states[i].x, marker_mp) for i in 1:N) / N
    ess = zeros(T); surprise = zeros(T)
    for t in 1:T
        cm = choicemap((:surf_obs, obs[:, t + 1]))
        inc = zeros(N)
        for i in 1:N
            tr, inc[i] = Gen.generate(track_kernel, (states[i], mesh, mats[i], poke, surf, σ, σv), cm)
            states[i] = get_retval(tr)
        end
        surprise[t] = -(Gen.logsumexp(logw .+ inc) - Gen.logsumexp(logw))
        logw .+= inc
        w = exp.(logw .- maximum(logw)); w ./= sum(w)
        marker[:, t + 1] = sum(w[i] * eval_point(mesh, states[i].x, marker_mp) for i in 1:N)
        ess[t] = 1 / sum(abs2, w)
        if ess[t] < N / 2
            idx = systematic_resample(w)
            states = states[idx]; mats = mats[idx]; logw .= 0.0
        end
    end
    (marker = marker, ess = ess, surprise = surprise, mats = mats)
end
