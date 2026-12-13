# inference.jl — from observed surface dots back to stiffness, damping and force.


"Synthetic data: simulate every poke of a world scene with the true material, add noise."
function make_observations(sc::Scene, mat::Material; σ = 0.005)
    map(eachindex(sc.pokes)) do j
        r = simulate_poke(sc, mat, j)
        r.ok || @warn "world simulation of poke $j failed"
        r.surf .+ σ .* randn(size(r.surf))
    end
end

normalized_weights(state) = (lw = get_log_weights(state); w = exp.(lw .- maximum(lw)); w ./ sum(w))

function wquantile(x, w, q)
    o = sortperm(x); c = cumsum(w[o])
    x[o[min(searchsortedfirst(c, q), length(x))]]
end

"Weighted median and 90 % interval of stiffness and damping."
function summarize(state)
    w = normalized_weights(state)
    E = [exp(tr[:logE]) for tr in state.traces]
    α = [exp(tr[:logα]) for tr in state.traces]
    (E_med = wquantile(E, w, 0.5), E_lo = wquantile(E, w, 0.05), E_hi = wquantile(E, w, 0.95),
     α_med = wquantile(α, w, 0.5), α_lo = wquantile(α, w, 0.05), α_hi = wquantile(α, w, 0.95))
end

"Weighted median and 90 % interval of the force of force-poke j."
function force_summary(state, j)
    w = normalized_weights(state)
    F = [exp(tr[:poke => j => :logF]) for tr in state.traces]
    (F_med = wquantile(F, w, 0.5), F_lo = wquantile(F, w, 0.05), F_hi = wquantile(F, w, 0.95))
end

# particle filter over pokes -> poke, reweight, resample, rejuvenate. 
function run_smc(sc::Scene, observations; N = 50, n_mh = 4, step = 0.1, verbose = true)
    state = Gen.initialize_particle_filter(blob_model, (sc, 0), choicemap(), N)
    for j in eachindex(observations)
        obs = choicemap((:poke => j => :surf, observations[j]))
        Gen.particle_filter_step!(state, (sc, j), (NoChange(), UnknownChange()), obs)
        Gen.maybe_resample!(state; ess_threshold = N / 2)
        for i in 1:N, _ in 1:n_mh
            state.traces[i], _ = mh(state.traces[i], rw_proposal, (step,))
        end
        s = summarize(state)
        verbose && @printf("after poke %d: E ≈ %.0f [%.0f, %.0f], α ≈ %.2f\n",
                           j, s.E_med, s.E_lo, s.E_hi, s.α_med)
    end
    state
end

const SIGMA_SCHEDULE = [1.0, 0.6, 0.4, 0.25, 0.16, 0.1, 0.07, 0.05, 0.035,
                        0.025, 0.018, 0.015, 0.012, 0.010, 0.008]


# all pokes at once with different sigma (noise level)
# reweight for new sigma, resample, move particles with a mix of big and small MH steps
function run_tempered(sc::Scene, observations; σs = SIGMA_SCHEDULE, N = 50, n_mh = 3, verbose = true)
    J = length(observations)
    obs = choicemap()
    for j in 1:J; obs[:poke => j => :surf] = observations[j]; end
    state = Gen.initialize_particle_filter(blob_model, (with_sigma(sc, σs[1]), J), obs, N)
    for (k, σ) in enumerate(σs)
        k > 1 && Gen.particle_filter_step!(state, (with_sigma(sc, σ), J),
                                           (UnknownChange(), NoChange()), choicemap())
        w = normalized_weights(state)
        ess = 1 / sum(abs2, w)
        Gen.maybe_resample!(state; ess_threshold = N / 2)
        for i in 1:N, _ in 1:n_mh
            step = rand() < 0.3 ? 0.3 : 0.03                      # 30 % jumps, 70 % fine moves
            state.traces[i], _ = mh(state.traces[i], rw_proposal, (step,))
        end
        s = summarize(state)
        verbose && @printf("σ = %.3f: ESS %4.1f, E ≈ %.0f [%.0f, %.0f], α ≈ %.2f [%.2f, %.2f]\n",
                           σ, ess, s.E_med, s.E_lo, s.E_hi, s.α_med, s.α_lo, s.α_hi)
    end
    state
end

# Log probability of one setting together with the data
function log_joint(sc::Scene, observations; E, α, F = Dict{Int,Float64}())
    cm = choicemap((:logE, log(E)), (:logα, log(α)))
    for (j, Fj) in F; cm[:poke => j => :logF] = log(Fj); end
    for j in eachindex(observations); cm[:poke => j => :surf] = observations[j]; end
    last(Gen.generate(blob_model, (sc, length(observations)), cm))
end

# exact (unnormalized) log posterior on a grid of E and α, for displacement pokes
function grid_posterior(sc::Scene, observations; Es = exp.(range(LOGE_RANGE...; length = 30)),
                        αs = exp.(range(LOGA_RANGE...; length = 15)))
    L = [log_joint(sc, observations; E = E, α = α) for α in αs, E in Es]
    Es, αs, L
end
