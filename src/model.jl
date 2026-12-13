# model.jl — the generative model in Gen.
#
#   priors        stiffness, damping and (for force pokes) force: uniform on a log scale
#   blob_model    unknown material → simulate each poke → noisy surface dots
#   rw_proposal   small random steps in log space, for Metropolis-Hastings moves
#
# Stiffness and damping are shared by all pokes (same blob); each force poke has its own force.

const LOGE_RANGE = (log(30.0), log(3000.0))
const LOGA_RANGE = (log(0.3), log(10.0))
const LOGF_RANGE = (log(0.5), log(20.0))

@gen function blob_model(sc::Scene, J::Int)
    logE ~ uniform(LOGE_RANGE...)
    logα ~ uniform(LOGA_RANGE...)
    mat = Material(E = exp(logE), α = exp(logα))
    for j in 1:J
        p = sc.pokes[j]
        if p.mode == :force
            logF = {:poke => j => :logF} ~ uniform(LOGF_RANGE...)    # this poke's unknown force
            p = with_force(p, exp(logF))
        end
        res = simulate_cached(sc, mat, j, p)
        {:poke => j => :surf} ~ broadcasted_normal(res.surf, fill(sc.σ, size(res.surf)))
    end
    return mat
end

@gen function rw_proposal(tr, step)
    logE ~ normal(tr[:logE], step)
    logα ~ normal(tr[:logα], step)
    sc, J = get_args(tr)
    for j in 1:J
        if sc.pokes[j].mode == :force
            {:poke => j => :logF} ~ normal(tr[:poke => j => :logF], step)
        end
    end
end
