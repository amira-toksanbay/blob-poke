# experiments.jl — the comparisons over many conditions.


const TEST_MARKERS = [V2(0.15, 0.55), V2(0.0, 0.85), V2(0.45, 0.35), V2(-0.35, 0.40)]

default_test_grid() = vec([Poke(x = x, r = r, speed = s, depth = d)
                           for s in (0.5, 2.0, 5.0), d in (0.15, 0.30), r in (0.08, 0.25), x in (0.0, 0.4)])

function run_condition_grid(test_grid, markers; world_mesh, model_mesh, truth, mat_hat, mat_off,
                            σ_obs = 0.005, tag = "grid")
    results = []; paths = Dict(); obs = Dict()
    for (pk, p) in enumerate(test_grid)
        r_gt  = simulate_poke(make_scene(Symbol("$(tag)_gt_$pk"), world_mesh, [p]), truth; record = true)
        mod_s = make_scene(Symbol("$(tag)_mod_$pk"), model_mesh, [p])
        r_hat = simulate_poke(mod_s, mat_hat; record = true)
        r_off = simulate_poke(mod_s, mat_off; record = true)
        if !(r_gt.ok && r_hat.ok && r_off.ok)
            println("poke $pk failed, skipped"); continue
        end
        obs[pk] = r_gt.surf .+ σ_obs .* randn(size(r_gt.surf))
        for (mk, m) in enumerate(markers)
            tru  = point_path(world_mesh, r_gt, locate(world_mesh, m))
            mp   = locate(model_mesh, m)
            phys = point_path(model_mesh, r_hat, mp)
            off  = point_path(model_mesh, r_off, mp)
            heur = predict_marker_mvc(obs[pk], V2(tru[1, 1], tru[2, 1]))
            paths[(pk, mk)] = (truth = tru, phys = phys, heur = heur)
            push!(results, (poke = pk, speed = p.speed, depth = p.depth, r = p.r, x = p.x, marker = mk,
                            phys = marker_rmse(phys, tru), phys_off = marker_rmse(off, tru),
                            heur = marker_rmse(heur, tru)))
        end
    end
    results, paths, obs
end


function by_factor(results, key)
    for v in sort(unique(getfield.(results, key)))
        rs = filter(r -> getfield(r, key) == v, results)
        @printf("%-6s = %-5g physics %.4f | physics, wrong E %.4f | heuristic %.4f | physics wins %2d of %2d\n",
                key, v, mean(r.phys for r in rs), mean(r.phys_off for r in rs),
                mean(r.heur for r in rs), count(r -> r.phys < r.heur, rs), length(rs))
    end
    println()
end


prediction_gap(P) = vec(sqrt.(sum(abs2, P.phys .- P.heur; dims = 1)))


function pick_stimuli(results, paths; visible = 0.03, n = 6, n_controls = 3)
    sep = map(results) do r
        d = prediction_gap(paths[(r.poke, r.marker)])
        merge(r, (d_max = maximum(d), t_max = (argmax(d) - 1) * FRAME_DT, d_rms = sqrt(mean(abs2, d))))
    end
    sort!(sep; by = r -> -r.d_max)
    best_per_poke = [first(filter(r -> r.poke == pk, sep)) for pk in unique(r.poke for r in sep)]
    chosen   = filter(r -> r.d_max > visible, best_per_poke)
    chosen   = chosen[1:min(n, length(chosen))]
    controls = sort(sep; by = r -> r.d_max)[1:min(n_controls, length(sep))]
    sep, chosen, controls
end
