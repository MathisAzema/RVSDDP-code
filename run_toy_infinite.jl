# Experiences sur le probleme jouet de la section 6.1 (figures 2 a 4).
#
# Reproduire les resultats de l'article
# -------------------------------------
# Depuis la racine du depot (la premiere fois seulement :
# `julia --project=. -e 'import Pkg; Pkg.instantiate()'`), lancer `julia`, puis :
#
#     include("run_toy_infinite.jl")
#
#     # 1. Entrainement : 100 iterations, beta = 0.99, L(k) = k, batch de 1,
#     #    pour RV-SDDP (random_shift) et Cyclic SDDP (no_shift).
#     run_toy_infinite(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], [RVSDDP.refine_all])
#
#     # 2. Coupes actives apres chaque iteration : panneau de droite de la
#     #    figure 4, et coupes que l'etape 3 rejoue. A faire avant l'etape 3.
#     run_active_toy(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], [RVSDDP.refine_all], 1:100)
#
#     # 3. Evaluation hors echantillon (Protocole 1, N = 1000) toutes les trois
#     #    iterations. Attention : ici la liste d'iterations vient AVANT le schema.
#     run_evaluate(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], 1:3:100, [RVSDDP.refine_all], [1000])
#
#     # 4. Les figures sont ensuite tracees par `results_toy.ipynb` (la graine 1
#     #    pour les figures 2 et 3, les dix graines pour la figure 4).
#
#     # 5. Cout exact J(x0) de la politique apres chaque iteration, sans
#     #    simulation (`cost_exact.csv` ; calculs dans toy_exact.jl, methode et
#     #    verifications dans notebook_toy_beta.ipynb). Ne demande que l'etape 1.
#     #    Pour plusieurs beta :
#     betas = [0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9999]
#     run_toy_infinite(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], betas, [RVSDDP.refine_all])
#     run_exact_cost(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], betas, [RVSDDP.refine_all])
#
#     # 6. V* exacte, reference des couts de l'etape 5 : V*(x) pour x = 0, ..., 250
#     #    dans `results_toy/v_star/v_star_<beta>.csv` (toy_exact.jl). Ne demande
#     #    aucun entrainement.
#     run_v_star(betas)

import Pkg
# Pkg.instantiate()
Pkg.activate(".")

using Distributed

# Cores given to each training run. `RVSDDP.train(; parallel = k)` now really
# spreads the k trajectories of a batch over k cores, but a Distributed worker
# is started with one thread unless it is told otherwise, so set this to the
# `parallel` value used below to get that speed-up.
#
# Keep Nbworkers * ThreadsPerWorker <= the number of physical cores: these
# experiments are wall-clock limited, so oversubscribing the machine would
# distort the reported times. Leaving it at 1 reproduces the previous
# behaviour exactly (the batch is then simulated one trajectory at a time).
ThreadsPerWorker = 1
Nbworkers = 15
# `nworkers()` vaut 1 quand aucun worker ne tourne (le master est compte) : on
# repart donc d'une table rase, comme dans run_msppy.jl, pour avoir exactement
# `Nbworkers` workers.
if nprocs() > 1
    rmprocs(workers())
end
addprocs(Nbworkers; exeflags = "-t $(ThreadsPerWorker)")

@everywhere import Pkg
@everywhere Pkg.activate(".")
@everywhere using Random
@everywhere using RVSDDP

# Solver : Gurobi if available (package installed and license valid),
# otherwise HiGHS. The choice is made once, on the master process,
# then imposed on all workers: a limited license could make some of them
# fall back to HiGHS, and the experiment could silently mix two solvers.
# This way, a worker that does not get Gurobi while the master did will fail.
#
# The two solvers may not reproduce exactly the same cuts in case of degeneracy.
use_gurobi = try
    using Gurobi
    finalize(Gurobi.Env())   # echoue ici si la licence est indisponible
    true
catch e
    @warn "Gurobi not available, falling back to HiGHS. Error: $e"
    false
end

@everywhere const USE_GUROBI = $use_gurobi
@everywhere if USE_GUROBI
    using Gurobi
else
    using HiGHS
end
@everywhere const GRB_ENV = USE_GUROBI ? Gurobi.Env() : nothing
@everywhere USE_GUROBI && Gurobi.GRBsetintparam(GRB_ENV, "Threads", 1)
@everywhere optimizer = USE_GUROBI ? (() -> Gurobi.Optimizer(GRB_ENV)) : HiGHS.Optimizer

# Probleme jouet de la section 6.1 de l'article, equation (20) : x dans [0, 250],
# x0 = 150, apports {50, 100} equiprobables, quatre centrales thermiques, demande
# 80, defaillance a 50 (au plus 60), deversement a 1. Doit rester identique au
# `subproblem_builder` de notebook_toy.ipynb et results_toy.ipynb, qui rejouent
# les coupes ecrites ici.
@everywhere function subproblem_builder(subproblem::Model, node::Int, discount_factor::Float64)
    thermal_capacity = [10.0, 15.0, 10.0, 5.0]
    thermal_cost = [1.0, 2.0, 5.0, 10.0]
    # State variables
    @variable(subproblem, 0 <= volume <= 250, RVSDDP.State, initial_value = 150)
    # Control variables
    @variables(subproblem, begin
        0 <= thermal_generation[j in 1:4] <= thermal_capacity[j]
        0 <= hydro_generation <= 100
        0 <= hydro_spill <= 250
        0 <= deficit <= 60
    end)
    # Random variables
    @variable(subproblem, inflow)
    Ω = [50.0, 100.0]
    P = [1 / length(Ω) for _ in Ω]
    RVSDDP.parameterize(subproblem, Ω, P) do ω
        return JuMP.fix(inflow, ω)
    end

    # Transition function and constraints
    @constraints(
        subproblem,
        begin
            volume.out == volume.in - hydro_generation - hydro_spill + inflow
            hydro_generation + sum(thermal_generation) + deficit == 80
        end
    )
    # Stage-objective
    @stageobjective(
        subproblem,
        sum(thermal_cost[j] * thermal_generation[j] for j in 1:4) + hydro_spill + 50 * deficit,
    )
    return subproblem
end

@everywhere const period = 1
@everywhere graph = RVSDDP.InfiniteLinearGraph(period);

# Schema d'echantillonnage de l'entrainement : L(k) = period * k, comme dans
# notebook_toy.ipynb.
@everywhere rollout_sampler() = RVSDDP.InSampleMonteCarlo(rollout_limit = i -> period * i)

@everywhere using CSV, DataFrames

@everywhere const RESULTS_DIR = "results_toy"

# Dossier des resultats d'un entrainement.
@everywhere results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme) = joinpath(
    RESULTS_DIR,
    "$(RVSDDP.method_label(shift_function, refine_scheme))_parallel_$(parallel)",
    string(discount_factor),
    "seed_$(seed)_iter_$(iter_max)",
)

# Rend au systeme la memoire du job qui vient de se terminer sur ce worker. Ses
# modeles ne sont liberes (finaliseurs du solveur compris) qu'au passage du
# ramasse-miettes, qu'un worker inactif ne declenche jamais : sans cet appel, la
# memoire d'un run de 10 h resterait occupee tant que le worker vit, par exemple
# pendant qu'il attend la fin des autres. `malloc_trim` rend ensuite au systeme
# ce que glibc garde de cote. Le socle du worker (Julia, paquets, code compile,
# ~0,9 Go) reste, lui, jusqu'a la fin de la session. A appeler une fois le job
# revenu, pas dans le job : ses variables locales le garderaient en vie.
@everywhere function release_memory()
    GC.gc(true)
    GC.gc(true)   # le second passage recupere ce que les finaliseurs ont libere
    Sys.islinux() && ccall(:malloc_trim, Cint, (Cint,), 0)
    return
end

@everywhere function rvsddp_job(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme)
    model = RVSDDP.PolicyGraph(
        subproblem_builder,
        graph;
        sense = :Min,
        lower_bound = 0.0,
        optimizer = optimizer,
        discount_factor=discount_factor,
    )

    Random.seed!(seed)
    Cuts=RVSDDP.train(model; refine_scheme=refine_scheme, parallel=parallel, sampling_scheme=rollout_sampler(), iteration_limit = iter_max, infinite = true, shift_function=shift_function);

    folder3 = results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme)
    mkpath(folder3)

    RVSDDP.save_cuts(model, folder3)
    RVSDDP.save_parallel_timings(model, folder3)

    delta_data = []
    for (_, node) in model.nodes
        for (iter,delta) in enumerate(node.delta)
            push!(delta_data, Dict(
                :node => node.index,
                :iteration => iter,
                :delta => delta,
            ))
        end
    end

    CSV.write("$(folder3)/deltas.csv", DataFrame(delta_data))

    approx_value_data = []
    for (iter,val) in enumerate(model.approx_value)
        push!(approx_value_data, Dict(
            :iteration => iter,
            # `val` is the (elapsed time, value) pair `backward_pass` records.
            # Split it here: written as a tuple it would land in a single
            # stringified column, and `_add_cuts` reads the two back separately.
            :time => val[1],
            :approx_value => val[2],
        ))
    end

    CSV.write("$(folder3)/approx_values.csv", DataFrame(approx_value_data))
end

function run_toy_infinite(seed_list, parallel, iter_max_list, shift_function_list, discount_factor_list, refine_scheme_list)
    combos = [(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme) for seed in seed_list for iter_max in iter_max_list for shift_function in shift_function_list for discount_factor in discount_factor_list for refine_scheme in refine_scheme_list]

    results = pmap(combos) do (seed, parallel, iter_max, shift_function, discount_factor, refine_scheme)
        rvsddp_job(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme)
        release_memory()
    end
    return 
end

# `active_only` replays only the cuts `run_active_toy` recorded as active at
# `iter_limit`, which leaves the policy unchanged --- the cuts left out are
# dominated everywhere on the state box --- while making every subproblem of the
# simulation that much smaller. It falls back on the full replay, with a
# warning, when `run_active_toy` has not been run on `folder` for that
# iteration count.
@everywhere function evaluate_job(folder, iter_limit, N, discount_factor; active_only = true)

    TimeHorizon = Int(ceil(log(0.001)/(log(discount_factor))))

    model = RVSDDP.PolicyGraph(
        subproblem_builder,
        graph;
        sense = :Min,
        lower_bound = 0.0,
        optimizer = optimizer,
        discount_factor=discount_factor,
    )

    RVSDDP._add_cuts_iter(model, iter_limit, folder; active_only = active_only);

    Random.seed!(12345)

    simulations= RVSDDP.simulate(
            model,
            N;
            sampling_scheme = RVSDDP.InSampleMonteCarlo(max_depth=TimeHorizon),
        )

    oos_horizon = [sum((discount_factor^(t-1))*simulations[k][t][:stage_objective] for t in 1:TimeHorizon) for k in 1:N]
    oos_5 = [sum((discount_factor^(t-1))*simulations[k][t][:stage_objective] for t in 1:min(5*12,TimeHorizon)) for k in 1:N]
    oos_10 = [sum((discount_factor^(t-1))*simulations[k][t][:stage_objective] for t in 1:min(10*12,TimeHorizon)) for k in 1:N]
    oos_end_of_horizon = [simulations[k][TimeHorizon][:cost_end_of_horizon] for k in 1:N]

    folder_res = "$(folder)/oos"
    mkpath(folder_res)

    CSV.write("$(folder_res)/oos_horizon_$(iter_limit)_$(TimeHorizon)_$N.csv", DataFrame(iteration=1:N, oos_horizon=oos_horizon))
    CSV.write("$(folder_res)/oos_end_of_horizon_$(iter_limit)_$(TimeHorizon)_$N.csv", DataFrame(iteration=1:N, oos_end_of_horizon=oos_end_of_horizon))
    CSV.write("$(folder_res)/oos_5_$(iter_limit)_$(TimeHorizon)_$N.csv", DataFrame(iteration=1:N, oos_horizon=oos_5))
    CSV.write("$(folder_res)/oos_10_$(iter_limit)_$(TimeHorizon)_$N.csv", DataFrame(iteration=1:N, oos_horizon=oos_10))

end

function run_evaluate(seed_list, parallel, iter_max_list, shift_function_list, discount_factor_list, iter_list, refine_scheme_list, N_list; active_only = true)
    combos = [(results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme), iter_limit, N, discount_factor) for seed in seed_list for iter_max in iter_max_list for shift_function in shift_function_list for discount_factor in discount_factor_list for refine_scheme in refine_scheme_list for iter_limit in iter_list for N in N_list]

    results = pmap(combos) do (folder, iter_limit, N, discount_factor)
        evaluate_job(folder, iter_limit, N, discount_factor; active_only = active_only)
        release_memory()
    end
    return 
end

@everywhere function active_job_toy(folder, iter_list, discount_factor)

    active_cuts_data = []
    # Which cuts are active, keyed by iteration limit. `active_cuts.csv` keeps
    # only their number, as before; this is what `evaluate_job` replays from.
    indices_by_limit = Dict{Int,Dict{Int,Vector{Int}}}()
    for iter_limit in iter_list
        model = RVSDDP.PolicyGraph(
            subproblem_builder,
            graph;
            sense = :Min,
            lower_bound = 0.0,
            optimizer = optimizer,
            discount_factor=discount_factor,
        )

        RVSDDP._add_cuts_iter(model, iter_limit, folder);

        active_cuts = RVSDDP.all_active_cut_indices(model, 1e-4)
        indices_by_limit[iter_limit] = active_cuts

        for t in 1:period
            push!(active_cuts_data, Dict(
                :time => iter_limit,
                :stage => t,
                # La borne inferieure psi0 n'est pas une coupe, voir run_msppy.jl.
                :num_active_cuts => count(>(1), active_cuts[t]),
                :num_cuts => RVSDDP.count_cuts(model[t]),
            ))
        end
    end

    CSV.write("$(folder)/active_cuts.csv", DataFrame(active_cuts_data))
    RVSDDP.save_active_cut_indices(folder, indices_by_limit)

end

function run_active_toy(seed_list, parallel, iter_max_list, shift_function_list, discount_factor_list, refine_scheme_list, iter_list)
    combos = [(results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme), iter_list, discount_factor) for seed in seed_list for iter_max in iter_max_list for shift_function in shift_function_list for discount_factor in discount_factor_list for refine_scheme in refine_scheme_list]

    results = pmap(combos) do (folder, iter, discount_factor)
        active_job_toy(folder, iter, discount_factor)
        release_memory()
    end
    return 
end

# ---------------------------------------------------------------------------
# Cout exact des politiques et V* exacte (etapes 5 et 6)
# ---------------------------------------------------------------------------
# Les calculs exacts sont dans toy_exact.jl, partage avec notebook_toy_beta.ipynb
# qui explique la methode et la verifie. Ils supposent les donnees de
# `subproblem_builder` : `exact_cost_job` et `run_v_star` le controlent contre
# le solveur.
@everywhere include($(joinpath(@__DIR__, "toy_exact.jl")))

@everywhere toy_model(discount_factor) = RVSDDP.PolicyGraph(
    subproblem_builder,
    graph;
    sense = :Min,
    lower_bound = 0.0,
    optimizer = optimizer,
    discount_factor = discount_factor,
)

# Ecrit `cost_exact.csv` dans `folder` : le cout exact J(x0) de la politique
# apres k iterations, pour k = 0 (borne inferieure seule, politique myope) a la
# derniere iteration du run. Garde-fou : a la derniere iteration, le solveur
# doit trouver, en chaque etat atteint et pour chaque apport, le meme etat
# suivant et le meme objectif que `policy_cost`.
@everywhere function exact_cost_job(folder, discount_factor; check = true, tol = 1e-6)
    cuts = saved_cuts(folder)
    iter_max = maximum(cut.iteration for cut in cuts)
    costs = Float64[]
    evaluation = nothing
    for k in 0:iter_max
        evaluation = policy_cost(approximation_after(cuts, k), discount_factor)
        push!(costs, evaluation.cost)
    end
    if check
        model = toy_model(discount_factor)
        RVSDDP._add_cuts_iter(model, iter_max, folder)
        gaps = policy_gaps(model, evaluation)
        if gaps.state > tol * (1 + TOY_X_MAX) || gaps.objective > tol
            error("$(folder), iteration $(iter_max): the exact evaluation disagrees with the solver ",
                  "(next state gap $(gaps.state), relative objective gap $(gaps.objective)).")
        end
    end
    CSV.write(joinpath(folder, "cost_exact.csv"), DataFrame(iteration = 0:iter_max, cost_exact = costs))
    return
end

function run_exact_cost(seed_list, parallel, iter_max_list, shift_function_list, discount_factor_list, refine_scheme_list)
    combos = [(results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme), discount_factor) for seed in seed_list for iter_max in iter_max_list for shift_function in shift_function_list for discount_factor in discount_factor_list for refine_scheme in refine_scheme_list]

    pmap(combos) do (folder, discount_factor)
        exact_cost_job(folder, discount_factor)
        release_memory()
    end
    return
end

# Ecrit `results_toy/v_star/v_star_<beta>.csv` : V*(x) pour x = 0, 1, ..., 250.
# Erreur si le certificat de `toy_bellman_residuals` (bornes de MacQueen)
# garantit moins que `tol` (relatif) sur V*.
function run_v_star(discount_factor_list; tol = 1e-6)
    folder = joinpath(RESULTS_DIR, "v_star")
    mkpath(folder)
    for discount_factor in discount_factor_list
        sol = toy_v_star(discount_factor)
        a, b = extrema(toy_bellman_residuals(toy_model(discount_factor), sol.xs, sol.v))
        error_bound = max(abs(a), abs(b)) / (1 - discount_factor)
        println("beta = $(discount_factor): V*(x0) = $(sol.v[findfirst(==(TOY_X0), sol.xs)]), |V - V*| <= $(error_bound)")
        if error_bound > tol * (1 + maximum(abs, sol.v))
            error("beta = $(discount_factor): the certificate only gives |V - V*| <= $(error_bound).")
        end
        CSV.write(joinpath(folder, "v_star_$(discount_factor).csv"), DataFrame(x = Int.(sol.xs), v_star = sol.v))
    end
    return
end
