# Experiences sur le probleme jouet B : un reservoir, demande 80,
# quatre paliers thermiques, apports {50, 100} equiprobables. Meme protocole
# que run_toy_infinite.jl, resultats ecrits sous `results_toy_B_50_100/`.
#
# Avec les apports {50, 90} d'origine, l'entrainement explorait trop peu le
# haut du reservoir (x > 225) et V y restait mal approchee, pour les deux
# methodes ; {50, 100} corrige cela sans trop changer le probleme.
#
# Lancer les experiences
# ----------------------
# Depuis la racine du depot (la premiere fois seulement :
# `julia --project=. -e 'import Pkg; Pkg.instantiate()'`), lancer `julia`, puis :
#
#     include("run_toy_infinite_B.jl")
#
#     # 1. Entrainement : 100 iterations, beta = 0.99, L(k) = k, batch de 1,
#     #    pour RV-SDDP (random_shift) et Cyclic SDDP (no_shift).
#     run_toy_infinite(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], [RVSDDP.refine_all])
#
#     # 2. Coupes actives apres chaque iteration, et coupes que l'etape 3
#     #    rejoue. A faire avant l'etape 3.
#     run_active_toy(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], [RVSDDP.refine_all], 1:100)
#
#     # 3. Evaluation hors echantillon (Protocole 1, N = 1000) toutes les trois
#     #    iterations. Attention : ici la liste d'iterations vient AVANT le schema.
#     run_evaluate(1:10, 1, [100], [RVSDDP.random_shift, RVSDDP.no_shift], [0.99], 1:3:100, [RVSDDP.refine_all], [1000])
#
#     # 4. Les figures sont ensuite construites par `results_toy_B.ipynb`. Tout
#     #    code qui rejoue ces coupes doit utiliser le `build_1d` ci-dessous.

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
Nbworkers = 10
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

# Probleme jouet B de notebook_toy_B.ipynb. Doit rester identique au `build_1d`
# de ce notebook, et de tout code qui rejoue les coupes ecrites ici.
@everywhere begin
    # Apports possibles, equiprobables
    const Ω = [50, 100]

    # En unites d'energie
    const d = 80                   # Demande sur un pas de temps
    const capa_th = [10 15 10 5]   # Capacites de production thermique par palier
    const gh_sup = 100             # Generation hydraulique max sur un pas de temps
    const Emax, E0 = 250, 150      # Stock max, initial

    # En cout
    const K = 50                   # Cout d'une unite de blackout
    const c_th = [1 2 5 10]        # Thermiques
    const c_spill = 1              # Penalisation pour le relachement d'eau

    const nb_palier_th = length(capa_th)   # Nombre de paliers thermiques
end

@everywhere function build_1d(sp::Model, node::Int, discount_factor::Float64)
    nb_res = 1 # nombre de reservoirs
    # State variable
    @variable(sp, 0 <= volume[1:nb_res] <= Emax, RVSDDP.State, initial_value = E0)

    # Control variables
    @variable(sp, 0 <= thermal_generation[i=1:nb_palier_th] <= capa_th[i])
    @variable(sp, 0 <= hydro_generation[1:nb_res] <= gh_sup) # quantite d'eau turbinee
    @variable(sp, 0 <= spill[1:nb_res]) # quantite d'eau relachee sans etre turbinee
    @variable(sp, 0 <= deficit) # demande non satisfaite

    # Random variable
    @variable(sp, inflow[1:nb_res])
    RVSDDP.parameterize(sp, Ω) do ω
        JuMP.fix.(inflow, ω)
    end

    # Transition function and constraints
    @constraints(
        sp,
        begin
            [i in 1:nb_res], volume[i].out == volume[i].in - hydro_generation[i] - spill[i] + inflow[i]
            deficit + sum(hydro_generation) + sum(thermal_generation) == d
        end
    )
    # Stage-objective
    @stageobjective(sp, c_spill*sum(spill) + K*deficit + sum(thermal_generation[i]*c_th[i] for i in 1:nb_palier_th))
    return sp
end

@everywhere const period = 1
@everywhere graph = RVSDDP.InfiniteLinearGraph(period);

# Le schema d'echantillonnage de notebook_toy_B.ipynb (`rollout_sampler`).
@everywhere rollout_sampler() = RVSDDP.InSampleMonteCarlo(max_depth = 10000, rollout_limit = i -> period*i)

@everywhere const RESULTS_DIR = "results_toy_B_50_100"

@everywhere results_folder(seed, parallel, iter_max, shift_function, discount_factor, refine_scheme) = joinpath(
    RESULTS_DIR,
    "$(RVSDDP.method_label(shift_function, refine_scheme))_parallel_$(parallel)",
    string(discount_factor),
    "seed_$(seed)_iter_$(iter_max)",
)

@everywhere using CSV, DataFrames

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
        build_1d,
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
        build_1d,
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
            build_1d,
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
