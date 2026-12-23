# Exact computations on the toy problem of Section 6.1 (equation (20)): the
# optimal value function V*, and the exact cost of the policy SDDP holds after k
# iterations. Shared by run_toy_infinite.jl and notebook_toy_beta.ipynb, which
# explains the method and checks it.
#
# The reduction. For a state x and an inflow xi, choosing the next state x+
# amounts to choosing the release r = x + xi - x+ >= 0. Hydro generation is free
# and spilling costs 1, so it is optimal to turbine min(r, 80) (the demand caps
# it) and to spill the rest: the stage cost only depends on r, through
#     phi(r) = C(80 - min(r, 80)) + max(r - 80, 0),
# where C serves the residual demand in merit order. phi is convex, piecewise
# linear, with integer kinks. Hence
#  * V* is affine between consecutive integers, and its restriction to
#    {0, 1, ..., 250} is the value function of a finite MDP, which policy
#    iteration solves exactly (`toy_v_star`);
#  * a policy that minimizes phi(x + xi - y) + beta V(y), with V polyhedral,
#    picks y at a kink of phi, a kink of V or a bound. From the integer x0, with
#    integer inflows, it only visits the integers and the "kink of V plus an
#    integer": a finite Markov chain, whose cost is J = (I - beta P)^(-1) c
#    (`policy_cost`).
#
# The data below must stay those of `subproblem_builder` (run_toy_infinite.jl,
# notebook_toy.ipynb, results_toy.ipynb). `toy_bellman_residuals` and
# `policy_gaps` check this against the actual stage problem.

using LinearAlgebra, SparseArrays
using RVSDDP

const TOY_DEMAND = 80.0
const TOY_SPILL_COST = 1.0
const TOY_X0 = 150.0
const TOY_X_MAX = 250.0
const TOY_INFLOWS = [50.0, 100.0]
const TOY_PROBABILITIES = [0.5, 0.5]
# The residual demand is served in merit order: the four thermal plants, then
# deficit.
const TOY_MERIT_CAPACITY = [10.0, 15.0, 10.0, 5.0, 60.0]
const TOY_MERIT_COST = [1.0, 2.0, 5.0, 10.0, 50.0]
# Hydro generation actually used (at most the demand), and the largest release
# (that, plus the largest spillage).
const TOY_HYDRO_USED_MAX = min(100.0, TOY_DEMAND)
const TOY_RELEASE_MAX = TOY_HYDRO_USED_MAX + 250.0
# The kinks of phi, and the two ends of its domain [0, TOY_RELEASE_MAX].
const TOY_RELEASE_BREAKPOINTS = sort(unique(filter(r -> 0 <= r <= TOY_RELEASE_MAX,
    [0.0; TOY_DEMAND .- cumsum(TOY_MERIT_CAPACITY); TOY_HYDRO_USED_MAX; TOY_RELEASE_MAX])))
@assert all(isinteger, TOY_RELEASE_BREAKPOINTS) && all(isinteger, TOY_INFLOWS) &&
        isinteger(TOY_X0) && isinteger(TOY_X_MAX)

function toy_residual_demand_cost(d)
    cost, rest = 0.0, d
    for (capacity, c) in zip(TOY_MERIT_CAPACITY, TOY_MERIT_COST)
        q = min(rest, capacity)
        cost += c * q
        rest -= q
    end
    return rest > 1e-9 ? Inf : cost
end

# Stage cost phi(r) of the release r, Inf when no decision achieves it.
function toy_stage_cost(r)
    (r < -1e-9 || r > TOY_RELEASE_MAX + 1e-9) && return Inf
    r = max(r, 0.0)
    hydro = min(r, TOY_HYDRO_USED_MAX)
    return toy_residual_demand_cost(TOY_DEMAND - hydro) + TOY_SPILL_COST * (r - hydro)
end

# ---------------------------------------------------------------------------
# V*
# ---------------------------------------------------------------------------

"""
    toy_v_star(discount_factor; step = 1.0, tol = 1e-10)

V* on the grid `0:step:250`, by policy iteration on the finite MDP whose states
and actions are the grid points. With `step` dividing the inflows (1 does), this
restriction is exact. The current action is kept while it stays optimal up to
`tol`, which prevents cycling between tied actions.

Returns `(; xs, v, policy, iterations, residual)`, `residual` being the largest
Bellman residual of `v` on the grid.
"""
function toy_v_star(discount_factor; step = 1.0, tol = 1e-10)
    xs = collect(0.0:step:TOY_X_MAX)
    S = length(xs)
    # Q[k][i, j]: stage cost of moving from xs[i] to xs[j] under inflow k (Inf
    # if impossible).
    Q = [[toy_stage_cost(xs[i] + ξ - xs[j]) for i in 1:S, j in 1:S] for ξ in TOY_INFLOWS]
    policy = [[argmin(Q[k][i, :]) for i in 1:S] for k in eachindex(TOY_INFLOWS)]
    v = zeros(S)
    iterations = 0
    while true
        iterations += 1
        # Policy evaluation: v = c + beta P v.
        P = zeros(S, S)
        c = zeros(S)
        for (k, p) in enumerate(TOY_PROBABILITIES), i in 1:S
            P[i, policy[k][i]] += p
            c[i] += p * Q[k][i, policy[k][i]]
        end
        v = (I - discount_factor * P) \ c
        # Policy improvement.
        changed = false
        for k in eachindex(TOY_INFLOWS), i in 1:S
            values = Q[k][i, :] .+ discount_factor .* v
            best = argmin(values)
            if values[policy[k][i]] > values[best] + tol * (1 + abs(values[best]))
                policy[k][i] = best
                changed = true
            end
        end
        changed || break
    end
    Tv = sum(p * [minimum(Q[k][i, :] .+ discount_factor .* v) for i in 1:S]
             for (k, p) in enumerate(TOY_PROBABILITIES))
    return (; xs, v, policy, iterations, residual = maximum(abs.(Tv .- v)))
end

"""
    toy_bellman_residuals(model, xs, v)

Certificate with the actual stage problem. `model` is a fresh `PolicyGraph`
built by `subproblem_builder`, with the discount factor of `v`. The function
`v`, given on the grid `xs` and affine in between, is loaded into it as cuts
(its affine pieces), and `T(v) - v` is evaluated at every grid point with
`RVSDDP.compute_TV`. This residual is affine between grid points, so its
extremes over [0, 250] are on the grid, and MacQueen's bounds
`v + min(Tv - v)/(1 - beta) <= V* <= v + max(Tv - v)/(1 - beta)` follow.
"""
function toy_bellman_residuals(model, xs, v)
    node = model[1]
    child = model[node.children[1].term]
    for i in 1:length(xs)-1
        slope = (v[i+1] - v[i]) / (xs[i+1] - xs[i])
        cut = RVSDDP.CandidateCut(0, 0.0, v[i] - slope * xs[i], Dict(:volume => slope), Dict(:volume => xs[i]))
        RVSDDP._add_cut_constraint_to_model(model, node, node.bellman_function.global_theta, cut,
                                            (0.0, RVSDDP.next_cut_index(child)))
    end
    return [RVSDDP.compute_TV(node, Dict(:volume => x)) - RVSDDP.compute_V(node.value_function, Dict(:volume => x))
            for x in xs]
end

# ---------------------------------------------------------------------------
# Exact cost of a policy
# ---------------------------------------------------------------------------

# Upper envelope max_j (a_j + s_j x) on [0, TOY_X_MAX]: line i is the maximum
# between breaks[i-1] and breaks[i], all of which lie in (0, TOY_X_MAX).
_envelope_breaks(a, s) = [(a[i] - a[i+1]) / (s[i+1] - s[i]) for i in 1:length(a)-1]

function upper_envelope(intercepts, slopes)
    a, s = Float64[], Float64[]
    for j in sortperm(collect(zip(slopes, intercepts)))
        aj, sj = intercepts[j], slopes[j]
        if !isempty(s) && s[end] == sj  # same slope, and a higher intercept
            pop!(a); pop!(s)
        end
        # The last line is dominated once the new one crosses the one before it
        # earlier than the last line does.
        while length(s) >= 2 && (a[end-1] - aj) * (s[end] - s[end-1]) <= (a[end-1] - a[end]) * (sj - s[end-1])
            pop!(a); pop!(s)
        end
        push!(a, aj); push!(s, sj)
    end
    # Only the lines that are the maximum somewhere in (0, TOY_X_MAX) matter.
    breaks = _envelope_breaks(a, s)
    keep = [(i == length(a) || breaks[i] > 0) && (i == 1 || breaks[i-1] < TOY_X_MAX) for i in eachindex(a)]
    a, s = a[keep], s[keep]
    return (intercepts = a, slopes = s, breaks = _envelope_breaks(a, s))
end

function envelope_value(env, y)
    i = searchsortedfirst(env.breaks, y)
    return env.intercepts[i] + env.slopes[i] * y
end

"""
    saved_cuts(folder)

The cuts of node 1 (the only one) of a run saved by `RVSDDP.save_cuts`, lower
bound included, each with its shift history.
"""
function saved_cuts(folder)
    source = RVSDDP.cut_source(folder)
    return [source.row(i) for i in 1:source.n if source.node[i] == 1]
end

"""
    approximation_after(cuts, k)

The upper envelope of V_k, the approximation SDDP held after `k` iterations:
the cuts of iterations <= k (lower bound included), each with the last shift
applied before the end of iteration k --- the rule of
`RVSDDP.add_cuts_to_model`. `cuts` is either `saved_cuts(folder)` or the
`value_function.cut_V` of node 1 of a trained model.
"""
function approximation_after(cuts, k)
    limit = count(cut -> cut.iteration <= k, cuts)
    kept = [cut for cut in cuts if cut.iteration <= k]
    intercepts = [cut.intercept - [s for s in cut.shift if s[2] <= limit][end][1] for cut in kept]
    slopes = [cut.coefficients[:volume] for cut in kept]
    return upper_envelope(intercepts, slopes)
end

"""
    policy_cost(env, discount_factor; start = TOY_X0, tol = 1e-9)

Exact cost, from `start`, of the policy that minimizes
`phi(x + xi - y) + beta V(y)`, `V` being given by its envelope `env`. Among tied
next states, the smallest is taken: ties do not occur for cuts in general
position, and `policy_gaps` checks the policy against the solver anyway.

Returns `(; cost, J, P, c, states, next_states, objectives)`: the cost from
`start`, the cost `J` from every reachable state, the transition matrix `P` and
the expected stage cost `c` of the closed loop on those `states`, and, for each
state and inflow, the next state and the optimal value of the stage problem.
"""
function policy_cost(env, discount_factor; start = TOY_X0, tol = 1e-9)
    # A state is (b, n): the point bases[b] + n, with n an integer.
    bases = [0.0; env.breaks]
    point((b, n)) = bases[b] + n
    states = Tuple{Int,Int}[]
    number = Dict{Tuple{Int,Int},Int}()
    state_number(s) = get!(number, s) do
        push!(states, s)
        length(states)
    end
    state_number((1, Int(start)))
    rows, cols, probabilities, c = Int[], Int[], Float64[], Float64[]
    next_states, objectives = Vector{Float64}[], Vector{Float64}[]
    i = 0
    while i < length(states)  # breadth-first search of the reachable states
        i += 1
        b, n = states[i]
        x = point(states[i])
        expected_cost = 0.0
        push!(next_states, Float64[]); push!(objectives, Float64[])
        for (ξ, p) in zip(TOY_INFLOWS, TOY_PROBABILITIES)
            lo, hi = max(0.0, x + ξ - TOY_RELEASE_MAX), min(TOY_X_MAX, x + ξ)
            # The kinks of y -> phi(x + xi - y) + beta V(y), and the bounds.
            candidates = [(1, 0); (1, Int(TOY_X_MAX)); [(b, n + Int(ξ - r)) for r in TOY_RELEASE_BREAKPOINTS];
                          [(j + 1, 0) for j in searchsortedfirst(env.breaks, lo):searchsortedlast(env.breaks, hi)]]
            filter!(s -> lo - tol <= point(s) <= hi + tol, candidates)
            values = [toy_stage_cost(x + ξ - point(s)) + discount_factor * envelope_value(env, point(s))
                      for s in candidates]
            best = minimum(values)
            ties = findall(v -> v <= best + tol * (1 + abs(best)), values)
            next = candidates[ties[argmin(point.(candidates[ties]))]]
            push!(rows, i); push!(cols, state_number(next)); push!(probabilities, p)
            expected_cost += p * toy_stage_cost(x + ξ - point(next))
            push!(next_states[i], point(next)); push!(objectives[i], best)
        end
        push!(c, expected_cost)
    end
    n_states = length(states)
    P = sparse(rows, cols, probabilities, n_states, n_states)
    J = (I - discount_factor * P) \ c
    return (; cost = J[1], J, P, c, states = point.(states), next_states, objectives)
end

"""
    policy_gaps(model, evaluation)

Compare `evaluation = policy_cost(...)` with the solver. `model` must hold, at
node 1, the cuts the evaluated envelope was built from (for instance replayed
with `RVSDDP.add_cuts_to_model` or `RVSDDP._add_cuts_iter`). At every reachable
state and for every inflow, the stage problem is solved, and the largest gaps
in next state and in objective (relative, `|a - b| / (1 + |b|)`) are returned as
`(; state, objective)`.
"""
function policy_gaps(model, evaluation)
    node = model[1]
    state_gap, objective_gap = 0.0, 0.0
    for (i, x) in enumerate(evaluation.states)
        RVSDDP.set_incoming_state(node, Dict(:volume => x))
        for (j, noise) in enumerate(node.noise_terms)
            @assert noise.term == TOY_INFLOWS[j]
            RVSDDP.parameterize(node, noise.term)
            JuMP.optimize!(node.subproblem)
            objective = JuMP.objective_value(node.subproblem)
            state_gap = max(state_gap, abs(JuMP.value(node.states[:volume].out) - evaluation.next_states[i][j]))
            objective_gap = max(objective_gap, abs(objective - evaluation.objectives[i][j]) / (1 + abs(objective)))
        end
    end
    return (; state = state_gap, objective = objective_gap)
end
