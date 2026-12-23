* **`src/`**
  Source code of the `RVSDDP` Julia package.

* **`notebook_toy.ipynb`**
  A good entry point to learn how to use the `RVSDDP` package on a small toy
  example. In particular, useful parameters of the `train` function include:

  * `parallel`: number of forward passes
  * `time_limit` or `cut_limit`: stopping criterion
  * `shift_function`: `RVSDDP.no_shift` (`delta = 0`) or
    `RVSDDP.random_shift` for random shifts
  * `refine_scheme`: `RVSDDP.refine_all` for one cut at each point of the
    forward pass (scheme A), or `RVSDDP.refine_periodic` for the Shapiro-style
    refinement (scheme B)

* **`notebook_toy_beta.ipynb`** and **`toy_exact.jl`**
  Exact computations on the toy example: the optimal value function `V*`, by
  policy iteration on a finite MDP, and the exact expected cost of the policy
  that SDDP holds after `k` iterations, in place of a Monte Carlo estimate.
  The notebook explains and checks the method; `toy_exact.jl` holds the code,
  shared with `run_toy_infinite.jl`.

* **`run_*.jl`**
  Scripts used to generate the numerical results for the paper. The header of
  each script lists the exact calls that reproduce the corresponding section.

* **`results msppy.ipynb`** and **`results_toy.ipynb`**
  Notebooks that turn the raw outputs of the `run_*.jl` scripts into the tables
  and figures of the article.

* **Numerical results are not versioned.** The scripts write them to
  `results_msppy/` and `results_toy/`, which are listed in `.gitignore`: rerun
  the scripts to regenerate them.
