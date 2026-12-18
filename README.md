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

* **`run_*.jl`**
  Scripts used to generate the numerical results for the paper. The header of
  each script lists the exact calls that reproduce the corresponding section.

* **`results msppy.ipynb`** and **`results_toy.ipynb`**
  Notebooks that turn the raw outputs of the `run_*.jl` scripts into the tables
  and figures of the article.

* **Numerical results are not versioned.** The scripts write them to
  `results_msppy/` and `results_toy/`, which are listed in `.gitignore`: rerun
  the scripts to regenerate them.
