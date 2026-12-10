import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import time
    import gc
    import scipy.stats as stats
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import tensorflow_probability as tfp

    return gc, np, tf, time


@app.cell
def _():
    import gpflow
    import trieste
    from trieste.space import Box
    from trieste.models.gpflow.models import GaussianProcessRegression

    return Box, GaussianProcessRegression, gpflow, trieste


@app.cell
def _():
    # group sequential design assessment imports
    from py_group_sequential_designs import generate_boundaries as bd
    from py_group_sequential_designs import feasibility_penalty as fp
    from py_group_sequential_designs import boundary_manipulations as fmt_bd
    from py_group_sequential_designs import function_to_minimize as fn_min
    from py_group_sequential_designs import generate_gpr_input as gen_input
    from py_group_sequential_designs import simulate as sim
    from py_group_sequential_designs import sample_size as ss

    return bd, fmt_bd, fn_min, fp, sim, ss


@app.cell
def _(np, tf):
    """
    safe_tell: a guarded drop-in for ``ask_tell.tell(new_data)`` in a Trieste loop whose model is a
    ``GaussianProcessRegression`` wrapping a GPflow ``GPR``.

    Written for Trieste 4.5.x + GPflow 2.11 (the versions whose line numbers match the traceback:
    ask_tell_optimization.py:718/746, models/gpflow/models.py:298, gpflow/posteriors.py:423).

    Why the failure point matters
    -----------------------------
    ``tell()`` builds the posterior cache twice:
      1. inside ``model.update(dataset)``  -> new data, OLD hyperparameters   (models.py:193)
      2. inside ``model.optimize(dataset)`` -> new data, NEW hyperparameters  (models.py:298)
    The traceback dies in (2), so (1) produced a finite Cholesky factor for the very same X.
    The NaN therefore comes from what the hyperparameter fit left behind, or from the
    factorization itself on the GPU, not from the query points.

    What safe_tell does
    -------------------
    * Refuses NaN/Inf rows in ``new_data`` before they enter the optimizer's dataset.
    * Snapshots the hyperparameters, calls ``tell()``.
    * On "GPR posterior Cholesky factor is non-finite" it prints a verdict:
        A  fitted hyperparameters are non-finite
        B  hyperparameters finite, but the kernel matrix itself is non-finite (overflow)
        C  K + noise*I is finite and positive definite (checked in NumPy/LAPACK on the CPU),
           so the factorization failed on the default device; C-transient if a retry succeeds
      and saves X, Y and both hyperparameter sets to an .npz.
    * Recovery ladder (recover=True): rebuild the cache on the CPU with the fitted
      hyperparameters; if that is still non-finite, restore the pre-fit hyperparameters (which
      factorized fine on this dataset moments earlier) and rebuild. The loop carries on and the
      returned report says what happened.

    Assumes a single model (the default OBJECTIVE tag) with a homoscedastic Gaussian likelihood.
    """
    from __future__ import annotations

    from typing import Any, Optional

    from gpflow.utilities import multiple_assign, read_values


    def hyperparameters(gpr) -> dict:
        """Copies of the GP hyperparameters only (Trieste also stores the training data as
        variables; those must never be snapshotted/restored, or the model loses the new point)."""
        return {k: v for k, v in read_values(gpr).items() if not k.startswith(".data")}


    def _finite(a: Any) -> bool:
        return bool(np.all(np.isfinite(np.asarray(a))))


    def check_new_data(new_data) -> None:
        """Raise before telling if any new query point or observation is NaN/Inf."""
        X = np.asarray(new_data.query_points)
        Y = np.asarray(new_data.observations)
        bad = ~np.isfinite(X).all(axis=-1) | ~np.isfinite(Y).all(axis=-1)
        if bad.any():
            rows = np.flatnonzero(bad)
            raise ValueError(
                f"Refusing to tell {len(rows)} non-finite row(s) {rows.tolist()}:\n"
                f"  query_points = {X[rows].tolist()}\n  observations = {Y[rows].tolist()}"
            )


    def diagnose(gpr, params_before: dict, dump_path: Optional[str] = None) -> dict:
        """Explain a non-finite GPR posterior Cholesky factor. Call right after the failure."""
        X = gpr.data[0].numpy()
        Y = gpr.data[1].numpy()
        params_after = hyperparameters(gpr)
        n = len(X)

        print("\n=== GPR Cholesky failure diagnosis ===")
        print(f"n = {n}, X finite: {_finite(X)}, Y finite: {_finite(Y)}, "
              f"exact duplicate rows: {n - len(np.unique(X, axis=0))}")
        print(f"{'parameter':<34}{'before fit':>28}{'after fit':>28}")
        for k in params_after:
            b = np.array2string(np.atleast_1d(params_before.get(k)), precision=4, max_line_width=200)
            a = np.array2string(np.atleast_1d(params_after[k]), precision=4, max_line_width=200)
            print(f"{k:<34}{b:>28}{a:>28}")

        nonfinite = [k for k, v in params_after.items() if not _finite(v)]

        # Rebuild K + noise*I entirely on the CPU and factorize it with LAPACK via NumPy.
        with tf.device("/CPU:0"):
            K = gpr.kernel(tf.constant(X)).numpy()
        noise = float(np.asarray(gpr.likelihood.variance.numpy()))
        Kn = K + noise * np.eye(n)
        K_finite = _finite(Kn)
        eig_min = eig_max = np.nan
        np_chol_ok = False
        if K_finite:
            eig = np.linalg.eigvalsh(Kn)
            eig_min, eig_max = float(eig[0]), float(eig[-1])
            try:
                np_chol_ok = _finite(np.linalg.cholesky(Kn))
            except np.linalg.LinAlgError:
                np_chol_ok = False
            # Same matrix, default device (GPU if present), same TF op the posterior uses.
            try:
                tf_chol_ok = _finite(tf.linalg.cholesky(tf.constant(Kn)).numpy())
            except tf.errors.InvalidArgumentError:
                tf_chol_ok = False
        else:
            tf_chol_ok = False

        print(f"K+noise*I finite: {K_finite}; eig min/max: {eig_min:.4g} / {eig_max:.4g}; "
              f"cond: {eig_max / eig_min if K_finite else np.nan:.3g}")
        print(f"Cholesky of that matrix -> NumPy/CPU ok: {np_chol_ok}, "
              f"TF default device ({'GPU' if tf.config.list_logical_devices('GPU') else 'CPU'}) ok: {tf_chol_ok}")

        if not _finite(X):
            verdict = "X: non-finite training inputs are in the dataset"
        elif nonfinite:
            verdict = f"A: hyperparameter fit returned non-finite values: {nonfinite}"
        elif not K_finite:
            verdict = "B: hyperparameters finite but the kernel matrix overflows (extreme values)"
        elif np_chol_ok and not tf_chol_ok:
            verdict = "C: matrix is fine; Cholesky fails on the default device (GPU/cuSOLVER path)"
        elif np_chol_ok and tf_chol_ok:
            verdict = ("C-transient: matrix is fine and the same Cholesky now succeeds; "
                       "the failure was not reproducible (device/nondeterminism)")
        else:
            verdict = f"D: K+noise*I is genuinely not positive definite (min eig {eig_min:.3g})"
        print("VERDICT ->", verdict)

        if dump_path:
            np.savez(dump_path, X=X, Y=Y,
                     **{f"before{k}": np.asarray(v) for k, v in params_before.items()},
                     **{f"after{k}": np.asarray(v) for k, v in params_after.items()})
            print("saved state to", dump_path)
        print("======================================\n")
        return {"verdict": verdict, "nonfinite_params": nonfinite, "eig_min": eig_min,
                "eig_max": eig_max, "params_before": params_before, "params_after": params_after}


    def _cache_ok(model, X_probe) -> bool:
        try:
            with tf.device("/CPU:0"):
                model.update_posterior_cache()
            mean, var = model.predict(X_probe)
            return _finite(mean) and _finite(var)
        except tf.errors.InvalidArgumentError:
            return False


    def safe_tell(ask_tell, new_data, recover: bool = True,
                  dump_path: Optional[str] = "gp_cholesky_failure.npz") -> Optional[dict]:
        """``ask_tell.tell(new_data)`` with diagnosis and recovery. Returns None on a clean tell,
        otherwise the diagnosis report (with report['recovered_with'] set)."""
        check_new_data(new_data)
        model = ask_tell.model          # trieste GaussianProcessRegression
        gpr = model.model               # underlying gpflow GPR
        before = hyperparameters(gpr)
        try:
            ask_tell.tell(new_data)
            return None
        except tf.errors.InvalidArgumentError as err:
            if "Cholesky" not in str(err):
                raise
            report = diagnose(gpr, before, dump_path)
            if not recover:
                raise

            probe = tf.constant(gpr.data[0].numpy()[-5:])
            if not report["nonfinite_params"] and _cache_ok(model, probe):
                report["recovered_with"] = "fitted hyperparameters, cache rebuilt on CPU"
            else:
                multiple_assign(gpr, before)
                if not _cache_ok(model, probe):
                    raise RuntimeError("Could not rebuild a finite posterior; see diagnosis") from err
                report["recovered_with"] = "pre-fit hyperparameters restored, cache rebuilt on CPU"
            print("safe_tell recovered:", report["recovered_with"])
            return report

    return (safe_tell,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Failure at experiment 23:

    The following settings cause a failure at experiment 23
    * 3 analyses
    * Scaled loss: true (100, 8)
    * Remove n: true
    * Large box
    * 50 experiments
    * 500 loops
    * min-max scale inputs: false
    * Z-scale outputs: false
    * Do not train error: fix at 0.1

    Runs as normal:
    ```
    .
    Kernel length scales: [   4.41881805   10.93013191    9.43858157 1846.81900877   11.60929557].
    Kernel variance: 7931.609143676046.
    Likelihood variance: 0.09999999999999999.
    Iteration 0.
    ....
    Kernel length scales: [  4.50390534  11.14614823   9.75769341 175.91581729  12.19047897].
    Kernel variance: 8085.9188311757525.
    Likelihood variance: 0.09999999999999999.
    Iteration 100.
    ....
    Kernel length scales: [  4.49925024  11.33112531   9.70229861 144.37136214  12.27595444].
    Kernel variance: 8086.651747921652.
    Likelihood variance: 0.09999999999999999.
    Iteration 200.
    ....
    Kernel length scales: [  4.2943521   10.98565478   9.85359064 226.98995948  12.13487355].
    Kernel variance: 8087.33720933685.
    Likelihood variance: 0.09999999999999999.
    Iteration 300.
    ....
    Kernel length scales: [  4.1975744   10.50911218   9.96952334 277.98647016  11.95272134].
    Kernel variance: 8088.91071454595.
    Likelihood variance: 0.09999999999999999.
    Iteration 400.
    ...
    ```

    The following error occurs:
    ```
    2026-12-09 01:31:41.100223: W tensorflow/core/kernels/linalg/cholesky_op_gpu.cu.cc:205]
    Cholesky decomposition was not successful for batch 0.
    The input might not be valid. Filling lower-triangular output with NaNs.

    2026-12-09 01:31:43.624207: W tensorflow/core/kernels/linalg/cholesky_op_gpu.cu.cc:205]
    Cholesky decomposition was not successful for batch 0. The input might not be valid.
    Filling lower-triangular output with NaNs.

    2026-12-09 01:31:43.624476: E tensorflow/core/kernels/check_numerics_op.cc:293]
    abnormal_detected_host @0x79825f09ac00 = {1, 0} GPR posterior Cholesky factor is non-finite
    ```

    `safe_tell` then outputs:
    ```
    === GPR Cholesky failure diagnosis ===
    n = 982, X finite: True, Y finite: True, exact duplicate rows: 0
    parameter                                           before fit                   after fit
    .kernel.variance                                   [8090.4459]                 [8092.3078]
    .kernel.lengthscales              [  4.1069  10.4003  10.1477 203.8971  12.0649][4.2678e+00 1.0533e+01 1.0687e+01 3.1547e-07 1.2736e+01]
    .likelihood.variance                                     [0.1]                       [0.1]

    2026-12-09 01:31:43.734923: W tensorflow/core/kernels/linalg/cholesky_op.cc:56]
    Cholesky decomposition was not successful. Eigen::LLT failed with error code 1.
    Filling lower-triangular output with NaNs.

    K+noise*I finite: True; eig min/max: -1456 / 2.332e+06; cond: -1.6e+03
    Cholesky of that matrix -> NumPy/CPU ok: False, TF default device (GPU) ok: False
    VERDICT -> D: K+noise*I is genuinely not positive definite (min eig -1.46e+03)
    saved state to gp_cholesky_failure.npz
    ======================================

    2026-12-09 01:31:43.696093: W tensorflow/core/kernels/linalg/cholesky_op_gpu.cu.cc:205]
    Cholesky decomposition was not successful for batch 0.
    The input might not be valid. Filling lower-triangular output with NaNs

    safe_tell recovered: pre-fit hyperparameters restored, cache rebuilt on CPU
    ```

    The recovery sets the lengthscales to the last known good values for that iteration, then continues. The saved data in `gp_cholesky_failure.npz` is then used in `/workspace/experiments_rand_simann_bo/cholesky_decomp_assess_failures/explore_saved_failed_run.py` to show the reason for the failure and the solution.
    """)
    return


@app.cell
def _(mo):
    num_analyses = mo.ui.number(label="Number of analyses = ", value=5, start=1)

    mo.vstack([num_analyses])
    return (num_analyses,)


@app.cell
def _(num_analyses, ss):
    target_alpha = 0.05
    target_power = 0.9
    delta0 = 0.
    delta1 = 1.
    sigma2 = 9.

    mu = ss.sample_size_means(
        ratio=1,
        variance=sigma2,
        power=target_power,
        alpha=target_alpha,
        delta=delta1
    )

    print(f"We are running an experiment with a trial design with {num_analyses.value} stages, with:\na target alpha of {target_alpha},\na target power of {target_power},\na null hypothesis of {delta0},\nan alternative hypothesis of {delta1},\nand an assumed variance of {sigma2}\n")
    print(f"Single-stage sample size mu = {mu:.2f}")
    return delta0, delta1, mu, sigma2, target_alpha, target_power


@app.cell
def _(mo):
    scaled_loss = mo.ui.switch(label="Scaled loss")
    return (scaled_loss,)


@app.cell
def _(mo, scaled_loss):
    mo.vstack([scaled_loss, mo.md(f"Has value: {scaled_loss.value}")])
    return


@app.cell
def _(mo):
    remove_n_beta = mo.ui.switch(label="Remove n")
    return (remove_n_beta,)


@app.cell
def _(mo, remove_n_beta):
    mo.vstack([remove_n_beta, mo.md(f"Has value: {remove_n_beta.value}")])
    return


@app.cell
def _(fn_min, fp, remove_n_beta, scaled_loss, sim):
    # objective function with expected sample size calculated as ess_alt or ess_null
    # rather than max_ess, which calculates the maximum expected sample size
    if scaled_loss.value:
        def obj_f(
                mu,
                upper_bounds,
                lower_bounds,
                n_patients,
                n_analyses,
                target_power,
                target_alpha,
                null_hypothesis,
                alternative_hypothesis,
                variance,
                min_sample_size,
                max_sample_size):

            trial_sim = sim.group_sequential_designs(
                n_analyses = n_analyses,
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = n_patients, 
                null_hypothesis = null_hypothesis,
                alt_hypothesis = alternative_hypothesis,
                variance = variance
            )

            alpha_prime = trial_sim[0]
            beta_prime = 1-trial_sim[1]
            ess = trial_sim[3] # ess_null is at [2] and ess_alt is at [3]

            if remove_n_beta.value:
                penalty = fp.tub_no_beta(
                    alpha = target_alpha,
                    alpha_prime = alpha_prime,
                    min_sample_size=min_sample_size,
                    max_sample_size=max_sample_size,
                    max_ess=ess,
                    alpha_factor=100,
                    max_ess_factor=8
                )
            else:
                penalty = fp.tub(
                    power = target_power,
                    alpha = target_alpha,
                    alpha_prime = alpha_prime,
                    beta_prime = beta_prime,
                    min_sample_size=min_sample_size,
                    max_sample_size=max_sample_size,
                    max_ess=ess,
                    alpha_factor=100,
                    beta_factor=100,
                    max_ess_factor=8
                )

            return (
                alpha_prime,
                1-beta_prime,
                ess,
                penalty
            )
    else:
        def obj_f(
                mu,
                upper_bounds,
                lower_bounds,
                n_patients,
                n_analyses,
                target_power,
                target_alpha,
                null_hypothesis,
                alternative_hypothesis,
                variance):

            trial_sim = sim.group_sequential_designs(
                n_analyses = n_analyses,
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = n_patients, 
                null_hypothesis = null_hypothesis,
                alt_hypothesis = alternative_hypothesis,
                variance = variance
            )

            alpha_prime = trial_sim[0]
            beta_prime = 1-trial_sim[1]
            ess = trial_sim[3] # ess_null is at [2] and ess_alt is at [3]

            if remove_n_beta.value:
                penalty = fp.smooth_pen_no_beta(
                    mu = mu,
                    alpha = target_alpha,
                    alpha_prime = alpha_prime
                )
            else:
                penalty = fp.smooth_penalty(
                    mu = mu,
                    power = target_power,
                    alpha = target_alpha,
                    alpha_prime = alpha_prime,
                    beta_prime = beta_prime
                )

            f_val = fn_min.function_to_minimize(max_ess_val = ess/mu, penalty = penalty)

            return (
                alpha_prime,
                1-beta_prime,
                ess,
                f_val
            )
    return (obj_f,)


@app.cell
def _(
    bd,
    delta0,
    delta1,
    fmt_bd,
    mu,
    np,
    num_analyses,
    obj_f,
    scaled_loss,
    sigma2,
    ss,
    target_alpha,
    target_power,
):
    tri = bd.calculate_triangular_boundaries(
        n_analyses = num_analyses.value,
        alpha = target_alpha,
        delta = delta1
    )

    tri_n_patients = ss.find_sample_size(
        power_target = target_power,
        n_analyses = num_analyses.value,
        upper_bounds = tri[0],
        lower_bounds = tri[1],
        null_hypothesis = delta0,
        alt_hypothesis = delta1,
        variance = sigma2
    )[0]

    if scaled_loss.value:
        tri_alpha, tri_power, tri_ess, tri_obj = obj_f(
            mu = mu,
            upper_bounds = tri[0],
            lower_bounds = tri[1],
            n_analyses = num_analyses.value,
            n_patients = tri_n_patients,
            target_power = target_power,
            target_alpha = target_alpha,
            null_hypothesis = delta0,
            alternative_hypothesis = delta1,
            variance = sigma2,
            min_sample_size=20,
            max_sample_size=160
        )
    else:
        tri_alpha, tri_power, tri_ess, tri_obj = obj_f(
            mu = mu,
            upper_bounds = tri[0],
            lower_bounds = tri[1],
            n_analyses = num_analyses.value,
            n_patients = tri_n_patients,
            target_power = target_power,
            target_alpha = target_alpha,
            null_hypothesis = delta0,
            alternative_hypothesis = delta1,
            variance = sigma2
        )

    tri_params = fmt_bd.boundaries_to_reverse(
        upper_bounds = tri[0],
        lower_bounds = tri[1]
    )

    c0 = tri_params[0]

    print(f"Original trriangular params: {np.round(np.concatenate((tri[0], tri[1])), 4)}")
    print(f"Reparameterized triangular params: {np.round(tri_params, 4)}")
    print(f"Meeting point c0 = {c0:.4f}\n")
    print(f"Triangular benchmark objective: {tri_obj:.4f}")
    print(f"Triangular alpha: {tri_alpha:.4f}")
    print(f"Triangular delta alpha: {abs(0.05-tri_alpha):.4f}")
    print(f"Triangular power: {tri_power:.4f}")
    print(f"Triangular delta beta: {abs(0.9-tri_power):.4f}")
    print(f"Triangular sample size: {tri_n_patients:.1f}")
    print(f"Triangular max ESS: {tri_ess:.1f}")
    return c0, tri_params


@app.cell
def _(c0, mo, np, num_analyses, remove_n_beta, tri_params):
    search_space_boxes = ['large_box', 'large_box_5_stages', 'small_box', 'triang_box']

    # create a single dropdown
    space_dropdown = mo.ui.dropdown(
        options=search_space_boxes,
        value="large_box",
        label="Choose search space:"
    )

    lower_spaces = {}
    upper_spaces = {}

    for key in search_space_boxes:
        if key == "triang_box":
            lower_spaces[key] = np.array([max(0, p - 0.4) for p in tri_params] + [20])
            upper_spaces[key] = np.array([p + 0.4 for p in tri_params] + [160])
            continue

        n = num_analyses.value * 2
        lower = np.zeros(n)
        upper = np.ones(n)

        if key == "large_box":
            upper = upper * 4
            lower[0] = c0 - 3.0
            upper[0] = c0 + 3.0
        elif key == "large_box_5_stages":
            upper = upper * 2
            lower[0] = c0 - 2.0
            upper[0] = c0 + 2.0
            # accounts for the last stage before 
            # meeting point needs to be a larger 
            # value to get to $c$ in some cases
            upper[2] = 4
        elif key == "small_box":
            lower[0] = c0 - 1.0
            upper[0] = c0 + 1.0
            upper[2] = 4.0

        if key == "large_box":
            lower[-1] = 20
            upper[-1] = 160
        elif key == "large_box_5_stages":
            lower[-1] = 20
            upper[-1] = 60

        if remove_n_beta.value:
            #lower[1:n-1] = lower[1:n-1] + 1e-3
            lower_spaces[key] = lower[0:n-1]
            upper_spaces[key] = upper[0:n-1]
        else:
            lower_spaces[key] = lower
            upper_spaces[key] = upper
    return lower_spaces, space_dropdown, upper_spaces


@app.cell
def _(lower_spaces, mo, np, space_dropdown, upper_spaces):
    # get active arrays based on the dropdown current value
    current_lower = lower_spaces[space_dropdown.value]
    current_upper = upper_spaces[space_dropdown.value]

    mo.vstack(
        [
            space_dropdown, 
            mo.md(f"**Lower value:** {np.round(current_lower, decimals=3)}"),
            mo.md(f"**Upper value:** {np.round(current_upper, decimals=3)}")
        ]
    )
    return current_lower, current_upper


@app.cell
def _():
    n_experiments = 50
    n_loops = 500
    return n_experiments, n_loops


@app.cell
def _(n_loops):
    # generate labels for data frame
    # if we have experiments <1000, then we need 3 spaces 
    # to fill. this is the length of the string and then
    # we raise 10 to this number to obtain the labels
    space_needed_for_label = len(str(n_loops))
    label_range = 10**(space_needed_for_label)
    return (label_range,)


@app.cell
def _(num_analyses):
    # create the data container that will collect all the values of interest
    # we will use an empty dictionary for memory efficiency and the convert

    # dynamic labels for the bounds
    upper_labels = [f"upper{i+1}" for i in range(num_analyses.value)]
    lower_labels = [f"lower{i+1}" for i in range(num_analyses.value - 1)]

    # labels will be used again in the experiment loop
    labels = upper_labels + lower_labels

    ordered_keys = ["index"] + labels + [
        "alpha", "power", "sample_size", "max_ess", 
        "obj_func", "execute_time", "seed"
    ]

    bayes_opt_results = {key: [] for key in ordered_keys}
    return bayes_opt_results, labels


@app.cell
def _(np):
    rng = np.random.default_rng(seed = 437591)
    return (rng,)


@app.cell
def _(bayes_opt_results, n_experiments, n_loops, np, rng):
    # create a list of seeds to use
    seed_list = [] # for filling the dictionary
    short_seed_list = [] # for using in the loop

    for _ in range(n_experiments):
        # get entropy for the random number generator seed
        seed = int(np.round(rng.uniform(0, 2**32 - 1)))

        # check that we are not repeating seeds
        if seed in short_seed_list:
            seed = int(np.round(rng.uniform(0, 2**32 - 1)))

        short_seed_list.append(seed)

        # create a long seed set to collect into the data.frame
        seeds = np.repeat(seed, n_loops)
        seed_list += seeds.tolist()

    bayes_opt_results["seed"] = seed_list
    return (short_seed_list,)


@app.cell
def _(bayes_opt_results, label_range, n_experiments, n_loops):
    # generate the indices using the pattern described above
    index_list = [
        i 
        for start in range(label_range, (n_experiments+1)*label_range, label_range)
        for i in range(start + 1, start + (n_loops+1))
    ]

    bayes_opt_results["index"] = index_list
    return


@app.cell
def _(mo):
    scale_input = mo.ui.switch(label="Min-max scale inputs")
    return (scale_input,)


@app.cell
def _(mo, scale_input):
    mo.vstack([scale_input, mo.md(f"Has value: {scale_input.value}")])
    return


@app.cell
def _(mo):
    scale_output = mo.ui.switch(label="Z-scale outputs")
    return (scale_output,)


@app.cell
def _(mo, scale_output):
    mo.vstack([scale_output, mo.md(f"Has value: {scale_output.value}")])
    return


@app.cell
def _(mo):
    num_haltons = mo.ui.number(label="Number of Halton points = ", value=500, start=100, stop=500, step=100)

    mo.vstack([num_haltons])
    return (num_haltons,)


@app.cell
def _(mo):
    do_not_train_error = mo.ui.switch(label="Do not train error")
    return (do_not_train_error,)


@app.cell
def _(do_not_train_error, mo):
    mo.vstack([do_not_train_error, mo.md(f"Has value: {do_not_train_error.value}")])
    return


@app.cell
def _(do_not_train_error, mo):
    if do_not_train_error.value:
        radio = mo.ui.radio(
            options={
                "1e-1": 1e-1,
                "1e-2": 1e-2,
                "1e-3": 1e-3,
                "1e-4": 1e-4,
                "1e-5": 1e-5,
            },
            value="1e-3",
            label="Likelihood variance",
        )
        radio
    else:
        radio = mo.ui.radio(
            options={"1": 1},
            label="Initial value for likelihood variance",
        )
    radio
    return (radio,)


@app.cell
def _(Box, current_lower, current_upper, scale_input):
    if scale_input.value:
        # ensure all dimensions are [0,1] with min-max scaling
        # defaults to min and max are set as current upper and lower
        def min_max_scale(x, min, max):
            """Transform values to [0, 1]."""
            return (x - min) / (max - min)

        # defaults to min and max are set as current upper and lower
        def min_max_unscale(x_scaled, min, max):
            """Transform normalized [0, 1] values back."""
            return x_scaled * (max - min) + min

        # because we are min-max scaling, search space will be [0,1]^D
        search_space = Box(
            lower = [0.0] * len(current_lower), 
            upper = [1.0] * len(current_upper)
        )

        print(search_space.lower)
        print(search_space.upper)
    else:
        search_space = Box(
            lower = current_lower,
            upper = current_upper
        )

        print(search_space.lower)
        print(search_space.upper)
    return min_max_unscale, search_space


@app.cell
def _(np, scale_output):
    if scale_output.value:
        def z_score_scale(x, mu, sigma, axis = 0):
            """Standardize input array using Z-score scale: (x - mu) / sigma."""
            return (x - mu) / sigma

        def z_score_unscale(x_scaled, mu, sigma, axis = 0):
            """Restore scaled data back to original space: (x_scaled * sigma) + mu."""
            return (x_scaled * np.expand_dims(sigma, axis=axis)) + np.expand_dims(mu, axis=axis)
    return (z_score_scale,)


@app.cell
def _(
    GaussianProcessRegression,
    bayes_opt_results,
    current_lower,
    current_upper,
    delta0,
    delta1,
    do_not_train_error,
    fmt_bd,
    gc,
    gpflow,
    labels,
    min_max_unscale,
    mu,
    n_experiments,
    n_loops,
    np,
    num_analyses,
    num_haltons,
    obj_f,
    radio,
    remove_n_beta,
    safe_tell,
    scale_input,
    scale_output,
    scaled_loss,
    search_space,
    short_seed_list,
    sigma2,
    ss,
    target_alpha,
    target_power,
    tf,
    time,
    trieste,
    z_score_scale,
):
    for i in range(n_experiments):

        np.random.seed(short_seed_list[i])
        tf.random.set_seed(short_seed_list[i])

        ########################
        # Halton initialisation #
        ########################
        initial_x = search_space.sample_halton(num_haltons.value, seed = short_seed_list[i])

        # search space is [0,1]^D, thus, need to unscale prior to getting y
        # values for the initial GP fit
        if scale_input.value:
            initial_x_unscaled = min_max_unscale(
                x_scaled = initial_x,
                min = current_lower,
                max = current_upper
            )

            initial_points = initial_x_unscaled
        else:
            initial_points = np.array(initial_x, dtype=np.float64)

        initial_y = []

        # for each point
        for point in initial_points:

            if remove_n_beta.value:
                bounds = point
            else:
                bounds = point[:-1]

            bounds = fmt_bd.reverse_to_boundaries(params = bounds, K = num_analyses.value)

            if remove_n_beta.value:
                sample_size = ss.find_sample_size(
                    power_target = target_power,
                    n_analyses = num_analyses.value,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    null_hypothesis = delta0,
                    alt_hypothesis = delta1,
                    variance = sigma2
                )[0]
            else:
                sample_size = point[(num_analyses.value*2)-1]

            if scaled_loss.value:
                _, _, _, initial_y_new = obj_f(
                    mu = mu,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    n_analyses = num_analyses.value,
                    n_patients = sample_size,
                    target_power = target_power,
                    target_alpha = target_alpha,
                    null_hypothesis = delta0,
                    alternative_hypothesis = delta1,
                    variance = sigma2,
                    min_sample_size=20,#search_space.lower[(2 * num_analyses.value) - 1],
                    max_sample_size=160#search_space.upper[(2 * num_analyses.value) - 1]
                )
            else:
                _, _, _, initial_y_new = obj_f(
                    mu = mu,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    n_analyses = num_analyses.value,
                    n_patients = sample_size,
                    target_power = target_power,
                    target_alpha = target_alpha,
                    null_hypothesis = delta0,
                    alternative_hypothesis = delta1,
                    variance = sigma2
                )

            initial_y.append(initial_y_new)

        # turn y into [N,1] column vector
        initial_y_formatted = np.array(initial_y).reshape(-1, 1)

        # scale y as well
        if scale_output.value:
            y_mu = np.mean(initial_y_formatted)
            y_sigma = np.std(initial_y_formatted)
            initial_y_formatted = z_score_scale(
                initial_y_formatted,
                mu = y_mu,
                sigma = y_sigma
            )

        initial_data = trieste.data.Dataset(
            query_points = initial_x,
            observations = tf.convert_to_tensor(initial_y_formatted, dtype=tf.float64)
        )

        #######################
        # GP regression model #
        #######################
        if scale_input.value:
            # min-max scaled space, all dimensions are [0, 1].
            initial_lengthscales = [1.0] * len(current_lower)
        else:
            # Calculate the span of each dimension (upper - lower)
            ranges = [u - l for u, l in zip(current_upper, current_lower)]

            # Initialize ARD lengthscales to 20% of each dimension's range
            # for large 3-stage box, e.g., 
            # [1.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 28.0]
            initial_lengthscales = [r * 0.2 for r in ranges]

        kernel = gpflow.kernels.Matern52(
            lengthscales = initial_lengthscales
        )

        # these priors regularize the lengthscale to have ~99% of its probability
        # distribution between +/- exp(3*scale)
        # it sets the same prior on all lengthscales; if a different prior is 
        # needed for different dimensions, can do:
        # loc = gpflow.utilities.to_default_float([0.0, 1.0, -0.5])
        # scale = gpflow.utilities.to_default_float([1.0, 2.0, 0.5])
        # kernel.lengthscales.prior = tfp.distributions.LogNormal(
        #     loc=loc,
        #     scale=scale,
        # )
        # kernel.lengthscales.prior = tfp.distributions.LogNormal(
        #     gpflow.utilities.to_default_float(0), gpflow.utilities.to_default_float(2)
        # )
        # kernel.variance.prior = tfp.distributions.LogNormal(
        #     gpflow.utilities.to_default_float(0), gpflow.utilities.to_default_float(3)
        # )

        # consider decreasing for K=3?
        likelihood = gpflow.likelihoods.Gaussian(variance = radio.value)

        if do_not_train_error.value:
            gpflow.set_trainable(likelihood, False)

        gpr = gpflow.models.GPR(
            data      = (initial_x, initial_y_formatted),
            kernel    = kernel,
            likelihood = likelihood
        )

        ###################
        # Bayes opt model #
        ###################
        bayes_opt_model = GaussianProcessRegression(gpr)

        # from the source code for trieste.acquisition.optimizer:
        # NUM_SAMPLES_MIN = 5000
        # NUM_SAMPLES_DIM = 1000
        # NUM_RUNS_DIM = 10
        # using the Trieste recommendation from their documentation,
        # num_initial_samples = max(NUM_SAMPLES_MIN, NUM_SAMPLES_DIM * D)
        # where D is the dimensions (K=3 -> D=6; K=5 -> D=10)
        # num_optimization_runs = NUM_RUNS_DIM * D (10 * D)
        ask_tell = trieste.ask_tell_optimization.AskTellOptimizer(
            search_space     = search_space,
            datasets         = initial_data,
            models           = bayes_opt_model,
            acquisition_rule = trieste.acquisition.rule.EfficientGlobalOptimization(
                optimizer = trieste.acquisition.optimizer.generate_continuous_optimizer(
                #    num_initial_samples=10000,  # see above for reason
                #    num_optimization_runs=500,  # see above for reason
                    num_recovery_runs=500        # left at default
                )
            )
        )

        ############################
        # Start the bayes opt loop #
        ############################
        start_time = time.time()

        # there are n_loops number of reverse_bounds to iterate through
        for j in range(n_loops):
            x_new = ask_tell.ask()
            x_new_np = x_new.numpy() 

            # print("new point:", x_new.numpy())
            # print(ask_tell.to_result().try_get_final_dataset().query_points)
            # print("cond#:", np.linalg.cond(kernel(ask_tell.to_result().try_get_final_dataset().query_points)))
            # X = ask_tell.to_result().try_get_final_dataset().query_points.numpy()
            # d = np.linalg.norm(X - x_new.numpy(), axis=1)
            # print("dist:", d.min())

            if remove_n_beta.value and not scale_input.value:
                x_new_bounds = x_new_np

                bounds = fmt_bd.reverse_to_boundaries(params = x_new_bounds, K = num_analyses.value)
                bounds_list = np.concatenate( (bounds[0], bounds[1][0:num_analyses.value-1]) )

                x_new_sample_size = ss.find_sample_size(
                    power_target = target_power,
                    n_analyses = num_analyses.value,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    null_hypothesis = delta0,
                    alt_hypothesis = delta1,
                    variance = sigma2
                )[0]
            elif remove_n_beta.value and scale_input.value:
                x_new_bounds = min_max_unscale(
                    x_scaled = x_new_np, 
                    min = current_lower,
                    max = current_upper
                )

                bounds = fmt_bd.reverse_to_boundaries(params = x_new_bounds, K = num_analyses.value)
                bounds_list = np.concatenate( (bounds[0], bounds[1][0:num_analyses.value-1]) )

                x_new_sample_size = ss.find_sample_size(
                    power_target = target_power,
                    n_analyses = num_analyses.value,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    null_hypothesis = delta0,
                    alt_hypothesis = delta1,
                    variance = sigma2
                )[0]
            elif scale_input.value and not remove_n_beta.value:
                x_new_unscaled = min_max_unscale(
                    x_scaled = x_new_np, 
                    min = current_lower,
                    max = current_upper
                )
                x_new_sample_size = x_new_unscaled[0][(num_analyses.value*2)-1]
                x_new_bounds = x_new_unscaled[0][:-1]

                bounds = fmt_bd.reverse_to_boundaries(params = x_new_bounds, K = num_analyses.value)
                bounds_list = np.concatenate( (bounds[0], bounds[1][0:num_analyses.value-1]) )
            else:          
                x_new_sample_size = x_new_np[0][(num_analyses.value*2)-1]
                x_new_bounds = x_new_np[0][:-1]

                bounds = fmt_bd.reverse_to_boundaries(params = x_new_bounds, K = num_analyses.value)
                bounds_list = np.concatenate( (bounds[0], bounds[1][0:num_analyses.value-1]) )

            if scaled_loss.value:
                alpha, power, max_ess, y_new = obj_f(
                    mu = mu,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    n_analyses = num_analyses.value,
                    n_patients = x_new_sample_size,
                    target_power = target_power,
                    target_alpha = target_alpha,
                    null_hypothesis = delta0,
                    alternative_hypothesis = delta1,
                    variance = sigma2,
                    min_sample_size=20,#search_space.lower[(2 * num_analyses.value) - 1].numpy(),
                    max_sample_size=160#search_space.upper[(2 * num_analyses.value) - 1].numpy()
                )
            else:
                alpha, power, max_ess, y_new = obj_f(
                    mu = mu,
                    upper_bounds = bounds[0],
                    lower_bounds = bounds[1],
                    n_analyses = num_analyses.value,
                    n_patients = x_new_sample_size,
                    target_power = target_power,
                    target_alpha = target_alpha,
                    null_hypothesis = delta0,
                    alternative_hypothesis = delta1,
                    variance = sigma2
                )

            # collect the boundaries using the labels
            for _i in range(len(bounds_list)):
                bayes_opt_results[labels[_i]].append(bounds_list[_i])

            # collect the rest of the value of interest
            bayes_opt_results["alpha"].append(alpha)
            bayes_opt_results["power"].append(power)
            bayes_opt_results["sample_size"].append(x_new_sample_size)
            bayes_opt_results["max_ess"].append(max_ess)
            bayes_opt_results["obj_func"].append(y_new)

            if scale_output.value:
                y_new_scaled = z_score_scale(
                    y_new,
                    mu = y_mu,
                    sigma = y_sigma
                )

                # replaced with safe_tell
                safe_tell(ask_tell, trieste.data.Dataset(
                    query_points=x_new,
                    observations=tf.convert_to_tensor([[y_new_scaled]], dtype=tf.float64),
                ))
            else:
                # replaced with safe_tell
                safe_tell(ask_tell, trieste.data.Dataset(
                    query_points=x_new,
                    observations=tf.convert_to_tensor([[y_new]], dtype=tf.float64),
                ))

            if j % 25 == 0:
                print(".", end="")

            if j % 100 == 0:
                print(" ")
                print(f"Kernel length scales: {gpr.kernel.lengthscales.numpy()}.")
                print(f"Kernel variance: {gpr.kernel.variance.numpy()}.")
                print(f"Likelihood variance: {gpr.likelihood.variance.numpy()}.")
                print(f"Iteration {j}.")

        stop_time = time.time()
        execute_time = stop_time - start_time

        bayes_opt_results["execute_time"].extend([execute_time] * n_loops)

        if i % 1 == 0:
            print("\n============================")
            print(f"= Completed experiment {i+1}. =")
            print("============================")

        del ask_tell
        del bayes_opt_model
        del gpr
        del kernel

        # see https://www.tensorflow.org/api_docs/python/tf/keras/backend/clear_session
        tf.keras.backend.clear_session()
        gc.collect()
    return


if __name__ == "__main__":
    app.run()
