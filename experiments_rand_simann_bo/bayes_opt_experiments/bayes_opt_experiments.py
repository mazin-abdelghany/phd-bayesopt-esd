import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Imports
    """)
    return


@app.cell
def _():
    import time
    import gc
    import scipy.stats as stats
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import tensorflow_probability as tfp

    return gc, np, pd, tf, tfp, time


@app.cell
def _():
    import gpflow
    import trieste
    from trieste.space import Box
    from trieste.models.gpflow.models import GaussianProcessRegression
    from trieste.models.optimizer import Optimizer

    return Box, GaussianProcessRegression, Optimizer, gpflow, trieste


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Trial Design Settings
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reverse parameterisation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    BO vector: $\{c, \Delta u_3, \Delta \ell_3, \Delta u_2, \Delta \ell_2\}$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Objective function
    """)
    return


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
def _(fn_min, fp, remove_n_beta, scaled_loss, sim, ss):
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

            max_ess = ss.max_ess(
                n_analyses = n_analyses,
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = n_patients,
                null_hypothesis = null_hypothesis,
                variance = variance
            )

            alpha_prime = trial_sim[0]
            beta_prime = 1-trial_sim[1]

            if remove_n_beta.value:
                penalty = fp.tub_paraboloid_no_beta(
                    alpha = target_alpha,
                    alpha_prime = alpha_prime,
                    min_sample_size=min_sample_size,
                    max_sample_size=max_sample_size,
                    max_ess=max_ess,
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
                    max_ess=max_ess,
                    alpha_factor=100,
                    beta_factor=100,
                    max_ess_factor=8
                )

            return (
                alpha_prime,
                1-beta_prime,
                max_ess,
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

            max_ess = ss.max_ess(
                n_analyses = n_analyses,
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = n_patients,
                null_hypothesis = null_hypothesis,
                variance = variance
            )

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

            f_val = fn_min.function_to_minimize(max_ess_val = max_ess/mu, penalty = penalty)

            return (
                alpha_prime,
                1-beta_prime,
                max_ess,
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
        tri_alpha, tri_power, tri_max_ess, tri_obj = obj_f(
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
        tri_alpha, tri_power, tri_max_ess, tri_obj = obj_f(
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
    print(f"Triangular max ESS: {tri_max_ess:.1f}")
    return c0, tri_params


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Quantities to follow

    Our design goals are $\alpha=$ {target_alpha} and $\beta=$ {1-target_power}. We will assess:

    - The boundary values and corresponding $\alpha'$, $\beta'$, $n$, and maximum expected sample size for the optimal design.
    - Feasibility: proportion of designs where
    \[
        \alpha' \le \alpha + \epsilon_1 \qquad (1-\beta') \ge (1-\beta) - \epsilon_1
    \]
    - Strict feasibility: proportion of designs where
    \[
        \alpha-\epsilon_2 \le \alpha' \le \alpha + \epsilon_2 \qquad (1-\beta)-\epsilon_2 \le (1-\beta') \le (1-\beta) + \epsilon_2
    \]
    - Does the best overall design $D^\star$ have a maximum expected sample size that is smaller than the triangular design?
    - Does the best overall design $D^\star$ have $\alpha'$ that is closer to the target than the triangular design?
    - The best overall $\mathcal{L}(\cdot)$ value obtained and its associated index (i.e., loop number at which the optimum was reached).
    - Is the best overall $\mathcal{L}(\cdot)$ better than the triangular design?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data structure

    For each iteration, the following will be collected:
    - Execution time
    - Index of iteration
    - The bounds (total 5 for $K=3$)
    - $\alpha'$
    - 1-$\beta'$
    - Sample size per stage
    - Maximum expected sample size
    - Objective function value

    Each experiment will be run for 500 loops. For the first experiment, the index will start at 1001 and end at 1500. The next experiment index will start at 2001 and end at 2500. Thus, the thousands place will correspond to the expirment number and the hundreds place and lower will correspond to the loop index.

    Below is a table that indicates what the data structure will look like.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | index | upper1 | upper2 | upper3 | lower1 | lower2 | alpha | power | sample_size | max_ess | obj_func | execute_time |
    |-------|--------|--------|--------|--------|--------|-------|-------|-------------|---------|----------|--------------|
    | 1001  |        |        |        |        |        |       |       |             |         |          |              |
    | ...   |        |        |        |        |        |       |       |             |         |          |              |
    | 1500  |        |        |        |        |        |       |       |             |         |          |              |
    | 2001  |        |        |        |        |        |       |       |             |         |          |              |
    | ...   |        |        |        |        |        |       |       |             |         |          |              |
    | 2500  |        |        |        |        |        |       |       |             |         |          |              |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Experimental setup

    Because both $\alpha$ and $\beta$ are affected by the boundary selection and the per group sample size, $n$, the boundaries and the sample size will be included in the random search.

    ## Pseudocode:
    - Create a seed list of 50 unique seeds and save it.
    - For the number of seeds in the list:
        - Set the seed
        - Generate the vector of 500 x 6: [bounds, n]
        - For each item in the vector:
              - Reverse the boundaries
              - Calculate the values of interest (above)
              - Add the values as a row of the data

    Once the experiments are completed, summary statistics of each run and the for all of the runs can be calculated and presented.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Search space
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The sample size search space maximum was selected to be approximate the same size as the single stage sample size $\mu\approx 155$. The triangular design (considered near-optimal) has a staged sample size for $1-\beta=0.9$ of 65. The lower bound was selected as a floor for the number of patients that would not be too low to get near this power.
    """)
    return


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data collection setup
    """)
    return


@app.cell
def _():
    n_experiments = 25
    n_loops = 1000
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Experiment initiation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Old initialisation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    poc = bd.calculate_pocock_boundaries(
        n_analyses=num_analyses.value, alpha=0.05
    )

    poc_n = ss.find_sample_size(
        power_target = target_power,
        n_analyses = num_analyses.value,
        upper_bounds = poc[0],
        lower_bounds = poc[1],
        null_hypothesis = delta0,
        alt_hypothesis = delta1,
        variance = sigma2
    )[0]

    poc_rev_bounds = fmt_bd.boundaries_to_reverse(poc[0], poc[1])

    poc_params = np.concatenate((poc_rev_bounds, [poc_n]))
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    obf = bd.calculate_of_boundaries(
        n_analyses=num_analyses.value, alpha=0.05
    )

    obf_n = ss.find_sample_size(
        power_target = target_power,
        n_analyses = num_analyses.value,
        upper_bounds = obf[0],
        lower_bounds = obf[1],
        null_hypothesis = delta0,
        alt_hypothesis = delta1,
        variance = sigma2
    )[0]

    obf_rev_bounds = fmt_bd.boundaries_to_reverse(obf[0], obf[1])

    obf_params = np.concatenate((obf_rev_bounds, [obf_n]))
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    _,_,_,poc_obj_f = obj_f(
        mu = mu,
        upper_bounds = poc[0],
        lower_bounds = poc[1],
        n_analyses = num_analyses.value,
        n_patients = poc_n,
        target_power = target_power,
        target_alpha = target_alpha,
        null_hypothesis = delta0,
        alternative_hypothesis = delta1,
        variance = sigma2
    )

    _,_,_,obf_obj_f = obj_f(
        mu = mu,
        upper_bounds = obf[0],
        lower_bounds = obf[1],
        n_analyses = num_analyses.value,
        n_patients = obf_n,
        target_power = target_power,
        target_alpha = target_alpha,
        null_hypothesis = delta0,
        alternative_hypothesis = delta1,
        variance = sigma2
    )
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    design_matrix = np.concatenate(
        (np.atleast_2d(standardize(poc_params)), np.atleast_2d(standardize(obf_params)))
    )

    output_vals = np.concatenate((np.atleast_2d(poc_obj_f), np.atleast_2d(obf_obj_f)))
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    print(f"Initial dataset:\n{design_matrix}\n")
    print(f"Initial f(x):\n{output_vals/200}")
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bayesian optimisation loop
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ============
    ## Bayes opt setup
    """)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## End Bayes opt setup
    ## ============
    """)
    return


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
    do_not_train_error,
    n_experiments,
    n_loops,
    num_analyses,
    num_haltons,
    radio,
    remove_n_beta,
    scale_input,
    scale_output,
    scaled_loss,
):
    # The one place the results file names are built. The main results file is
    # results_dir + results_stem + ".csv"; the GP diagnostics file adds "_gp_model".
    results_dir = "/workspace/experiments_rand_simann_bo/bayes_opt_experiments/"

    results_stem = str(num_analyses.value) + "-stage"

    if scaled_loss.value:
        results_stem += "_scaled_loss"
    else:
        results_stem += "_smooth_loss"

    results_stem += "_" + str(n_experiments) + "x" + str(n_loops + num_haltons.value)

    if do_not_train_error.value:
        results_stem += "_" + str(radio.value)

    results_stem += "_" + str(num_haltons.value) + "haltons"

    if scale_input.value:
        results_stem += "_x_min_max"
    if scale_output.value:
        results_stem += "_y_z_scaled"

    # change based on objective function
    results_stem += "_tub_100_8"

    if remove_n_beta.value:
        results_stem += "_no_n"
    return results_dir, results_stem


@app.cell
def _(results_stem):
    results_stem
    return


@app.cell
def _():
    import csv
    import os

    # ---- limits for the GP hyperparameter fit (L-BFGS-B) ----
    floor_frac = 0.01        # lower limit on each lengthscale, as a fraction of its input's range; 0 = none
    floor_method = "bounds"  # "bounds": L-BFGS-B box bounds; "transform": Softplus shifted up by the limit
    noise_floor = 0.0        # lower limit on the likelihood variance when it is trained, e.g. 1e-4;
                             # 0 = none (GPflow's own minimum of 1e-6 still applies)
    return csv, floor_frac, floor_method, noise_floor, os


@app.cell
def _(csv, os, results_dir, results_stem):
    # ---- per-iteration GP diagnostics: one row per BO iteration, same index as bayes_opt_results ----
    # same name and folder as the main results file (built in the naming cell), plus "_gp_model"
    gp_path = results_dir + results_stem + "_gp_model.csv"
    os.makedirs(os.path.dirname(gp_path), exist_ok=True)
    print(f"GP diagnostics -> {gp_path}")

    def append_model_row(row):
        """Append one row to the diagnostics CSV; the first row's keys become the header.
        Written row by row, so everything up to a crash is kept."""
        new_file = not os.path.exists(gp_path)
        with open(gp_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    # # only needed for some of the commented-out diagnostics columns in the loop
    # import resource
    # from trieste.models.utils import get_last_optimization_result
    return append_model_row, gp_path


@app.cell
def _(
    GaussianProcessRegression,
    Optimizer,
    append_model_row,
    bayes_opt_results,
    current_lower,
    current_upper,
    delta0,
    delta1,
    do_not_train_error,
    floor_frac,
    floor_method,
    fmt_bd,
    gc,
    gp_path,
    gpflow,
    label_range,
    labels,
    min_max_unscale,
    mu,
    n_experiments,
    n_loops,
    noise_floor,
    np,
    num_analyses,
    num_haltons,
    obj_f,
    os,
    radio,
    remove_n_beta,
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
    tfp,
    time,
    trieste,
    z_score_scale,
):
    # start a fresh GP diagnostics file every time the experiments run, so a re-run of this cell
    # never appends to the rows of an earlier run
    if os.path.exists(gp_path):
        os.remove(gp_path)
    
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
    
        # ranges of the GP's inputs ([0, 1] each when min-max scaled) and the lengthscale limits
        if scale_input.value:
            gp_ranges = np.ones(len(current_lower))
        else:
            gp_ranges = np.asarray(current_upper, dtype=np.float64) - np.asarray(current_lower, dtype=np.float64)
        lengthscale_floor = floor_frac * gp_ranges

        if floor_frac > 0 and floor_method == "transform":
            # alternative to the bounds: Softplus shifted up by the limit (changes the parameterisation)
            kernel.lengthscales = gpflow.Parameter(
                initial_lengthscales,
                transform=tfp.bijectors.Chain([
                    tfp.bijectors.Shift(tf.constant(lengthscale_floor, dtype=tf.float64)),
                    tfp.bijectors.Softplus(),
                ]),
                dtype=tf.float64,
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
    
        minimize_args = {}  # extra keyword arguments for scipy.optimize.minimize (L-BFGS-B)
        if floor_method not in ("bounds", "transform"):
            raise ValueError(f"floor_method must be 'bounds' or 'transform', not {floor_method!r}")
        if noise_floor > 0 and noise_floor <= gpr.likelihood.variance_lower_bound:
            raise ValueError(f"noise_floor must be above GPflow's own minimum "
                             f"({gpr.likelihood.variance_lower_bound}), or 0 for none")

        bound_lengthscales = floor_frac > 0 and floor_method == "bounds"
        bound_noise = noise_floor > 0  # only matters when the likelihood variance is trainable
        if bound_lengthscales or bound_noise:
            # SciPy optimises one flat vector: GPflow's raw (unconstrained) variables, concatenated in
            # the order of gpr.trainable_variables, here [5 lengthscales, kernel variance] (plus the
            # noise if it is trained). It needs one (lower, upper) pair per element, in that order.
            # A lengthscale is stored as raw value u with lengthscale = softplus(u), so the limit
            # "lengthscale >= 0.04" becomes "u >= softplus^-1(0.04) = -3.199" in SciPy's coordinates.
            # The noise is stored as softplus(u) + 1e-6, and its own bijector.inverse handles that.
            ls_param = gpr.kernel.lengthscales
            noise_param = gpr.likelihood.variance
            bounds = []
            for v in gpr.trainable_variables:
                if bound_lengthscales and v is ls_param.unconstrained_variable:
                    lower_u = ls_param.bijector.inverse(tf.constant(lengthscale_floor, dtype=tf.float64)).numpy()
                    bounds += [(float(b), None) for b in np.atleast_1d(lower_u)]
                elif bound_noise and v is noise_param.unconstrained_variable:
                    lower_u = noise_param.bijector.inverse(tf.constant(noise_floor, dtype=tf.float64)).numpy()
                    bounds += [(float(b), None) for b in np.atleast_1d(lower_u)]
                else:
                    bounds += [(None, None)] * int(np.prod(v.shape))
            minimize_args["bounds"] = bounds

        if floor_frac > 0:
            print(f"Lengthscale lower limit ({floor_method}): {np.round(lengthscale_floor, 4)}")
        if bound_noise and noise_param.trainable:
            print(f"Likelihood variance lower limit: {noise_floor}")

        # The same optimiser Trieste uses by default for this model (GPflow's Scipy wrapper, compiled),
        # plus the bounds. Nothing runs here: Trieste calls it at every refit, passing minimize_args
        # on to scipy.optimize.minimize.
        hyper_optimizer = Optimizer(gpflow.optimizers.Scipy(), minimize_args=minimize_args, compile=True)

        ###################
        # Bayes opt model #
        ###################
        bayes_opt_model = GaussianProcessRegression(gpr, optimizer=hyper_optimizer)

        # from the source code for trieste.acquisition.optimizer:
        # NUM_SAMPLES_MIN = 5000
        # NUM_SAMPLES_DIM = 1000
        # NUM_RUNS_DIM = 10
        # using the Trieste recommendation from their documentation,
        # num_initial_samples = max(NUM_SAMPLES_MIN, NUM_SAMPLES_DIM * D)
        # where D is the dimensions (K=3 -> D=6; K=5 -> D=10)
        # num_optimization_runs = NUM_RUNS_DIM * D (10 * D)
        acquisition_rule = trieste.acquisition.rule.EfficientGlobalOptimization(
            optimizer = trieste.acquisition.optimizer.generate_continuous_optimizer(
            #    num_initial_samples=10000,  # see above for reason
            #    num_optimization_runs=500,  # see above for reason
                num_recovery_runs=500        # left at default
            )
        )
        ask_tell = trieste.ask_tell_optimization.AskTellOptimizer(
            search_space     = search_space,
            datasets         = initial_data,
            models           = bayes_opt_model,
            acquisition_rule = acquisition_rule
        )

        ############################
        # Start the bayes opt loop #
        ############################
        start_time = time.time()

        # there are n_loops number of reverse_bounds to iterate through
        for j in range(n_loops):
            # t_ask = time.perf_counter()
            x_new = ask_tell.ask()
            # ask_seconds = time.perf_counter() - t_ask
            x_new_np = x_new.numpy()

            # ---- model state BEFORE this point is told (for gp_model_diagnostics.csv) ----
            acq_value = float(acquisition_rule.acquisition_function(x_new[:, None, :]).numpy().ravel()[0])
            # pred_mean_t, pred_var_t = ask_tell.model.predict_y(x_new)  # GP's prediction at x_new, incl. noise
            # pred_mean = float(pred_mean_t.numpy().ravel()[0])
            # pred_sd = float(np.sqrt(pred_var_t.numpy().ravel()[0]))
            # X_prev = ask_tell.dataset.query_points.numpy()
            # min_dist = float(np.min(np.linalg.norm(X_prev - x_new_np, axis=1)))  # to the nearest earlier point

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

            # t_tell = time.perf_counter()
            if scale_output.value:
                y_new_scaled = z_score_scale(
                    y_new,
                    mu = y_mu,
                    sigma = y_sigma
                )

                ask_tell.tell(trieste.data.Dataset(
                    query_points = x_new,
                    observations = tf.convert_to_tensor([[y_new_scaled]], dtype=tf.float64)
                ))
            else:
                ask_tell.tell(trieste.data.Dataset(
                    query_points = x_new,
                    observations = tf.convert_to_tensor([[y_new]], dtype=tf.float64)
                ))

            # tell_seconds = time.perf_counter() - t_tell

            # ---- model state AFTER the refit -> one row of gp_model_diagnostics.csv ----
            noise = float(gpr.likelihood.variance.numpy())
            try:
                lml = float(gpr.log_marginal_likelihood().numpy())
            except tf.errors.InvalidArgumentError:
                lml = float("nan")
            # opt = get_last_optimization_result(bayes_opt_model)  # SciPy result of this refit
            # y_obs = float(y_new_scaled if scale_output.value else y_new)  # value told to the GP
            # X_all = gpr.data[0].numpy()
            # with tf.device("/CPU:0"):
            #     K_all = gpr.kernel(tf.constant(X_all)).numpy()
            # eig = np.linalg.eigvalsh(K_all)  # ~0.25 s per iteration at n = 1000
            model_row = {
                "index": (i + 1) * label_range + j + 1,
                **{f"lengthscale_{d + 1}": float(v)
                   for d, v in enumerate(np.atleast_1d(gpr.kernel.lengthscales.numpy()))},
                "kernel_variance": float(gpr.kernel.variance.numpy()),
                "likelihood_variance": noise,
                "log_marginal_likelihood": lml,
                "acq_value": acq_value,
                # "n_train": int(tf.shape(gpr.data[0])[0]),
                # "opt_success": bool(opt.success),
                # "opt_iterations": int(opt.nit),
                # "opt_evaluations": int(opt.nfev),
                # "opt_message": str(opt.message),
                # "pred_mean": pred_mean,
                # "pred_sd": pred_sd,
                # "y_obs": y_obs,
                # "z_score": (y_obs - pred_mean) / pred_sd,
                # "min_dist": min_dist,
                # "K_min_eig": float(eig[0]),
                # "K_max_eig": float(eig[-1]),
                # "cond_K_plus_noise": float((eig[-1] + noise) / (eig[0] + noise)),
                # "ask_seconds": ask_seconds,
                # "tell_seconds": tell_seconds,
                # "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,  # Linux
                # "gpu_mem_mb": (tf.config.experimental.get_memory_info("GPU:0")["current"] / 2**20
                #                if tf.config.list_logical_devices("GPU") else None),
                # "safe_tell_verdict": "" if report is None else report["verdict"],  # needs report = safe_tell(...)
            }
            append_model_row(model_row)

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

        del acquisition_rule
        del hyper_optimizer
        del ask_tell
        del bayes_opt_model
        del gpr
        del kernel

        # see https://www.tensorflow.org/api_docs/python/tf/keras/backend/clear_session
        tf.keras.backend.clear_session()
        gc.collect()
    return


@app.cell
def _(bayes_opt_results, n_experiments, n_loops):
    # for crashes
    # Cuts bayes_opt_results back to the last completed experiment after the experiment cell stopped
    # part-way, so the save cell can write it. Does nothing before a run or after a complete one.
    _n_rows = len(bayes_opt_results["alpha"])                     # one entry per finished iteration
    _n_done = len(bayes_opt_results["execute_time"]) // n_loops   # grows only when an experiment finishes

    if _n_rows > 0 and _n_done < n_experiments:
        for _k in bayes_opt_results.keys():
            bayes_opt_results[_k] = bayes_opt_results[_k][0:_n_done * n_loops]
        print(f"Run stopped part-way: kept {_n_done} completed experiment(s), "
              f"{_n_done * n_loops} rows. Now run the save cell.")
    else:
        print("Nothing to trim.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Saving data
    """)
    return


@app.cell
def _(bayes_opt_results, pd):
    pd.DataFrame(bayes_opt_results)
    return


@app.cell
def _(results_stem):
    file_name = results_stem + ".csv"
    return (file_name,)


@app.cell
def _(file_name):
    file_name
    return


@app.cell
def _(file_name, results_dir):
    path = results_dir + file_name
    return (path,)


@app.cell
def _(bayes_opt_results, path, pd):
    pd.DataFrame(bayes_opt_results).to_csv(path_or_buf=path)
    return


if __name__ == "__main__":
    app.run()
