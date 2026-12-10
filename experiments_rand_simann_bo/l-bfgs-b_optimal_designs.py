import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    from scipy.optimize import minimize

    return minimize, np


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

    return fmt_bd, fn_min, fp, sim, ss


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Using L-BFGS-B to optimize group sequential designs
    """)
    return


@app.cell
def _(ss):
    n_analyses = 3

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

    print(f"We are running an experiment with a trial design with {n_analyses} stages, with:\na target alpha of {target_alpha},\na target power of {target_power},\na null hypothesis of {delta0},\nan alternative hypothesis of {delta1},\nand an assumed variance of {sigma2}\n")
    print(f"Single-stage sample size mu = {mu:.2f}")
    return delta0, delta1, mu, n_analyses, sigma2, target_alpha, target_power


@app.cell
def _(mo):
    remove_n_beta = mo.ui.switch(label="Remove n")
    return (remove_n_beta,)


@app.cell
def _(mo, remove_n_beta):
    mo.vstack([remove_n_beta, mo.md(f"Has value: {remove_n_beta.value}")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## $\delta$-minimax designs
    """)
    return


@app.cell
def _(fmt_bd, fn_min, fp, n_analyses, remove_n_beta, sim, ss):
    def obj_f_delta_minimax(
                # 1-D array with shape (n,)
                x,
                # tuple of fixed parameters
                args):

            bounds = fmt_bd.reverse_to_boundaries(x[0:(n_analyses*2)-1], n_analyses)

            upper_bounds = bounds[0]
            lower_bounds = bounds[1]

            if remove_n_beta.value:
                sample_size = ss.find_sample_size(
                    power_target = args[2],
                    n_analyses = n_analyses,
                    upper_bounds = upper_bounds,
                    lower_bounds = lower_bounds,
                    null_hypothesis = args[4],
                    alt_hypothesis = args[5],
                    variance = args[6],
                    epsilon=0.000001
                )[0]
            else:
                sample_size = x[-1]

            trial_sim = sim.group_sequential_designs(
                n_analyses = args[7],
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = sample_size, 
                null_hypothesis = args[4],
                alt_hypothesis = args[5],
                variance = args[6]
            )

            alpha_prime = trial_sim[0]
            beta_prime = 1-trial_sim[1]

            max_ess = ss.max_ess(
                n_analyses = args[7],
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = sample_size,
                null_hypothesis = args[4],
                variance = args[6]
            )

            if remove_n_beta.value:
                penalty = fp.smooth_pen_no_beta(
                    mu = args[0],
                    alpha = args[3],
                    alpha_prime = alpha_prime
                )
            else:
                penalty = fp.smooth_penalty(
                    mu = args[0],
                    power = args[2],
                    alpha = args[3],
                    alpha_prime = alpha_prime,
                    beta_prime = beta_prime
                )

            f_val = fn_min.function_to_minimize(max_ess_val = max_ess/args[0], penalty = penalty)
            print(sample_size)
            return f_val

    return (obj_f_delta_minimax,)


@app.cell
def _(delta0, delta1, mu, n_analyses, sigma2, target_alpha, target_power):
    args = (
        mu,
        n_analyses,
        target_power,
        target_alpha,
        delta0,
        delta1,
        sigma2,
        n_analyses
    )
    return (args,)


@app.cell
def _(remove_n_beta):
    if remove_n_beta.value:
        bounds = (
            (0, 4),
            (0, 4),
            (0, 4),
            (0, 4),
            (0, 4)
        )
    else:
        bounds = (
            (0, 4),
            (0, 4),
            (0, 4),
            (0, 4),
            (0, 4),
            (20, 160)
        )
    return (bounds,)


@app.cell
def _(args, bounds, minimize, np, obj_f_delta_minimax, remove_n_beta):
    if remove_n_beta.value:
        print( minimize(
            obj_f_delta_minimax,
            x0 = np.array([1, 1, 1, 1, 1]),
            args=(args,),
            method="L-BFGS-B",
            bounds=bounds,
        ) )
    else:
        print( minimize(
            obj_f_delta_minimax,
            x0 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 40]),
            args=(args,),
            method="L-BFGS-B",
            bounds=bounds,
        ) )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### For remove beta

    ```
      message: CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH
      success: True
       status: 0
          fun: 0.8548894088256356
            x: [ 1.484e+00  9.945e-01  9.717e-01  9.992e-01  9.953e-01]
          nit: 9
          jac: [ 3.739e-01  8.146e-02  1.741e-01  8.600e-03  6.839e-02]
         nfev: 336
         njev: 56
     hess_inv: <5x5 LbfgsInvHessProduct with dtype=float64>
    ```
    """)
    return


@app.cell
def _(fmt_bd):
    fmt_bd.reverse_to_boundaries([ 1.484e+00,  9.945e-01,  9.717e-01,  9.992e-01,  9.953e-01], 3)
    return


@app.cell
def _(delta0, delta1, fmt_bd, n_analyses, sigma2, sim):
    sim.group_sequential_designs(
        n_analyses=n_analyses,
        upper_bounds=fmt_bd.reverse_to_boundaries([ 1.484e+00,  9.945e-01,  9.717e-01,  9.992e-01,  9.953e-01], 3)[0],
        lower_bounds=fmt_bd.reverse_to_boundaries([ 1.484e+00,  9.945e-01,  9.717e-01,  9.992e-01,  9.953e-01], 3)[1],
        n_patients=48.8330,
        null_hypothesis=delta0,
        alt_hypothesis=delta1,
        variance=sigma2
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### For keeping sample size:

    ```
     message: CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL
      success: True
       status: 0
          fun: 0.7629647139787771
            x: [ 1.668e+00  1.595e-01  7.278e-01  1.895e-01  8.749e-01
                 5.686e+01]
          nit: 61
          jac: [ 6.806e-06  1.354e-06 -3.997e-06  1.910e-06 -1.066e-06
                -1.221e-07]
         nfev: 616
         njev: 88
     hess_inv: <6x6 LbfgsInvHessProduct with dtype=float64>
    ```
    """)
    return


@app.cell
def _(fmt_bd):
    fmt_bd.reverse_to_boundaries([ 1.668e+00,  1.596e-01  ,7.278e-01,  1.894e-01,  8.749e-01], 3)
    return


@app.cell
def _(delta0, delta1, fmt_bd, n_analyses, sigma2, sim):
    sim.group_sequential_designs(
        n_analyses=n_analyses,
        upper_bounds=fmt_bd.reverse_to_boundaries([ 1.668e+00,  1.596e-01  ,7.278e-01,  1.894e-01,  8.749e-01], 3)[0],
        lower_bounds=fmt_bd.reverse_to_boundaries([ 1.668e+00,  1.596e-01  ,7.278e-01,  1.894e-01,  8.749e-01], 3)[1],
        n_patients=56.86,
        null_hypothesis=delta0,
        alt_hypothesis=delta1,
        variance=sigma2
    )
    return


@app.cell
def _(delta0, fmt_bd, sigma2, ss):
    ss.max_ess(
        upper_bounds=fmt_bd.reverse_to_boundaries([ 1.668e+00,  1.596e-01  ,7.278e-01,  1.894e-01,  8.749e-01], 3)[0],
        lower_bounds=fmt_bd.reverse_to_boundaries([ 1.668e+00,  1.596e-01  ,7.278e-01,  1.894e-01,  8.749e-01], 3)[1],
        n_patients=56.86,
        null_hypothesis=delta0,
        variance=sigma2
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Null and alternative optimal designs
    """)
    return


@app.cell
def _(fmt_bd, fn_min, fp, n_analyses, remove_n_beta, sim, ss):
    def obj_f_null_alt_opt(
                # 1-D array with shape (n,)
                x,
                # tuple of fixed parameters
                args):

            bounds = fmt_bd.reverse_to_boundaries(x[0:(n_analyses*2)-1], n_analyses)

            upper_bounds = bounds[0]
            lower_bounds = bounds[1]

            if remove_n_beta.value:
                sample_size = ss.find_sample_size(
                    power_target = args[2],
                    n_analyses = n_analyses,
                    upper_bounds = upper_bounds,
                    lower_bounds = lower_bounds,
                    null_hypothesis = args[4],
                    alt_hypothesis = args[5],
                    variance = args[6],
                    epsilon=0.000001
                )[0]
            else:
                sample_size = x[-1]

            trial_sim = sim.group_sequential_designs(
                n_analyses = args[7],
                upper_bounds = upper_bounds,
                lower_bounds = lower_bounds,
                n_patients = sample_size, 
                null_hypothesis = args[4],
                alt_hypothesis = args[5],
                variance = args[6]
            )

            alpha_prime = trial_sim[0]
            beta_prime = 1-trial_sim[1]
            ess = trial_sim[3] # ess_null is at [2] and ess_alt is at [3]

            if remove_n_beta.value:
                penalty = fp.smooth_pen_no_beta(
                    mu = args[0],
                    alpha = args[3],
                    alpha_prime = alpha_prime
                )
            else:
                penalty = fp.smooth_penalty(
                    mu = args[0],
                    power = args[2],
                    alpha = args[3],
                    alpha_prime = alpha_prime,
                    beta_prime = beta_prime
                )

            f_val = fn_min.function_to_minimize(max_ess_val = ess/args[0], penalty = penalty)

            return f_val

    return (obj_f_null_alt_opt,)


@app.cell
def _(args, bounds, minimize, np, obj_f_null_alt_opt, remove_n_beta):
    if remove_n_beta.value:
        print( minimize(
            obj_f_null_alt_opt,
            x0 = np.array([1, 1, 1, 1, 1]),
            args=(args,),
            method="L-BFGS-B",
            bounds=bounds,
        ) )
    else:
        print( minimize(
            obj_f_null_alt_opt,
            x0 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 40]),
            args=(args,),
            method="L-BFGS-B",
            bounds=bounds,
        ) )
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
