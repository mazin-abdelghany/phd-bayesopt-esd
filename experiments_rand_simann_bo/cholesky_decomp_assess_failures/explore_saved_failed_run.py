import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    """
    refit_replay.py: replay the single GP refit that broke, from the .npz that safe_tell saved.

        python refit_replay.py gp_cholesky_failure.npz                          # default device (GPU)
        CUDA_VISIBLE_DEVICES="" python refit_replay.py gp_cholesky_failure.npz  # CPU only
        python refit_replay.py gp_cholesky_failure.npz --floor-frac 0.01        # same refit, with the
                                                                                # lengthscale floor

    It rebuilds the GPR the way the notebook does (Matern52 ARD, zero mean function, likelihood
    variance fixed at the saved value, no priors), starts from the saved PRE-fit hyperparameters,
    and runs the optimiser Trieste uses for that model (GPflow's compiled loss and gradient,
    SciPy L-BFGS-B with default settings). For every point the optimiser tries it prints:

      * the lengthscales and kernel variance tried,
      * the loss as GPflow computes it (what the optimiser sees),
      * the true loss, recomputed in NumPy from point-to-point differences (no rounding blow-up),
      * '*' if SciPy accepted that point as its next iterate.

    Where the two loss columns disagree, the optimiser was steering by rounding error.
    """
    import argparse
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    import scipy.optimize
    import tensorflow as tf
    import gpflow
    import tensorflow_probability as tfp


    def true_loss(X, Y, kernel, noise):
        """-log marginal likelihood with K built from differences (no |a|^2+|b|^2-2ab)."""
        ls = np.broadcast_to(np.asarray(kernel.lengthscales.numpy(), dtype=float), X.shape[1:])
        Z = X / ls
        r2 = np.zeros((len(X), len(X)))
        for j in range(X.shape[1]):
            r2 += (Z[:, j, None] - Z[None, :, j]) ** 2
        with tf.device("/CPU:0"):
            K = kernel.K_r2(tf.constant(r2)).numpy() + noise * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return np.nan
        a = np.linalg.solve(L, Y)
        return float(0.5 * (a ** 2).sum() + np.log(np.diag(L)).sum() + 0.5 * len(X) * np.log(2 * np.pi))


    def main(path, floor_frac):
        d = np.load(path)
        X, Y = d["X"], d["Y"]
        noise = float(d["before.likelihood.variance"])
        ls0 = np.asarray(d["before.kernel.lengthscales"], dtype=float)
        var0 = float(d["before.kernel.variance"])

        likelihood = gpflow.likelihoods.Gaussian(variance=noise)
        gpflow.set_trainable(likelihood, False)
        kernel = gpflow.kernels.Matern52(variance=var0, lengthscales=ls0)
        floor_txt = "none"
        if floor_frac > 0:
            # same floor as bo_worker.py; the input ranges are taken from the data, which the
            # Halton design spreads across (nearly) the whole box
            floor = floor_frac * (X.max(axis=0) - X.min(axis=0))
            kernel.lengthscales = gpflow.Parameter(
                ls0,
                transform=tfp.bijectors.Chain([
                    tfp.bijectors.Shift(tf.constant(floor, dtype=tf.float64)),
                    tfp.bijectors.Softplus(),
                ]),
                dtype=tf.float64,
            )
            floor_txt = np.array2string(floor, precision=4)
        gpr = gpflow.models.GPR(data=(X, Y), kernel=kernel, likelihood=likelihood)
        variables = gpr.trainable_variables
        opt = gpflow.optimizers.Scipy()
        f_and_g = opt.eval_func(gpr.training_loss, variables, tf_fun_args={}, compile=True)

        evals, iterates = [], []

        def recorded(x):
            loss, grad = f_and_g(x)                 # also assigns x to the model's variables
            ls = np.atleast_1d(gpr.kernel.lengthscales.numpy()).copy()
            evals.append((x.copy(), ls, float(gpr.kernel.variance.numpy()), float(loss),
                          true_loss(X, Y, gpr.kernel, noise)))
            return loss, grad

        x0 = opt.initial_parameters(variables).numpy()
        res = scipy.optimize.minimize(recorded, x0, jac=True, method="L-BFGS-B",
                                      callback=lambda xk: iterates.append(xk.copy()))

        device = "GPU" if tf.config.list_logical_devices("GPU") else "CPU"
        print(f"n = {len(X)}, device = {device}, noise = {noise:.6g}, lengthscale floor = {floor_txt}, "
              f"start lengthscales = {np.round(ls0, 4)}")
        head = "  ".join(f"{'l' + str(j + 1):>10}" for j in range(len(ls0)))
        print(f"{'eval':>4}  {head}  {'variance':>10}  {'loss (GPflow)':>14}  {'loss (true)':>12}")
        nan_run = []
        def flush_nan_run():
            if nan_run:
                print(f"{nan_run[0]:4d}-{nan_run[-1]}: all parameters NaN ({len(nan_run)} evaluations)")
                nan_run.clear()
        for i, (x, ls, var, loss, tloss) in enumerate(evals):
            if not np.isfinite(x).any():
                nan_run.append(i)
                continue
            flush_nan_run()
            mark = "*" if any(np.array_equal(x, it) for it in iterates) else " "
            cols = "  ".join(f"{v:10.4g}" for v in ls)
            print(f"{i:4d}{mark} {cols}  {var:10.5g}  {loss:14.6g}  {tloss:12.6g}")
        flush_nan_run()

        # final state, as Trieste would leave it
        opt.assign_tensors(variables, opt.unpack_tensors(variables, tf.constant(res.x)))
        K = gpr.kernel(X) + noise * tf.eye(len(X), dtype=tf.float64)
        chol_ok = bool(np.all(np.isfinite(tf.linalg.cholesky(K).numpy())))
        print(f"\nSciPy: {res.message} ({res.nit} iterations, {res.nfev} evaluations)")
        final_ls = np.atleast_1d(gpr.kernel.lengthscales.numpy())
        print(f"final lengthscales {np.array2string(final_ls, formatter={'float_kind': lambda v: f'{v:.4g}'})}, "
              f"variance {float(gpr.kernel.variance.numpy()):.6g}")
        print(f"posterior Cholesky at the final values on {device}: {'finite' if chol_ok else 'NaN (the failure)'}")

    # setting default = 0 allows the optimizer to fail as was happening in the bayes opt loops
    # setting default = 0.01 ensures that the lengthscales cannot decrease below a floor by using
    # Shift (see code above)

    # outputs from each setting are given in the cells below
    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description="Replay the GP refit saved by safe_tell.")
    
        parser.add_argument(
            "npz",
            nargs="?",
            default="/workspace/experiments_rand_simann_bo/cholesky_decomp_assess_failures/gp_cholesky_failure.npz"
        )
    
        parser.add_argument("--floor-frac", type=float, default=0,
                            help="lengthscale floor as a fraction of each input's range (0 = none)")
    
        args = parser.parse_args()
        main(args.npz, args.floor_frac)
    return (np,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A run with no floor where the fourth lengthscale has a huge step by the optimizer at 16.

    * Evaluations 0–15, a normal start: input 4's lengthscale drifts down from 204 to 156, and the loss improves by only 0.08 (967.874 → 967.793). The data barely care about input 4.
    * Evaluation 16, a huge trial step: the optimizer tries a lengthscale of 2.5e-81. L-BFGS-B picks its step size from how sharply the loss has been curving lately. Along input 4 the loss is almost flat, so the curvature estimate is near zero and the proposed step is enormous: about 340 units at once in the transformed coordinate it works in. The loss there is 3,714, much worse than 968. GPflow's value and the true one agree, so the optimizer correctly backs off (evaluations 17–18).
    * Evaluation 19, the broken step: the line search (the part of L-BFGS-B that chooses how far to move along the proposed direction) tries a point in between, at a lengthscale of 3.4e-7. That's in the range where the ties in x4 make GPflow's computed matrix invalid, so the loss there is NaN; the true loss is 3,717, still far worse. SciPy accepted this point anyway (the *). Its line search stopped there without a usable loss value and took the point as its next step.
    * Evaluations 20–99: the next step is computed from a **NaN gradient**, so every parameter becomes NaN. SciPy gives up (ABNORMAL_TERMINATION_IN_LNSRCH) and returns the last point it accepted, which is evaluation 19. Those values match the original failure (lengthscale 1: 4.2677 vs 4.2678; variance: 8092.31). Trieste then uses them, and the Cholesky decomposition fails.

    Failure required three issues:

    * **A nearly flat direction.** Input 4 barely matters, which is what lets the optimizer propose a step that large.
    * **No bound on the lengthscale or BFGS.** The default transform allows values down to 1e-81.
    * **A NaN trial point.** In my simulation that range ran from about 1e-4 down to 1e-7, and it only exists because of the ties in x4. SciPy then accepted the NaN.

    Most refits never propose a step like evaluation 16. When they do, they usually land somewhere with a finite (bad) loss, like evaluation 16 itself, and back off normally.

    A floor on the lengthscale or a bound on BFGS resolves this. With the floor, the lowest input 4's lengthscale can reach is 0.04. At that value GPflow's loss is finite and correct. The loss there is also far worse than at ~150. So even a huge proposed step just finds a bad, real value, and the optimizer backs off without calculating NaN.

    ```
    n = 982, device = GPU, noise = 0.1, lengthscale floor = none, start lengthscales = [  4.1069  10.4003  10.1477 203.8971  12.0649]
    eval          l1          l2          l3          l4          l5    variance   loss (GPflow)   loss (true)
       0       4.107        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       1       3.409       10.77       10.24       203.8       11.49      8090.4         980.318       980.318
       2*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       3*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       4*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       5*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       6*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       7*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       8*      4.106        10.4       10.15       203.8       12.06      8090.4         967.874       967.874
       9*      4.106        10.4       10.16       203.8       12.06      8090.4         967.874       967.874
      10*      4.106        10.4       10.16       203.5       12.06      8090.4         967.874       967.874
      11*      4.107        10.4       10.17       202.8       12.06      8090.5         967.873       967.873
      12*      4.107        10.4       10.19       201.1       12.06      8090.5          967.87        967.87
      13*      4.109        10.4       10.22       196.6       12.07      8090.5         967.862       967.862
      14*      4.113       10.41       10.26       185.3        12.1      8090.6         967.844       967.844
      15*      4.125       10.42       10.34       155.8       12.19      8090.9         967.793       967.793
      16       4.411       10.64       11.04   2.458e-81       13.28      8093.8         3714.39       3714.67
      17       4.125       10.42       10.34       155.8       12.19      8090.9         967.793       967.793
      18       4.125       10.42       10.34       155.8       12.19      8090.9         967.792       967.792
      19*      4.268       10.53       10.69   3.398e-07       12.74      8092.3             nan        3716.8
      20-99: all parameters NaN (80 evaluations)

    SciPy: ABNORMAL_TERMINATION_IN_LNSRCH (15 iterations, 60 evaluations)
    final lengthscales [4.268 10.53 10.69 3.398e-07 12.74], variance 8092.31
    posterior Cholesky at the final values on GPU: NaN (the failure)
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A run with the floor set to 0.01:

    ```
    n = 982, device = GPU, noise = 0.1, lengthscale floor = [0.0599 0.04   0.04   0.04   0.04  ], start lengthscales = [  4.1069  10.4003  10.1477 203.8971  12.0649]
    eval          l1          l2          l3          l4          l5    variance   loss (GPflow)   loss (true)
       0       4.107        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       1       3.411       10.77       10.24       203.8       11.49      8090.4         980.271       980.271
       2*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       3*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       4*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       5*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       6*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       7*      4.106        10.4       10.15       203.9       12.06      8090.4         967.874       967.874
       8*      4.106        10.4       10.15       203.8       12.06      8090.4         967.874       967.874
       9*      4.106        10.4       10.16       203.7       12.06      8090.4         967.874       967.874
      10*      4.106        10.4       10.16       203.5       12.06      8090.4         967.874       967.874
      11*      4.107        10.4       10.17       202.8       12.06      8090.5         967.873       967.873
      12*      4.107        10.4       10.19         201       12.06      8090.5          967.87        967.87
      13*      4.109        10.4       10.22       196.4       12.07      8090.5         967.862       967.862
      14*      4.113       10.41       10.26       184.9        12.1      8090.6         967.843       967.843
      15*      4.128       10.42       10.34       154.8       12.19      8090.9          967.79        967.79
      16       4.325       10.64       11.05        0.04        13.3      8093.8         3055.51       3055.51
      17       4.128       10.42       10.34       154.7       12.19      8090.9          967.79        967.79
      18       4.128       10.42       10.34       154.7       12.19      8090.9          967.79        967.79
      19       4.226       10.53       10.69        0.04       12.74      8092.3         3064.57       3064.57
      20       4.128       10.42       10.34       154.7       12.19      8090.9          967.79        967.79
      21       4.128       10.42       10.34       154.7       12.19      8090.9          967.79        967.79
      22       4.177       10.48       10.51        68.9       12.47      8091.6         969.525       969.525
      23       4.141       10.44       10.39       131.2       12.27      8091.1         967.743       967.743
      24       4.155       10.45       10.43       107.6       12.34      8091.3         967.756       967.756
      25*      4.147       10.44       10.41       120.8        12.3      8091.2          967.73        967.73
      26       4.301       10.51       10.45       70.64       12.52      8091.6         969.208       969.208
      27*      4.169       10.45       10.41       113.6       12.33      8091.2         967.725       967.725
      28*      4.175       10.46       10.36       121.8       12.33      8091.1         967.705       967.705
      29*      4.138        10.5       10.26       120.6       12.41      8091.2         967.661       967.661
      30*      4.156       10.51       10.26       115.7       12.44      8091.2         967.651       967.651
      31*       4.16       10.51       10.26       114.3       12.45      8091.2          967.65        967.65
      32*      4.161        10.5       10.25       114.6       12.45      8091.2         967.649       967.649
      33*       4.16       10.49       10.25       114.7       12.45      8091.2         967.649       967.649
      34*       4.16       10.49       10.25       114.7       12.45      8091.2         967.649       967.649
      35*       4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      36        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      37        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      38        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      39        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      40        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      41*       4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      42        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      43        4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649
      44*       4.16       10.49       10.25       114.7       12.46      8091.2         967.649       967.649

    SciPy: CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH (25 iterations, 45 evaluations)
    final lengthscales [4.16 10.49 10.25 114.7 12.46], variance 8091.2
    posterior Cholesky at the final values on GPU: finite
    ```
    """)
    return


@app.cell
def _(np):
    # Here we see why the fourth value in the below is causing the instability
    # It is stuck at either 0 or 4 because it does not make a difference to the objective function

    X = np.load("/workspace/experiments_rand_simann_bo/cholesky_decomp_assess_failures/gp_cholesky_failure.npz")["X"]
    vals, inv, counts = np.unique(X[:, 3], return_inverse=True, return_counts=True)
    print("points sharing their exact x4 value with another point:", int((counts[inv] > 1).sum()), "of", len(X))
    for v, c in sorted(zip(vals[counts > 1], counts[counts > 1]), key=lambda t: -t[1])[:10]:
        rows = np.flatnonzero(X[:, 3] == v)
        print(f"x4 = {v!r}: {c} points, rows {rows[0]}..{rows[-1]}")
    return


if __name__ == "__main__":
    app.run()
