import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    from scipy.stats import norm, multivariate_normal as mvn
    import matplotlib.pyplot as plt

    # K = 3: Canonical joint distribution
    # Investigate whether a single continuation interval at each
    # analysis can produce two local maxima in expected sample size.

    def curve(n, lo, up, thetas, sig2p=18.0):
        I = np.asarray(n, dtype=float) / sig2p
        r = np.sqrt(I[0] / I[1])

        mv = mvn(mean=[0, 0], cov=[[1, r], [r, 1]])

        out = []

        for th in thetas:
            m = th * np.sqrt(I)

            # Probability of continuing after analysis 1
            p1 = (
                norm.cdf(up[0] - m[0])
                - norm.cdf(lo[0] - m[0])
            )

            # Probability of continuing after both analyses
            a = [lo[0] - m[0], lo[1] - m[1]]
            b = [up[0] - m[0], up[1] - m[1]]

            p2 = (
                mv.cdf(b)
                - mv.cdf([a[0], b[1]])
                - mv.cdf([b[0], a[1]])
                + mv.cdf(a)
            )

            # Expected sample size
            E = (
                n[0]
                + (n[1] - n[0]) * p1
                + (n[2] - n[1]) * p2
            )

            out.append(E)

        return np.array(out)


    def local_max(th, E):
        """Identify interior local maxima on the theta grid."""
        i = np.where(
            (E[1:-1] > E[:-2])
            & (E[1:-1] > E[2:])
        )[0] + 1

        return [
            (round(th[j], 3), round(E[j], 3))
            for j in i
        ]


    # Effect-size grid
    th = np.linspace(-1.5, 2.5, 801)

    # Candidate designs
    designs = [
        ((18, 72, 400), (-1.0, 3.0), (1.0, 3.6)),
        ((18, 72, 300), (-1.2, 2.8), (1.2, 3.6)),
        ((36, 72, 200), (-1.0, 2.5), (1.0, 3.5))
    ]

    # Calculate and plot
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5),
        sharey=True
    )

    for ax, (n, lo, up) in zip(axes, designs):

        E = curve(n, lo, up, th)
        maxima = local_max(th, E)

        # Expected sample-size curve
        ax.plot(
            th, E,
            linewidth=2,
            label="Expected sample size"
        )

        # Mark local maxima
        for x, y in maxima:
            ax.scatter(x, y, color="red", zorder=5)
            ax.annotate(
                f"({x:.3f}, {y:.2f})",
                (x, y),
                xytext=(5, 10),
                textcoords="offset points",
                fontsize=8
            )

        ax.set_title(f"n = {n}")
        ax.set_xlabel(r"Effect size $\theta$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # Print results
        print("\nDesign:", n)
        print("Continue Z1 in:", (lo[0], up[0]))
        print("Continue Z2 in:", (lo[1], up[1]))
        print("Local maxima:", maxima)
        print("Number of local maxima:", len(maxima))

    axes[0].set_ylabel("Expected sample size")

    fig.suptitle(
        "Expected Sample Size Curves: K = 3",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()

    return


if __name__ == "__main__":
    app.run()
