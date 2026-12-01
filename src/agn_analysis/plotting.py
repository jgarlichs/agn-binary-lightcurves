import numpy as np
from scipy.linalg import cho_factor, cho_solve
from pathlib import Path
import pandas as pd
import corner
from scipy.linalg import solve_triangular
import matplotlib.pyplot as plt
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = PROJECT_ROOT.parent / "src" / "light.mplstyle"
plt.style.use(STYLE_PATH)
from .model import AGNLC, red_noise_kernel, mean_function, dataset_param_names
from .fitting import get_result_path

def plot_fitted_model(lc: AGNLC, result, n_grid=500, show=True):
    model = result["model"]
    p = result["maximum_likelihood_sample"]["parameters"]
    seed = result["sampler_settings"]["seed"]
    outdir = get_result_path(lc, seed)

    m_names = dataset_param_names("m", lc.dataset_names)
    m_ref = p[m_names[0]]                  # offset of the reference data set (the first one)
    m_point = lc.per_point(p, "m")         # offset of each point's data set
    nu_point = lc.per_point(p, "nu")       # white-noise scaling of each point's data set

    # GP conditioned on all data
    C = lc.covariance(p, model)
    chol = cho_factor(C, lower=True)
    alpha = cho_solve(chol, lc.y - mean_function(lc.t, p, model, m_point))

    # prediction on a grid, drawn in the magnitude system of the reference data set
    t_plot = np.linspace(lc.t.min(), lc.t.max(), n_grid)
    K_star = red_noise_kernel(np.abs(t_plot[:, None] - lc.t[None, :]), p, model)
    y_fit = mean_function(t_plot, p, model, m_ref) + K_star @ alpha
    V = solve_triangular(chol[0], K_star.T, lower=True)
    y_std = np.sqrt(np.maximum(red_noise_kernel(0.0, p, model) - np.sum(V**2, axis=0), 0))

    # residuals at the data points, in units of each point's white noise
    model_at_data = mean_function(lc.t, p, model, m_point) + red_noise_kernel(lc.tau, p, model) @ alpha
    normalized_residual = (lc.y - model_at_data) / (nu_point * lc.dy)

    # data shifted into the reference system: y - (m_s - m_ref)
    y_shifted = lc.y - (m_point - m_ref)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, sharex=True, figsize=(12, 7), height_ratios=[3, 1])

    for k, dataset in enumerate(lc.dataset_names):
        sel = lc.dataset_idx == k
        color = "gray" if k == 0 else f"C{k}"
        shift = m_ref - p[m_names[k]]
        label = dataset if k == 0 else f"{dataset} (shifted by {shift:+.2f} mag)"
        ax_top.errorbar(lc.t[sel], y_shifted[sel], yerr=lc.dy[sel], fmt=".", color=color, alpha=0.5, label=label)
        ax_bot.scatter(lc.t[sel], normalized_residual[sel], marker=".", color=color)

    ax_top.plot(t_plot, y_fit, color="C0", lw=2, label=f"GP fit: {model}")
    ax_top.fill_between(t_plot, y_fit - y_std, y_fit + y_std, color="C0", alpha=0.2, label="Conditional 68% interval")

    ax_bot.axhspan(-1, 1, color="gray", alpha=0.15)    # white-noise level
    ax_bot.axhline(0, color="black", lw=1)
    ax_bot.set_ylabel(r"(data - model)/$\nu \sigma$")

    ax_top.invert_yaxis()
    ax_bot.set_xlabel("Years since first observation")
    ax_top.set_ylabel(f"Magnitude ({lc.dataset_names[0]} system)")
    ax_top.set_title(f"{lc.name} - {model}")
    ax_top.legend()
    fig.tight_layout()
    fig.savefig(outdir / f"{model}_fitted_lc.png")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, (ax_top, ax_bot)


LATEX_LABELS = {
    "m": r"$m$",
    "nu": r"$\nu$",
    "log_sigmahat2": r"$\log \hat{\sigma}^2$",
    "log_tau0": r"$\log \tau_0$",
    "gamma": r"$\gamma$",
    "A": r"$A$",
    "phi": r"$\phi$",
    "T0": r"$T_0$",
    "Tq": r"$T_{\mathrm{q}}$",
}

def plot_corner(lc: AGNLC, model: str, seed: int, show=True):
    result_folder = get_result_path(lc, seed)
    posterior = pd.read_csv(result_folder / f"{model}_posterior.csv")
    params = [*posterior]
    labels = [
        LATEX_LABELS.get(param, param)
        for param in params
    ]

    fig = corner.corner(
        posterior[params].to_numpy(),
        labels=labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".2f"
    )
    plt.savefig(result_folder / f"{model}_corner.png")
    if show:
        plt.show()
    else:
        plt.close(fig)