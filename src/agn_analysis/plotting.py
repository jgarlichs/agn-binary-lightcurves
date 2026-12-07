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
from astropy.timeseries import LombScargle
from matplotlib.ticker import NullFormatter, LogLocator, FormatStrFormatter
from matplotlib.lines import Line2D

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

def plot_corner_surveys(lc: AGNLC, model: str, seed: int = 42, params: list | None = None,
                        datasets: list | None = None, bins: int = 30, outfile=None, show=True):
    """Overlaid corner plot of one model fitted to several data combinations of lc.name.
    datasets: result folder names to compare, e.g. ["crts_V", "crts_V+gaiadr4_G", "ztf_g+gaiadr4_G+crts_V"].
    None: growing data combinations of lc (first data set only, first two, ... all; e.g. ZTF -> +DR4 -> +CRTS).
    Only parameters shared by all fits are shown (offsets m and noise factors nu differ per data set)."""
    results_dir = PROJECT_ROOT.parent / "data" / "results" / lc.name
    if datasets is None:
        datasets = ["+".join(lc.dataset_names[:k]) for k in range(1, len(lc.dataset_names) + 1)]
    labels, posts = [], []
    for folder in datasets:
        file = results_dir / folder / f"seed{seed}" / f"{model}_posterior.csv"
        if not file.exists():
            print(f"No {model} fit for {folder} (seed {seed}), skipped.")
            continue
        labels.append(folder.replace("+", " + "))
        posts.append(pd.read_csv(file))
    if not posts:
        raise FileNotFoundError(f"No {model} posteriors for {lc.name} with seed {seed}.")

    # default: physical parameters that all fits have; phi left out (circular, not interesting)
    if params is None:
        params = [p for p in posts[0].columns
                  if not p.startswith(("m_", "nu_")) and p != "phi" and all(p in post for post in posts)]
    posts = [post[params] for post in posts]

    # common axis range for all fits (0.1 % tails cut so single outliers do not stretch the axes)
    allp = pd.concat(posts)
    ranges = [(allp[p].quantile(0.001), allp[p].quantile(0.999)) for p in params]
    colors = DRAW_COLORS + ["#1b9e77", "#d95f02"]

    fig = None
    for post, c in zip(posts, colors):
        fig = corner.corner(post.to_numpy(), fig=fig, range=ranges, color=c, bins=bins, smooth=1.0,
                            labels=[LATEX_LABELS.get(p, p) for p in params],
                            levels=(0.393, 0.865),                 # 1 and 2 sigma contours in 2D
                            plot_datapoints=False, plot_density=False, fill_contours=False,
                            hist_kwargs={"density": True})

    # corner keeps the y-limits of the last call: set them from the tallest histogram
    n = len(params)
    for i in range(n):
        ymax = max(np.histogram(post.iloc[:, i], bins=bins, range=ranges[i], density=True)[0].max()
                   for post in posts)
        fig.axes[i * n + i].set_ylim(0, 1.1 * ymax)

    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for c, l in zip(colors, labels)],
               loc="upper right", frameon=False, fontsize="large", title=f"{lc.name}, {model}")

    if outfile is None:
                outfile = PROJECT_ROOT.parent / "presentation" / "figures" / f"corner_{lc.name}_{'__'.join(datasets)}_{model}.pdf"
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# example kernels for the presentation: (title, model, parameters); tau0, Tq, T0 in years, A in mag
KERNEL_EXAMPLES = [
    (r"Red noise, $\gamma = 0.5$", "red", {"tau0": 1.0, "gamma": 0.5}),
    (r"DRW, $\gamma = 1$", "drw", {"tau0": 1.0}),
    (r"Red noise, $\gamma = 1.9$", "red", {"tau0": 1.0, "gamma": 1.9}),
    (r"Red noise $\times$ QPO", "red_qpo", {"tau0": 3.0, "gamma": 1.0, "Tq": 2.0}),
    (r"DRW + sine", "drw_sine", {"tau0": 1.0, "A": 0.2, "T0": 3.0, "phi": 0.0}),
]
DRAW_COLORS = ["#1f77b4", "#e66101", "#5e3c99"]   # colour-blind safe
INK = "#243344"


def kernel_example_params(values: dict, rms: float) -> dict:
    """Parameter dict for red_noise_kernel / mean_function, scaled so that k(0) = rms^2."""
    p = dict(values)
    tau0 = p.pop("tau0")
    p["log_tau0"] = np.log(tau0)
    p["log_sigmahat2"] = np.log(2 * rms**2 / tau0)   # k(0) = 1/2 sigmahat^2 tau0
    return p


def plot_kernel_examples(rms=0.2, tau_max=6.0, t_max=20.0, n_grid=500, n_draws=3, seed=1, jitter=1e-8, outfile=None, show=True):
    """Top row: kernel k(tau). Bottom row: draws from the GP prior with this kernel (+ mean).
    All columns use the same standard-normal vectors z, so the draws differ only by the kernel."""
    tau = np.linspace(0, tau_max, n_grid)
    t = np.linspace(0, t_max, n_grid)
    lag = np.abs(t[:, None] - t[None, :])
    z = np.random.default_rng(seed).standard_normal((n_grid, n_draws))

    n_cols = len(KERNEL_EXAMPLES)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.0 * n_cols, 5.5), sharex="row", sharey="row")

    for col, (title, model, values) in enumerate(KERNEL_EXAMPLES):
        p = kernel_example_params(values, rms)
        ax_k, ax_d = axes[0, col], axes[1, col]

        # kernel
        ax_k.plot(tau, red_noise_kernel(tau, p, model), color=INK, lw=2)
        ax_k.axhline(0, color="grey", lw=0.8)
        ax_k.set_title(title)

        # draws f = L z with K = L L^T (small jitter on the diagonal for numerical stability)
        K = red_noise_kernel(lag, p, model)
        K[np.diag_indices_from(K)] += jitter * K[0, 0]
        draws = np.linalg.cholesky(K) @ z
        mean = mean_function(t, p, model, 0.0)
        for k in range(n_draws):
            ax_d.plot(t, mean + draws[:, k], color=DRAW_COLORS[k % len(DRAW_COLORS)], lw=1.2)

        if "sine" in model:
            ax_d.plot(t, mean, color=INK, lw=2, ls="--")
            ax_k.text(0.95, 0.9, "kernel: DRW only\nsine is in the mean\n(dashed below)", transform=ax_k.transAxes, ha="right", va="top", fontsize=9)

        info = [rf"$\tau_0 = {values['tau0']:g}$ yr"]
        if "Tq" in values:
            info.append(rf"$T_q = {values['Tq']:g}$ yr")
        if "T0" in values:
            info.append(rf"$T_0 = {values['T0']:g}$ yr, $A = {values['A']:g}$")
        ax_d.set_title(", ".join(info), fontsize=10)

        ax_k.set_xlabel(r"Lag $\tau$ [yr]")
        ax_d.set_xlabel("Time [yr]")

    axes[0, 0].set_ylabel(r"$k(\tau)$ [mag$^2$]")
    axes[1, 0].set_ylabel(r"$\Delta m$ [mag]")
    axes[1, 0].invert_yaxis()   # shared y: inverts the whole row (brighter is up)

    fig.tight_layout()
    if outfile is None:
        outfile = PROJECT_ROOT.parent / "presentation" / "figures" / "kernel_examples.pdf"
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, axes

def center_per_dataset(lc: AGNLC, y: np.ndarray) -> np.ndarray:
    """Subtract the median of each data set (along the last axis), so that only the variability is left."""
    y = np.array(y, dtype=float, copy=True)
    for k in range(len(lc.dataset_names)):
        sel = lc.dataset_idx == k
        y[..., sel] -= np.median(y[..., sel], axis=-1, keepdims=True)
    return y

def running_median(y: np.ndarray, window: int) -> np.ndarray:
    """Running median over `window` neighbouring points (edges padded with the edge value)."""
    half = window // 2
    padded = np.pad(y, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)

def prior_params(lc: AGNLC, model: str, n: int, seed: int) -> list:
    """n parameter dicts drawn from the prior."""
    rng = np.random.default_rng(seed)
    names = lc.theta_names(model)
    return [dict(zip(names, lc.prior_transform(rng.uniform(size=len(names)), model))) for _ in range(n)]


def posterior_params(lc: AGNLC, model: str, n: int, seed: int, result_seed: int = 42) -> list:
    """n parameter dicts drawn (with replacement) from the saved posterior samples of a fit."""
    posterior = pd.read_csv(get_result_path(lc, result_seed) / f"{model}_posterior.csv")
    rows = np.random.default_rng(seed).choice(len(posterior), n, replace=True)
    return posterior.iloc[rows].to_dict("records")


def predictive_draws(lc: AGNLC, model: str, params: list, seed: int) -> np.ndarray:
    """One simulated data set per parameter dict, at the observation times of lc and incl. white noise.
    The offsets m are left out (deviations from the mean magnitude). Shape (len(params), lc.n)."""
    rng = np.random.default_rng(seed)
    draws = np.empty((len(params), lc.n))
    for i, p in enumerate(params):
        C = lc.covariance(p, model)                    # red noise (x QPO) + white noise (nu sigma)^2
        mean = mean_function(lc.t, p, model, 0.0)      # sine only (zero for models without sine)
        draws[i] = mean + np.linalg.cholesky(C) @ rng.standard_normal(lc.n)
    return draws


def curve_draws(lc: AGNLC, model: str, params: list, seed: int, n_grid: int = 400, jitter: float = 1e-8):
    """Smooth light curves on a regular time grid (red noise (x QPO) + sine, no white noise), one per parameter dict.
    Each curve is shifted to median 0. Returns (t_grid, curves)."""
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(lc.t.min(), lc.t.max(), n_grid)
    lag = np.abs(t_grid[:, None] - t_grid[None, :])
    curves = np.empty((len(params), n_grid))
    for i, p in enumerate(params):
        K = red_noise_kernel(lag, p, model)
        K[np.diag_indices_from(K)] += jitter * K[0, 0]          # numerical stability for smooth kernels
        f = mean_function(t_grid, p, model, 0.0) + np.linalg.cholesky(K) @ rng.standard_normal(n_grid)
        curves[i] = f - np.median(f)
    return t_grid, curves


def hist_vs_data(ax, sim: np.ndarray, obs: float, xlabel: str, title: str, log: bool = False) -> float:
    """Histogram of a test statistic over the simulations, with the data value marked.
    Returns the fraction of simulations with a value >= the data (predictive p-value)."""
    bins = np.logspace(np.log10(sim.min()), np.log10(sim.max()), 40) if log else 40
    ax.hist(sim, bins=bins, color="#a9b8c7")
    ax.axvline(obs, color=INK, lw=2.5)
    ax.text(obs, 0.97, " data", transform=ax.get_xaxis_transform(), va="top", color=INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))   # ticks at 0.01, 0.03, 0.1, 0.3, 1, ...
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    frac = float((sim >= obs).mean())
    ax.set_title(f"{title}\n{frac:.0%} of simulations reach the data", fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Simulations")
    return frac


def plot_predictive(lc: AGNLC, model="red", kind="posterior", n_sim=2000, n_examples=2, smooth=15, seed=1,
                    result_seed=42, period_range=(0.3, 10.0), outfile=None, show=True):
    """Prior (kind="prior") or posterior (kind="posterior") predictive check.
    Left: the data on top of the range of data sets simulated from the model (real times, incl. noise),
          plus a few typical smooth light curves (without measurement noise).
    Right: two test statistics of every simulated data set vs. the data:
           scatter (std) and the highest Lomb-Scargle peak for periods in period_range [yr]."""
    if kind == "prior":
        params = prior_params(lc, model, n_sim, seed)
    elif kind == "posterior":
        params = posterior_params(lc, model, n_sim, seed, result_seed)
    else:
        raise ValueError("kind must be 'prior' or 'posterior'.")

    dm_obs = center_per_dataset(lc, lc.y)
    sims = center_per_dataset(lc, predictive_draws(lc, model, params, seed + 1))

    # test statistics: scatter and highest periodogram peak
    freq = np.linspace(1 / period_range[1], 1 / period_range[0], 2000)
    power_obs = LombScargle(lc.t, dm_obs, lc.dy).power(freq)
    peak_obs, period_obs = power_obs.max(), 1 / freq[np.argmax(power_obs)]
    peak_sim = np.array([LombScargle(lc.t, s, lc.dy).power(freq).max() for s in sims])
    std_obs, std_sim = dm_obs.std(), sims.std(axis=1)

    # typical example curves: random picks among the middle 50% in scatter
    t_grid, curves = curve_draws(lc, model, params[:400], seed + 2)
    s = curves.std(axis=1)
    typical = np.flatnonzero((s > np.quantile(s, 0.25)) & (s < np.quantile(s, 0.75)))
    examples = np.random.default_rng(seed + 3).choice(typical, n_examples, replace=False)

    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], hspace=0.75, wspace=0.25)
    ax_lc = fig.add_subplot(gs[:, 0])
    ax_std, ax_peak = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    # left: range of simulated data sets (lightly smoothed), example curves, data on top
    q05, q25, q75, q95 = (running_median(q, smooth) for q in np.quantile(sims, [0.05, 0.25, 0.75, 0.95], axis=0))
    ax_lc.fill_between(lc.t, q05, q95, color="#d5dde5", lw=0, label="90% of simulated data")
    ax_lc.fill_between(lc.t, q25, q75, color="#a9b8c7", lw=0, label="50% of simulated data")
    for j, i in enumerate(examples):
        ax_lc.plot(t_grid, curves[i], color=DRAW_COLORS[j % len(DRAW_COLORS)], lw=1.2,
                   label=f"{kind} light curve, example {j + 1}")
    ax_lc.errorbar(lc.t, dm_obs, yerr=lc.dy, fmt=".", color=INK, ms=3, elinewidth=0.6, label=f"data ({lc.name})")
    lim = 1.15 * max(np.abs(q05).max(), np.abs(q95).max(), np.abs(dm_obs).max())
    ax_lc.set_ylim(lim, -lim)                  # inverted: brighter is up
    ax_lc.set_xlabel("Years since first observation")
    ax_lc.set_ylabel(r"$\Delta m$ [mag]")
    ax_lc.set_title(f"Data vs. light curves simulated from the {kind} (model {model}, {'+'.join(lc.dataset_names)})", fontsize=11)
    ax_lc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)

    # right: test statistics
    p_std = hist_vs_data(ax_std, std_sim, std_obs, "std of the light curve [mag]", "Scatter", log=True)
    p_peak = hist_vs_data(ax_peak, peak_sim, peak_obs, "highest Lomb-Scargle power",
                          f"Highest periodogram peak (data: {period_obs:.1f} yr)")

    print(f"{kind} predictive, {lc.name}, {model}: std data = {std_obs:.3f} mag (p = {p_std:.2f}), "
          f"LS peak data = {peak_obs:.2f} at {period_obs:.2f} yr (p = {p_peak:.2f})")

    if outfile is None:
        outfile = PROJECT_ROOT.parent / "presentation" / "figures" / f"{kind}_predictive_{lc.name}_{'+'.join(lc.dataset_names)}_{model}.pdf"
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, (ax_lc, ax_std, ax_peak)


def plot_prior_predictive(lc: AGNLC, model="red", **kwargs):
    return plot_predictive(lc, model, kind="prior", **kwargs)


def plot_posterior_predictive(lc: AGNLC, model="red", **kwargs):
    return plot_predictive(lc, model, kind="posterior", **kwargs)

def plot_lnB_scatter(B: pd.DataFrame, x_data="ztf_g", y_data="ztf_g+gaiadr4_G",
                     comparisons=("red_sine/red", "red_qpo/red"), seed=42, label_x=2.0, label_y=1.0,
                     outfile=None, show=True):
    """ln B with the short data set (x) against ln B with the longer one (y), one point per object.
    Labelled: objects with ln B > label_x on the short data set or ln B > label_y on the long one."""
    B = B[B["seed"] == seed]
    names = {"red_sine/red": "sine vs. red noise", "red_qpo/red": "QPO vs. red noise",
         "drw/red": "DRW vs. red noise", "drw_sine/drw": "DRW + sine vs. DRW",
         "drw_qpo/drw": "DRW × QPO vs. DRW"}
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    lim = [-5, 5.5]
    ax.axvspan(-1, 1, color="0.92", zorder=0)               # |ln B| < 1: not worth more than a bare mention
    ax.axhspan(-1, 1, color="0.92", zorder=0)
    for v in (3, -3):
        ax.axvline(v, color="0.6", ls="--", lw=0.8)
        ax.axhline(v, color="0.6", ls="--", lw=0.8)
    ax.plot(lim, lim, color="0.6", lw=0.8)                  # no change
    ax.text(3.1, lim[0] + 0.2, "strong", color="0.5", fontsize=8)
    ax.text(lim[1] - 0.1, 3.1, "strong", color="0.5", fontsize=8, ha="right")

    for k, comp in enumerate(comparisons):
        wide = B.pivot(index="target", columns="datasets", values=comp)
        if x_data not in wide or y_data not in wide:
            continue
        both = wide[[x_data, y_data]].dropna()
        x, y = both[x_data].clip(*lim), both[y_data].clip(*lim)
        ax.scatter(x, y, s=28, marker=markers[k], color=DRAW_COLORS[k], alpha=0.85,
                   edgecolor="white", lw=0.5, label=f"{names.get(comp, comp)} ({len(both)})", zorder=3)
        for target, xi, yi in zip(both.index, x, y):
            if xi > label_x or yi > label_y:
                ax.annotate(target.split("+")[0].split("-")[0], (xi, yi), xytext=(4, 3 if k == 0 else -9),
                            textcoords="offset points", fontsize=7, color=DRAW_COLORS[k])

    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(rf"$\ln B$ ({x_data.replace('_', ' ')})")
    ax.set_ylabel(rf"$\ln B$ ({y_data.replace('_', ' ').replace('+', ' + ')})")
    ax.legend(loc="upper left", fontsize=8)

    if outfile is None:
        outfile = PROJECT_ROOT.parent / "presentation" / "figures" / f"lnB_scatter_{x_data}_vs_{y_data}.pdf"
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig