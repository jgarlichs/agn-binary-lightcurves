# AGNLC class and functions
import numpy as np
from scipy.linalg import cho_factor, cho_solve

# different hypothesis models
MODELS = ("red", "red_sine", "red_qpo", "drw", "drw_sine", "red_qpo_sine")

PRIOR_RANGES = {
    "nu": (0.1, 2.0),
    "log_sigmahat2": (-6.0, 0.0),
    "log_tau0": (-4.0, 4.0),
    "gamma": (0.05, 2.0),
    "A": (0.0, 0.5),
    "phi": (0.0, 2 * np.pi),
    "T0": (0.3, 10.0),
    "Tq": (0.3, 10.0)
}

def red_noise_kernel(tau: np.ndarray, p: dict, model: str):
    """ Red-noise (x QPO) covariance for time lags tau"""
    tau0 = np.exp(p["log_tau0"])
    sigmahat2 = np.exp(p["log_sigmahat2"])
    gamma = 1.0 if model.startswith("drw") else p["gamma"]

    K = 0.5 * sigmahat2 * tau0 * np.exp(-(tau / tau0)**gamma)

    if "qpo" in model:
        K *= np.cos(2 * np.pi * tau / p["Tq"])
    return K

def mean_function(t: np.ndarray, p: dict, model: str, m=None):
    """Deterministic part of the model at times t: offset m ( + sine).
    m is a scalar or one value per entry of t. Default: p["m"] (signle data set)."""
    if m is None:
        m = p["m"]
    mean = np.zeros(len(t)) + m
    if "sine" in model:
        mean += p["A"] * np.sin(2 * np.pi * t / p["T0"] + p["phi"])

    return mean

def dataset_param_names(prefix: str, dataset_names) -> list:
    """Names of parameter that exists once per data set.
    One data set: ["m"]. Several: ["m_ztf_g", "m_gaia_G"] in the order of dataset_names."""
    if len(dataset_names) == 1:
        return [prefix]
    return [f"{prefix}_{name}" for name in dataset_names]

def theta_names(model: str, dataset_names=("ztf_g",)):
    if model not in MODELS:
        raise ValueError(f"Unknown model.")
    # offset m and white-noise scaling nu: one per data set
    names = dataset_param_names("m", dataset_names) + dataset_param_names("nu", dataset_names)
    # red noise and periodic signal: shared by all data sets (one AGN)
    names += ["log_sigmahat2", "log_tau0"]
    if not model.startswith("drw"):
        names.append("gamma")
    if "sine" in model:
        names.extend(["A", "phi", "T0"])
    if "qpo" in model:
        names.append("Tq")
    return names

class AGNLC:
    def __init__(self, name: str, t_mjd: np.ndarray, 
                 mag: np.ndarray, magerr: np.ndarray, 
                 filter_settings: dict | None = None,
                 dataset_idx: np.ndarray | None = None,
                 dataset_names: tuple = ("ztf_g",)
                 ):
        t_mjd = np.asarray(t_mjd, dtype=float)
        self.y = np.asarray(mag, dtype=float)
        self.dy = np.asarray(magerr, dtype=float)
        self.name = name

        # ensure correct data points
        if not (t_mjd.shape == self.y.shape == self.dy.shape):
            raise ValueError("time, mag and magerr must be same shape.")
        if t_mjd.ndim != 1 or len(t_mjd) < 5:
            raise ValueError("Need at least five 1D data points.")
        if not (np.all(np.isfinite(t_mjd)) and np.all(np.isfinite(self.y)) and np.all(np.isfinite(self.dy))):
            raise ValueError("All lightcurve values must be finite.")

        self.t = (t_mjd - min(t_mjd)) / 365.25
        self.tau = np.abs(self.t[:, None] - self.t[None, :])
        self.diag = np.diag_indices(len(self.t))
        self.n = len(self.t)

        # data sets (survey + band): their names, and for every point its position in dataset_names
        self.dataset_names = tuple(dataset_names)
        if dataset_idx is None:
            dataset_idx = np.zeros(self.n, dtype=int)
        self.dataset_idx = np.asarray(dataset_idx, dtype=int)

        if self.dataset_idx.shape != self.y.shape:
            raise ValueError("dataset_idx needs one entry per data point.")
        if len(set(dataset_names)) != len(self.dataset_names):
            raise ValueError("dataset_names must be unique.")
        if self.dataset_idx.min() < 0 or self.dataset_idx.max() >= len(self.dataset_names):
            raise ValueError("dataset_idx must contain positions in dataset_names")
        if np.any(np.bincount(self.dataset_idx, minlength=len(self.dataset_names)) == 0):
            raise ValueError("Every data set needs at least one data point.")

        # prior ranges: shared parameters from PRIOR_RANGES, m and nu once per data set
        self.prior_ranges = dict(PRIOR_RANGES)
        m_names = dataset_param_names("m", self.dataset_names)
        nu_names = dataset_param_names("nu", self.dataset_names)
        for k in range(len(self.dataset_names)):
            median = float(np.median(self.y[self.dataset_idx == k]))
            self.prior_ranges[m_names[k]] = (median - 1, median + 1)
            self.prior_ranges[nu_names[k]] = PRIOR_RANGES["nu"]

        # store filter settings
        self.filter_settings = filter_settings

    def theta_names(self, model:str):
        return theta_names(model, self.dataset_names)

    def per_point(self, p: dict, prefix: str) -> np.ndarray:
        """Value of a per-data-set parameter ("m" or "nu") at every data point."""
        values = np.array([p[name] for name in dataset_param_names(prefix, self.dataset_names)])
        return values[self.dataset_idx]

    def prior_transform(self, u: np.ndarray, model: str):
        names = self.theta_names(model)
        r = self.prior_ranges
        return np.array([r[k][0] + (r[k][1] - r[k][0]) * v for k, v in zip(names, u)], dtype=float)

    def covariance(self, p: dict, model: str):
        C = red_noise_kernel(self.tau, p, model)
        # white noise of measurement
        C[self.diag] += (self.per_point(p, "nu") * self.dy)**2
        return C
    
    def loglikelihood(self, theta: np.ndarray, model: str):

        p = dict(zip(self.theta_names(model), theta))

        C = self.covariance(p, model)
        residual = self.y - mean_function(self.t, p, model, m=self.per_point(p, "m"))
    
        # calculate the Cholesky decomposition to evaluate the inverse and ln|C|
        chol = cho_factor(C, lower=True, check_finite=False)
        alpha = cho_solve(chol, residual, check_finite=False)
    
        logdet = 2 * np.log(np.diag(chol[0])).sum()
        return float(-0.5 * (residual @ alpha + logdet + self.n * np.log(2 * np.pi)))