import numpy as np
from pathlib import Path
import pandas as pd
import json
import dynesty
from dynesty.utils import resample_equal
PROJECT_ROOT = Path(__file__).resolve().parents[1]
from .model import AGNLC


def fit_model(lc: AGNLC, model: str, nlive: int, maxbatch: int, seed: int, print_progress: bool = True):
    names = lc.theta_names(model)

    def transform(u):
        return lc.prior_transform(u, model)
    def logl(theta):
        return lc.loglikelihood(theta, model)

    # sampler settings
    periodic = names.index("phi") if "phi" in names else None
    bound = "multi"
    sample = "rwalk"
    nlive_batch = max(50, nlive // 2)
    dlogz_init = 0.01
    wt_kwargs = {"pfrac": 0.4}

    sampler = dynesty.DynamicNestedSampler(logl, transform, ndim=len(names), nlive=nlive, bound=bound, sample=sample, rstate=np.random.default_rng(seed), periodic=periodic)

    sampler.run_nested(nlive_init=nlive, nlive_batch=nlive_batch, dlogz_init=dlogz_init, maxbatch=maxbatch, print_progress=print_progress, wt_kwargs=wt_kwargs)

    result = sampler.results

    weights = np.exp(result.logwt - result.logz[-1])
    weights /= weights.sum()

    posterior = resample_equal(result.samples, weights, rstate=np.random.default_rng(seed + 1))

    outdir = get_result_path(lc, seed)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(posterior, columns=names).to_csv(outdir / f"{model}_posterior.csv", index=False)

    summaries = {}
    posterior_medians = {}
    for j, name in enumerate(names):
        q16, q50, q84 = [float(v) for v in np.percentile(posterior[:, j], [16, 50, 84])]
        summaries[name] = [q16, q50, q84]
        posterior_medians[name] = q50


    # Best likelihood value among nested-sampling points
    best_index = int(np.argmax(result.logl))
    maximum_likelihood_sample = {
        "parameters": {
            name: float(result.samples[best_index, j])
            for j, name in enumerate(names)
        },
        "lnL": float(result.logl[best_index])
    }

    model_result = {
        "name": lc.name,
        "model": model,
        "lnZ": float(result.logz[-1]),
        "lnZ_err": float(result.logzerr[-1]),
        "parameters": names,
        "posterior_medians": posterior_medians,
        "quantiles_16_50_84": summaries,
        "maximum_likelihood_sample": maximum_likelihood_sample,
        "n_likelihood_evaluations": int(result.ncall.sum()),
        "n_posterior_samples": int(len(posterior)),
        "sampler_settings": {
            "nlive": int(nlive), "maxbatch": int(maxbatch), "seed": int(seed), "periodic": periodic, "bound": bound, "sample": sample, "nlive_batch": nlive_batch, "dlogz_init": dlogz_init, "wt_kwargs": wt_kwargs
        },
        "prior_ranges": {
            name: [float(v) for v in lc.prior_ranges[name]]
            for name in names
        },
        "filter_settings": lc.filter_settings,
    }

    (outdir / f"{model}_results.json").write_text(json.dumps(model_result, indent=2), encoding="utf-8")

    np.savez_compressed(
        outdir / f"{model}_nested_samples.npz",
        samples=result.samples,
        logl = result.logl,
        logwt = result.logwt,
        logz = result.logz,
        logzerr = result.logzerr,
        weights = weights,
        ncall = result.ncall,
        parameter_names = np.array(names)
    )
    return model_result

def read_result_json(lc: AGNLC, model: str, seed: int):
    RESULTS_PATH = get_result_path(lc, seed) / f"{model}_results.json"
    result = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return result

def get_result_path(lc: AGNLC, seed: int) -> Path:
    """data/results/<name>/<data sets>/seed<seed>"""
    dataset_label = "+".join(lc.dataset_names)
    return PROJECT_ROOT.parent / "data" / "results" / lc.name / dataset_label / f"seed{seed}"

def collect_results(seed: int | None = None, drop_dr3: bool = True, save: bool = True) -> pd.DataFrame:
    """One row per fit from data/results/<target>/<data sets>/seed<seed>/<model>_results.json.
    seed=None: all seeds. drop_dr3: leave out the old Gaia dr3 fits."""
    results_dir = PROJECT_ROOT.parent / "data" / "results"
    rows = []
    for file in sorted(results_dir.glob("*/*/seed*/*_results.json")):
        target, datasets, seed_dir = file.parts[-4:-1]
        file_seed = int(seed_dir.removeprefix("seed"))
        if seed is not None and file_seed != seed:
            continue
        if drop_dr3 and "gaia_G" in datasets.split("+"):
            continue
        result = json.loads(file.read_text(encoding="utf-8"))
        row = {"target": target, "datasets": datasets, "model": result["model"], "seed": file_seed, "lnZ": result["lnZ"], "lnZ_err": result["lnZ_err"]}
        q = result["quantiles_16_50_84"]
        for p in ("gamma", "A", "T0", "Tq"):
            row[p] = q[p][1] if p in q else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(results_dir / "all_results.csv", index=False)
    return df

def bayes_factors(df: pd.DataFrame, pairs=(("red_sine", "red"), ("red_qpo", "red"), ("drw", "red"), ("drw_sine", "drw"), ("drw_qpo", "drw"))) -> pd.DataFrame:
    """ln B = lnZ(a) - lnZ(b) for every (target, data sets, seed); column 'a/b' plus 'a/b_err'."""
    lnZ = df.pivot_table(index=["target", "datasets", "seed"], columns="model", values="lnZ")
    err = df.pivot_table(index=["target", "datasets", "seed"], columns="model", values="lnZ_err")
    out = pd.DataFrame(index=lnZ.index)
    for a, b in pairs:
        if a in lnZ and b in lnZ:
            out[f"{a}/{b}"] = lnZ[a] - lnZ[b]
            out[f"{a}/{b}_err"] = np.hypot(err[a], err[b])
    return out.reset_index()