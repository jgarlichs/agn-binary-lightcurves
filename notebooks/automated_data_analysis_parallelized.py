# data analysis loop for given binary candidates
# lightcurve data needs to be downloaded in advance (see import_data.ipynb, import_gaia.ipynb, import_crts.ipynb)

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
from agn_analysis.data import load_lc
from agn_analysis.fitting import fit_model, get_result_path, read_result_json
from agn_analysis.plotting import plot_corner, plot_fitted_model

SCRIPT_DIR = Path(__file__).resolve().parent
LIGHTCURVE_PATH = SCRIPT_DIR.parent / "data" / "lightcurves" / "ztf"
RESULTS_PATH = SCRIPT_DIR.parent / "data" / "results"

OBJECTS = ["J141425+171811", "QNZ3_54", "J133654+171040", "J122616+504205", "J092911+203708", "J152157+181018"] # list of objects to analyse (None if all)

MODELS = ["red", "red_sine", "drw", "drw_sine", "red_qpo", "red_qpo_sine"]  # list of models used

# data combinations (surveys, bands) to fit; tuples so they can be part of a dict key
# keep ZTF first (reference system) and the order ztf -> gaia_dr4 -> crts (sets the result folder name)
CONFIGS = [
    (("crts",), ("V",)),
    (("crts", "gaia_dr4"), ("V", "G")),
    (("ztf", "gaia_dr4", "crts"), ("zg", "G", "V")),
    (("ztf", "crts"), ("zg", "V")),
]

NLIVE = 500
BATCHES = 5
SEEDS = [42]   # one fit per seed; results go to .../seed<seed>, existing fits are skipped

OVERWRITE = False
N_WOKRERS = 12
MAKE_PLOTS = True
CRTS_BIN_NIGHTLY = False
CRTS_PER_TELESCOPE = True   # one CRTS data set (own m and nu) per Catalina telescope; False: all combined
SUMMARY_NAME = "summary_foustoul_top6_unbinnend.csv"


def config_label(surveys: tuple) -> str:
    return "+".join(surveys)


def run_fit(path: Path, model: str, surveys: tuple, bands: tuple, seed: int) -> dict:
    """ Load one lightcurve with one data combination, fit one model with one seed, save results and plots.
    Runs inside a worker process and returns a small summary dict."""

    start = time.perf_counter()
    summary = {"target": path.stem, "config": config_label(surveys), "model": model, "seed": seed}
    try:
        lc = load_lc(path.stem, surveys, bands, crts_bin_nightly=CRTS_BIN_NIGHTLY, crts_per_telescope=CRTS_PER_TELESCOPE)
        summary.update(datasets="+".join(lc.dataset_names), n=lc.n)

        result_file = get_result_path(lc, seed) / f"{model}_results.json"
        if not OVERWRITE and result_file.exists():
            result = read_result_json(lc, model, seed)      # existing fit: only read lnZ
            summary["status"] = "skipped"
        else:
            result = fit_model(lc, model, NLIVE, BATCHES, seed, print_progress=False)
            if MAKE_PLOTS:
                plot_fitted_model(lc, result, show=False)
                plot_corner(lc, model, seed, show=False)
            summary["status"] = "ok"
        summary.update(lnZ=result["lnZ"], lnZ_err=result["lnZ_err"])
    except Exception:
        summary.update(status="failed", error=traceback.format_exc(limit=3))

    summary["minutes"] = round((time.perf_counter() - start) / 60, 2)
    return summary


def light_curve_size(path: Path, surveys: tuple, bands: tuple):
    """Number of points after cleaning, used to start the longest fits first.
    None if one of the data sets does not exist for this object (e.g. no CRTS data)."""
    try:
        return load_lc(path.stem, surveys, bands, crts_bin_nightly=CRTS_BIN_NIGHTLY, crts_per_telescope=CRTS_PER_TELESCOPE).n
    except FileNotFoundError:
        return None


def main():
    if OBJECTS is None:
        files = sorted(LIGHTCURVE_PATH.glob("*.csv"))
    else:
        files = [p for name in OBJECTS for p in LIGHTCURVE_PATH.glob(f"*{name}*.csv")]
    if not files:
        raise SystemExit(f"No lightcurves found in {LIGHTCURVE_PATH} for {OBJECTS}.")

    # size of every (object, config); None if a data set is missing
    sizes = {(f, config): light_curve_size(f, *config) for f in files for config in CONFIGS}
    for (f, (surveys, _)), size in sizes.items():
        if size is None:
            print(f"Skipping {f.stem} with {config_label(surveys)}: data set missing.")

    # one job per (object, config, model, seed), largest lc first
    jobs = [(f, config, m, seed) for (f, config), size in sizes.items() if size is not None
            for m in MODELS for seed in SEEDS]
    jobs.sort(key=lambda job: sizes[(job[0], job[1])], reverse=True)

    print(f"Running {len(jobs)} fits on {N_WOKRERS} workers.")

    summaries = []
    with ProcessPoolExecutor(max_workers=N_WOKRERS) as pool:
        futures = [pool.submit(run_fit, f, m, *config, seed) for f, config, m, seed in jobs]
        for k, fut in enumerate(as_completed(futures), start=1):
            s = fut.result()
            summaries.append(s)
            if s["status"] == "failed":
                info = "failed"
            else:
                info = f"{s['status']}, lnZ = {s['lnZ']:.2f} ± {s['lnZ_err']:.2f}"
            print(f"[{k}/{len(jobs)}] {s['target']} / {s['config']} / {s['model']} / seed {s['seed']}: {info} ({s['minutes']} min)")
            if s["status"] == "failed":
                print(s["error"])

    summary = pd.DataFrame(summaries).sort_values(["target", "config", "model", "seed"])
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    summary_file = RESULTS_PATH / SUMMARY_NAME
    summary.to_csv(summary_file, index=False)
    print(f"Done. Summary written to {summary_file}")

if __name__ == "__main__":
    main()