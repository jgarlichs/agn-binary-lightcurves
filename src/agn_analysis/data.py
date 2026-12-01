
import numpy as np
import pandas as pd
from pathlib import Path
from .model import AGNLC
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIGHTCURVES_PATH = PROJECT_ROOT.parent / "data" / "lightcurves"

def get_data_path(name: str, survey: str):
    survey_path = LIGHTCURVES_PATH / survey
    if not survey_path.is_dir():
        raise ValueError(f"No lightcurve data for {survey} downloaded.")
    path = survey_path / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"No {survey} light curve for {name}.")
    return path    

def outlier_mask(t_days, y, dy, window=30.0, threshold=5.0, min_neighbours=5):
    """
    Flag outliers relative to running median.
    """
    n = len(t_days)
    local_median = np.full(n, np.nan)
    for i in range(n):
        in_window = np.abs(t_days - t_days[i]) <= window
        in_window[i] = False                # leave point itself out
        if in_window.sum() >= min_neighbours:
            local_median[i] = np.median(y[in_window])
        
    has_ref = np.isfinite(local_median)
    if not has_ref.any():                   # no point has enough neighbours (sparse data): keep all
        return np.ones(n, dtype=bool)
    
    z = (y - local_median)/dy

    z_ref = z[has_ref]
    centre = np.median(z_ref)
    mad = np.median(np.abs(z_ref - centre))
    z = (z - centre) / (1.4826 * mad)

    keep = np.ones(n, dtype=bool)
    keep[has_ref] = np.abs(z[has_ref]) <= threshold
    return keep

def read_ztf(name, filtercode="zg", mask_outliers=True, window=30.0, threshold=5.0, min_neighbours=5):
    print(f"Reading ZTF data for {name}.")
    if filtercode not in ["zg", "zr", "zi"]:
            raise ValueError("Choose a filtercode for ZTF between zg, zr or zi.")
    
    df = pd.read_csv(get_data_path(name, "ztf"))
    correct_filtercode = df["filtercode"] == filtercode

    time_col = "mjd"
    mag_col = "mag"
    err_col = "magerr"

    df = df.loc[correct_filtercode]
    counts = df["oid"].value_counts()
    oid = counts.index[0]
    mask = df["oid"] == oid
    df = df.loc[mask]
    
    df = df[[time_col, mag_col, err_col]].apply(pd.to_numeric)
    df = df.sort_values(time_col)
    good = np.isfinite(df.to_numpy()).all(axis=1)
    df = df.loc[good]
    
    if mask_outliers:
        keep = outlier_mask(df[time_col].to_numpy(), df[mag_col].to_numpy(), df[err_col].to_numpy(), window=window, threshold=threshold, min_neighbours=min_neighbours)
        print(f"\tOutlier clipping removed {(~keep).sum()} of {len(keep)} points.")
        df = df.loc[keep]
    
    print(f"\tLoaded {len(df)} valid observations of {name} using survey ZTF in band {filtercode}.")
    
    filter_settings_ztf = {
        "oid": int(oid),
        "filtercode": filtercode,
        "outlier_mask": mask_outliers,
        "clipping": {"window": window, "threshold": threshold, "min_neighbours": min_neighbours, "removed_points": int((~keep).sum())} if mask_outliers else None,
    }

    dataset_name = f"ztf_{filtercode[1]}"

    return dataset_name, df, filter_settings_ztf


def read_gaia(name, band="G", drop_noisy=False, mask_outliers=True, window=30.0, threshold=5.0, min_neighbours=5):
    print(f"Reading Gaia data for {name}.")

    if band not in ["G"]:
        raise ValueError("Only band G is currently available.")

    df = pd.read_csv(get_data_path(name, "gaia_dr3"), dtype={"source_id": "string"})

    time_col = "mjd"
    mag_col = "mag"
    err_col = "magerr"

    source_ids = df["source_id"].unique()

    if len(source_ids) != 1:
        raise ValueError(f"Expected one Gaia source in the file of {name}, found {len(source_ids)}.")
    source_id = str(source_ids[0])

    # always drop variability_reject == 1
    keep = df["variability_reject"] == 0
    print(f"\tRemoved {(~keep).sum()} variability_reject data points.")
    df = df.loc[keep]
    variability_rejected = int((~keep).sum())

    if drop_noisy:
        keep = df["noisy"] == 0
        print(f"\tRemoved {(~keep).sum()} noisy data points.")
        df = df.loc[keep]
        noisy_rejected = int((~keep).sum())

    df = df[[time_col, mag_col, err_col]].apply(pd.to_numeric)
    df = df.sort_values(time_col)
    good = np.isfinite(df.to_numpy()).all(axis=1)
    df = df.loc[good]
    
    if mask_outliers:
        keep = outlier_mask(df[time_col].to_numpy(), df[mag_col].to_numpy(), df[err_col].to_numpy(), window=window, threshold=threshold, min_neighbours=min_neighbours)
        print(f"\tOutlier clipping removed {(~keep).sum()} of {len(keep)} points.")
        df = df.loc[keep]
        
    print(f"\tLoaded {len(df)} valid observations of {name} using survey Gaia in band {band}.")
        
    filter_settings_gaia = {
        "source_id": source_id,
        "band": band,
        "outlier_mask": mask_outliers,
        "clipping": {"window": window, "threshold": threshold, "min_neighbours": min_neighbours, "removed_points": int((~keep).sum())} if mask_outliers else None,
        "noisy_removed": noisy_rejected if drop_noisy else None,
        "variability_removed": variability_rejected
    }

    dataset_name = f"gaia_{band}"
    return dataset_name, df, filter_settings_gaia
    
def combine(name, parts):
    """Join several data sets of on object into one AGNLC."""
    if len(parts) == 0:
        raise ValueError("combine needs at least one data set.")

    dataset_names = []
    tables = []
    filter_settings = {}

    for k, (dataset_name, df, settings) in enumerate(parts):
        tables.append(df.assign(dataset=k))
        dataset_names.append(dataset_name)
        filter_settings[dataset_name] = settings

    # one table for all data sets, sorted by time
    df_all = pd.concat(tables, ignore_index=True).sort_values("mjd", kind="stable")
    print(f"Combined {len(df_all)} observations of {name} from {', '.join(dataset_names)}.")

    return AGNLC(name, df_all["mjd"].to_numpy(), df_all["mag"].to_numpy(), df_all["magerr"].to_numpy(),
                 filter_settings, dataset_idx=df_all["dataset"].to_numpy(), dataset_names=tuple(dataset_names))


def load_lc(name: str, surveys=("ztf",), bands=("zg",), mask_outliers: bool = True, drop_noisy: bool = False,
            window: float = 30.0, threshold: float = 5.0, min_neighbours: int = 5):

    if not isinstance(name, str):
        raise TypeError(f"name must be the target name as a string (e.g. path.stem), not {type(name).__name__}.")

    parts = []
    for survey, band in zip(surveys, bands, strict=True):   # strict: error if the lists differ in length
        if survey == "ztf":
            parts.append(read_ztf(name, filtercode=band, mask_outliers=mask_outliers, window=window, threshold=threshold, min_neighbours=min_neighbours))
        elif survey == "gaia_dr3":
            parts.append(read_gaia(name, band=band, drop_noisy=drop_noisy, mask_outliers=mask_outliers, window=window, threshold=threshold, min_neighbours=min_neighbours))
        else:
            raise ValueError(f"Unknown survey '{survey}'. Choose from 'ztf' and 'gaia_dr3'.")

    return combine(name, parts)