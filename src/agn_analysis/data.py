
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

def outlier_mask(t_days, y, dy, window=30.0, threshold=5.0, min_neighbours=5, min_ref=5):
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
    if has_ref.sum() < min_ref:                   # too few points with a reference for a robust scale
        return np.ones(n, dtype=bool)
    
    z = (y - local_median)/dy

    z_ref = z[has_ref]
    centre = np.median(z_ref)
    mad = np.median(np.abs(z_ref - centre))
    if mad == 0:
        return np.ones(n, dtype=bool)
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


def read_gaia(name, band="G", release="dr3", drop_noisy=False, min_n_obs=1, mask_outliers=True,
              window=30.0, threshold=5.0, min_neighbours=5):
    """Gaia epoch photometry from data/lightcurves/gaia_<release>/<name>.csv.
    release="dr3": 2014.6-2017.4, points rejected by the variability pipeline are always dropped.
    release="dr4": 2014.6-2020.0, optional cut on the number of CCD observations per transit (min_n_obs).
    The two releases get different data-set names (gaia_G, gaiadr4_G): different calibration, different result folders."""
    print(f"Reading Gaia {release.upper()} data for {name}.")

    if band not in ["G"]:
        raise ValueError("Only band G is currently available.")
    if release not in ["dr3", "dr4"]:
        raise ValueError("release must be 'dr3' or 'dr4'.")

    df = pd.read_csv(get_data_path(name, f"gaia_{release}"), dtype={"source_id": "string"})

    time_col = "mjd"
    mag_col = "mag"
    err_col = "magerr"

    source_ids = df["source_id"].unique()
    if len(source_ids) != 1:
        raise ValueError(f"Expected one Gaia source in the file of {name}, found {len(source_ids)}.")
    filter_settings_gaia = {"release": release, "source_id": str(source_ids[0]), "band": band}

    if release == "dr3":
        # always drop variability_reject == 1
        keep = df["variability_reject"] == 0
        print(f"\tRemoved {(~keep).sum()} variability_reject data points.")
        df = df.loc[keep]
        filter_settings_gaia["variability_removed"] = int((~keep).sum())

        if drop_noisy:
            keep = df["noisy"] == 0
            print(f"\tRemoved {(~keep).sum()} noisy data points.")
            df = df.loc[keep]
        filter_settings_gaia["noisy_removed"] = int((~keep).sum()) if drop_noisy else None
    else:
        # DR4 has no variability_reject column; transits with few CCD observations can be dropped
        keep = df["n_obs"] >= min_n_obs
        print(f"\tRemoved {(~keep).sum()} transits with fewer than {min_n_obs} CCD observations.")
        df = df.loc[keep]
        filter_settings_gaia["min_n_obs"] = min_n_obs
        filter_settings_gaia["n_obs_removed"] = int((~keep).sum())

    df = df[[time_col, mag_col, err_col]].apply(pd.to_numeric)
    df = df.sort_values(time_col)
    good = np.isfinite(df.to_numpy()).all(axis=1)
    df = df.loc[good]

    if mask_outliers:
        keep = outlier_mask(df[time_col].to_numpy(), df[mag_col].to_numpy(), df[err_col].to_numpy(), window=window, threshold=threshold, min_neighbours=min_neighbours)
        print(f"\tOutlier clipping removed {(~keep).sum()} of {len(keep)} points.")
        df = df.loc[keep]

    print(f"\tLoaded {len(df)} valid observations of {name} using Gaia {release.upper()} in band {band}.")

    filter_settings_gaia["outlier_mask"] = mask_outliers
    filter_settings_gaia["clipping"] = {"window": window, "threshold": threshold, "min_neighbours": min_neighbours, "removed_points": int((~keep).sum())} if mask_outliers else None

    # DR3 keeps its old name, so existing result folders (ztf_g+gaia_G) stay valid
    dataset_name = f"gaia_{band}" if release == "dr3" else f"gaiadr4_{band}"
    return dataset_name, df, filter_settings_gaia

def read_crts(name: str, band="V", master_id: str | None = None, dataset_name: str | None = None,
              drop_blended: bool = True, night_threshold: float = 5.0, bin_nightly: bool = True,
              mask_outliers=True, window=30.0, threshold=5.0, min_neighbours=5):
    """CRTS light curve of name as one data set.
    The file can contain several MasterIDs (one per Catalina telescope, different exposures). By default all of
    them are combined into one data set with one offset m and one noise scale nu, as in Zhu & Thrane (2020).
    master_id selects a single source; read_crts_all gives one data set per source instead.
    bin_nightly: one inverse-variance weighted point per night (Foustoul et al. 2025); Zhu & Thrane use the
    single exposures (bin_nightly=False)."""
    print(f"Reading CRTS data for {name}.")

    if band not in ["V"]:
        raise ValueError("Only band V is currently available.")

    df = pd.read_csv(get_data_path(name, "crts"), dtype={"master_id": "string"})

    time_col = "mjd"
    mag_col = "mag"
    err_col = "magerr"

    master_ids = df["master_id"].unique()

    if master_id is None:
        used_ids = [str(m) for m in df["master_id"].value_counts().index]     # all sources, most exposures first
    else:
        master_id = str(master_id)
        if master_id not in set(master_ids):
            raise ValueError(f"CRTS source {master_id} is not in the file of {name} (found {list(master_ids)}).")
        used_ids = [master_id]
        df = df.loc[df["master_id"] == master_id]
    per_id = ", ".join(f"{m}: {(df['master_id'] == m).sum()}" for m in used_ids)
    print(f"\tCRTS source(s) {per_id} exposures, used as one data set.")

    # drop blend == 1
    if drop_blended:
        keep = df["blend"] == 0
        print(f"\tRemoved {(~keep).sum()} blended points.")
        df = df.loc[keep]
        blended_removed = int((~keep).sum())

    df = df[[time_col, mag_col, err_col]].apply(pd.to_numeric)
    df = df.sort_values(time_col)
    good = np.isfinite(df.to_numpy()).all(axis=1)
    df = df.loc[good]
    n_exposures = len(df)

    # night label: a CSS night never crosses midnight UTC, so the integer part of the MJD identifies the night
    df["night"] = np.floor(df["mjd"])

    # intra-night clipping: drop single exposures far from the median of their night (only nights with >= 3 exposures)
    night_median = df.groupby("night")["mag"].transform("median")
    night_size = df.groupby("night")["mag"].transform("size")
    outlier = (np.abs(df["mag"] - night_median) > night_threshold * df["magerr"]) & (night_size >= 3)
    print(f"\tIntra-night clipping removed {outlier.sum()} of {len(df)} exposures.")
    df = df.loc[~outlier]
    night_removed = int(outlier.sum())

    n_nights = int(df["night"].nunique())
    if bin_nightly:
        # one point per night: inverse-variance weighted mean (Foustoul et al. 2025, Eq. 2)
        df["w"] = 1 / df["magerr"]**2
        df["wm"] = df["w"] * df["mag"]
        nightly = df.groupby("night").agg(mjd=("mjd", "mean"), w=("w", "sum"), wm=("wm", "sum"), n_exp=("mag", "size"))
        nightly["mag"] = nightly["wm"] / nightly["w"]
        nightly["magerr"] = 1 / np.sqrt(nightly["w"])
        df = nightly.reset_index()[["mjd", "mag", "magerr"]]
        print(f"\tBinned {int(nightly['n_exp'].sum())} exposures into {n_nights} nights.")
    else:
        df = df[["mjd", "mag", "magerr"]]
    unit = "nightly points" if bin_nightly else "exposures"

    # running-median clipping (usually inactive for nightly CRTS points: too few neighbours)
    if mask_outliers:
        keep = outlier_mask(df["mjd"].to_numpy(), df["mag"].to_numpy(), df["magerr"].to_numpy(), window=window, threshold=threshold, min_neighbours=min_neighbours)
        print(f"\tOutlier clipping removed {(~keep).sum()} of {len(keep)} {unit}.")
        df = df.loc[keep]

    print(f"\tLoaded {len(df)} {unit} of {name} using survey CRTS in band {band}.")

    filter_settings_crts = {
        "master_id": ";".join(used_ids),
        "band": band,
        "blended_removed": blended_removed if drop_blended else None,
        "n_exposures": n_exposures,
        "night_clipping": {"threshold": night_threshold, "removed_exposures": night_removed},
        "binning": "nightly inverse-variance weighted mean" if bin_nightly else None,
        "n_nights": n_nights,
        "outlier_mask": mask_outliers,
        "clipping": {"window": window, "threshold": threshold, "min_neighbours": min_neighbours, "removed_points": int((~keep).sum())} if mask_outliers else None,
    }

    if dataset_name is None:
        dataset_name = f"crts_{band}" if bin_nightly else f"crtsexp_{band}" # exp = single exposure
    return dataset_name, df, filter_settings_crts


def read_crts_all(name: str, band="V", **kwargs) -> list:
    """All CRTS light curves of name, one data set per MasterID (different Catalina telescopes have
    different exposures and error scales, so each gets its own offset m and noise scale nu).
    The source with the most exposures is crts_<band>, further ones crts2_<band>, crts3_<band>, ...
    (crtsexp_<band>, crtsexp2_<band>, ... for single exposures, bin_nightly=False)."""
    df = pd.read_csv(get_data_path(name, "crts"), dtype={"master_id": "string"})
    counts = df["master_id"].value_counts()          # most exposures first
    base = "crts" if kwargs.get("bin_nightly", True) else "crtsexp"
    parts = []
    for k, master_id in enumerate(counts.index):
        label = f"{base}_{band}" if k == 0 else f"{base}{k + 1}_{band}"
        parts.append(read_crts(name, band=band, master_id=master_id, dataset_name=label, **kwargs))
    return parts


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
            window: float = 30.0, threshold: float = 5.0, min_neighbours: int = 5, crts_bin_nightly: bool = True,
            crts_per_telescope: bool = False):
    """crts_bin_nightly: one point per night (True) or single exposures (False).
    crts_per_telescope: one CRTS data set per Catalina telescope (MasterID), each with its own offset m and noise
    scale nu (True), or all telescopes combined into one data set as in Zhu & Thrane 2020 (False)."""

    if not isinstance(name, str):
        raise TypeError(f"name must be the target name as a string (e.g. path.stem), not {type(name).__name__}.")

    parts = []
    for survey, band in zip(surveys, bands, strict=True):   # strict: error if the lists differ in length
        if survey == "ztf":
            parts.append(read_ztf(name, filtercode=band, mask_outliers=mask_outliers, window=window, threshold=threshold, min_neighbours=min_neighbours))
        elif survey == "gaia_dr3":
            parts.append(read_gaia(name, band=band, release="dr3", drop_noisy=drop_noisy, mask_outliers=mask_outliers, window=window, threshold=threshold, min_neighbours=min_neighbours))
        elif survey == "gaia_dr4":
            parts.append(read_gaia(name, band=band, release="dr4", mask_outliers=mask_outliers, window=window, threshold=threshold, min_neighbours=min_neighbours))
        elif survey == "crts":
            crts_kwargs = dict(band=band, mask_outliers=mask_outliers, window=window, threshold=threshold,
                               min_neighbours=min_neighbours, bin_nightly=crts_bin_nightly)
            if crts_per_telescope:
                parts.extend(read_crts_all(name, **crts_kwargs))
            else:
                parts.append(read_crts(name, **crts_kwargs))
        else:
            raise ValueError(f"Unknown survey '{survey}'. Choose from 'ztf','gaia_dr3', 'gaia_dr4' and 'crts'.")

    return combine(name, parts)