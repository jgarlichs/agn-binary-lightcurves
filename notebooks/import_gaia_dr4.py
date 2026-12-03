# Gaia DR4 epoch photometry for the 36 targets
# 1) cross-match with gaiadr4.gaia_source (skipped if the cross-match file exists)
# 2) download raw epoch photometry via DataLink, with retries while the archive is overloaded
# 3) quick look at one raw file
# 4) convert to the format of the other light curves: data/lightcurves/gaia_dr4/<name>.csv
import time
from pathlib import Path
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from astroquery.gaia import Gaia
from agn_analysis.targets import TARGETS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CROSSMATCH_FILE = PROJECT_ROOT / "data" / "catalogs" / "gaia_dr4_crossmatch.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "gaia_dr4"
OUT_PATH = PROJECT_ROOT / "data" / "lightcurves" / "gaia_dr4"
MAX_SEP_ARCSEC = 2.0
OVERWRITE_RAW = False      # True: download again even if raw files exist
N_ATTEMPTS = 6             # download attempts
WAIT_MINUTES = 10          # pause between attempts

# log in only if something has to be downloaded (own job queue instead of the shared anonymous one)
if not CROSSMATCH_FILE.exists() or not any(RAW_PATH.glob("*.csv")) or OVERWRITE_RAW:
    Gaia.login()

# 1) cross-match
if CROSSMATCH_FILE.exists():
    print(f"Using existing cross-match {CROSSMATCH_FILE.name}", flush=True)
else:
    coords = SkyCoord([ra for ra, dec in TARGETS.values()], [dec for ra, dec in TARGETS.values()],
                      unit=(u.hourangle, u.deg))
    targets = Table({"name": list(TARGETS), "ra": coords.ra.deg, "dec": coords.dec.deg})

    query = f"""
    SELECT t.name, g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.phot_g_n_obs,
           DISTANCE(POINT(g.ra, g.dec), POINT(t.ra, t.dec)) * 3600 AS sep_arcsec
    FROM tap_upload.targets AS t
    JOIN gaiadr4.gaia_source AS g
      ON 1 = CONTAINS(POINT(g.ra, g.dec), CIRCLE(t.ra, t.dec, {MAX_SEP_ARCSEC} / 3600.0))
    """
    print("Submitting cross-match job (can wait in the queue while the archive is busy) ...", flush=True)
    job = Gaia.launch_job_async(query, upload_resource=targets, upload_table_name="targets", background=True)
    print(f"Job {job.jobid} submitted (also listed in the archive under 'Jobs')", flush=True)
    while (phase := job.get_phase(update=True)) not in ("COMPLETED", "ERROR", "ABORTED"):
        print(f"  {time.strftime('%H:%M:%S')}  job phase: {phase}", flush=True)
        time.sleep(30)
    if phase != "COMPLETED":
        raise RuntimeError(f"Cross-match job ended with phase {phase}")
    matches = job.get_results().to_pandas()

    # nearest Gaia source per target; source_id as string so the 64-bit ids never pass through float
    matches = matches.sort_values(["name", "sep_arcsec"]).groupby("name", as_index=False).first()
    matches["source_id"] = matches["source_id"].astype("int64").astype(str)

    missing = sorted(set(TARGETS) - set(matches["name"]))
    print(f"{len(matches)} of {len(TARGETS)} targets matched within {MAX_SEP_ARCSEC} arcsec. Missing: {missing}")
    print(matches[["name", "source_id", "sep_arcsec", "phot_g_mean_mag", "phot_g_n_obs"]].to_string(index=False))

    CROSSMATCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(CROSSMATCH_FILE, index=False)

matches = pd.read_csv(CROSSMATCH_FILE, dtype={"source_id": str})

# 2) download raw epoch photometry
# DR4 needs data_structure="DATAMODEL_STANDARD" ("INDIVIDUAL" is deprecated and gives an error).
# valid_data=False keeps rejected points with their flags, so the cleaning is decided later in read_gaia.
if any(RAW_PATH.glob("*.csv")) and not OVERWRITE_RAW:
    print(f"Raw files already in {RAW_PATH}, skipping the download (set OVERWRITE_RAW = True to redo it)", flush=True)
else:
    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            print(f"{time.strftime('%H:%M:%S')}  downloading epoch photometry for {len(matches)} sources "
                  f"(attempt {attempt} of {N_ATTEMPTS}) ...", flush=True)
            datalink = Gaia.load_data(ids=matches["source_id"].tolist(), data_release="Gaia DR4",
                                      retrieval_type="EPOCH_PHOTOMETRY", data_structure="DATAMODEL_STANDARD",
                                      format="csv", valid_data=False)
            break
        except Exception as err:
            print(f"  failed: {str(err).splitlines()[0]}", flush=True)
            if attempt == N_ATTEMPTS:
                raise
            print(f"  waiting {WAIT_MINUTES} minutes before the next attempt", flush=True)
            time.sleep(60 * WAIT_MINUTES)

    RAW_PATH.mkdir(parents=True, exist_ok=True)
    for filename, tables in datalink.items():
        for k, table in enumerate(tables):
            out = RAW_PATH / f"{Path(filename).stem.replace(' ', '_')}_{k}.csv"
            table.write(out, format="ascii.csv", overwrite=True)
    print(f"Saved {sum(len(t) for t in datalink.values())} tables from {len(datalink)} files to {RAW_PATH}")

# 3) quick look at one raw file
files = sorted(RAW_PATH.glob("*.csv"))
print(len(files), "files, e.g.", [f.name for f in files[:3]])
example = pd.read_csv(files[0])
print(example.shape)
print(example.dtypes)
print(example.head())

# 4) convert to the format of the other light curves: data/lightcurves/gaia_dr4/<name>.csv
OUT_PATH.mkdir(parents=True, exist_ok=True)
for _, row in matches.iterrows():
    raw = pd.read_csv(RAW_PATH / f"EPOCH_PHOTOMETRY_Gaia_DR4_{row['source_id']}_0.csv")
    g = raw[raw["g_flux"].notna() & (raw["g_flux"] > 0)]          # G-band transits with a valid flux
    lc = pd.DataFrame({
        "mjd": g["g_obs_time"] + 55197,                             # Gaia time (BJD - 2455197.5 d) -> MJD, as in DR3
        "mag": g["g_mag"],
        "magerr": 1.0857 * g["g_flux_error"] / g["g_flux"],         # 2.5 / ln(10) * sigma_F / F
        "flux": g["g_flux"],
        "flux_err": g["g_flux_error"],
        "n_obs": g["g_n_obs"],                                      # CCD observations in this transit (max. 9)
        "transit_acq_flags": g["transit_acq_flags"],
        "transit_proc_flags": g["transit_proc_flags"],
        "source_id": row["source_id"],
    }).sort_values("mjd")
    lc.to_csv(OUT_PATH / f"{row['name']}.csv", index=False)
    print(f"{row['name']}: {len(lc)} of {len(raw)} transits written")