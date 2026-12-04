# Gaia DR4 epoch photometry for all targets in TARGETS
# Incremental: only targets missing from the cross-match are cross-matched, and only sources without
# a raw file are downloaded. New targets in targets.py are picked up by simply running the script again.
# 1) cross-match with gaiadr4.gaia_source (cone search per target)
# 2) download raw epoch photometry via DataLink, with retries while the archive is overloaded
# 3) convert to the format of the other light curves: data/lightcurves/gaia_dr4/<name>.csv
import time
from pathlib import Path
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.gaia import Gaia
from agn_analysis.targets import TARGETS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CROSSMATCH_FILE = PROJECT_ROOT / "data" / "catalogs" / "gaia_dr4_crossmatch.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "gaia_dr4"
OUT_PATH = PROJECT_ROOT / "data" / "lightcurves" / "gaia_dr4"
MAX_SEP_ARCSEC = 2.0
OVERWRITE_RAW = False      # True: download all sources again even if raw files exist
N_ATTEMPTS = 6             # download attempts
WAIT_MINUTES = 10          # pause between attempts


def raw_file(source_id: str) -> Path:
    return RAW_PATH / f"EPOCH_PHOTOMETRY_Gaia_DR4_{source_id}_0.csv"


# what is still missing?
old_matches = (pd.read_csv(CROSSMATCH_FILE, dtype={"source_id": str}) if CROSSMATCH_FILE.exists()
               else pd.DataFrame(columns=["name", "source_id"]))
to_match = [name for name in TARGETS if name not in set(old_matches["name"])]
print(f"Cross-match: {len(old_matches)} targets already matched, {len(to_match)} to do: {to_match}", flush=True)

# log in only if something has to be queried (own job queue instead of the shared anonymous one)
if to_match or OVERWRITE_RAW or any(not raw_file(s).exists() for s in old_matches["source_id"]):
    try:
        Gaia.login()
    except Exception as err:   # the data server often drops the login connection; queries also work anonymously
        print(f"Login failed ({str(err).splitlines()[0]}), continuing anonymously", flush=True)

# 1) cross-match (only the targets that are not in the file yet): one fast cone search per target
if to_match:
    found = []
    for name in to_match:
        c = SkyCoord(*TARGETS[name], unit=(u.hourangle, u.deg))
        query = f"""
        SELECT source_id, ra, dec, phot_g_mean_mag, phot_g_n_obs,
               DISTANCE(POINT(ra, dec), POINT({c.ra.deg}, {c.dec.deg})) * 3600 AS sep_arcsec
        FROM gaiadr4.gaia_source
        WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({c.ra.deg}, {c.dec.deg}, {MAX_SEP_ARCSEC} / 3600.0))
        """
        result = Gaia.launch_job(query).get_results().to_pandas()
        if result.empty:
            print(f"{name}: no Gaia DR4 source within {MAX_SEP_ARCSEC} arcsec", flush=True)
            continue
        best = result.sort_values("sep_arcsec").iloc[[0]].assign(name=name)   # nearest source
        best["source_id"] = best["source_id"].astype("int64").astype(str)     # 64-bit id as string, never via float
        print(f"{name}: source_id {best['source_id'].iloc[0]}, {best['sep_arcsec'].iloc[0]:.2f} arcsec, "
              f"G = {best['phot_g_mean_mag'].iloc[0]:.2f}", flush=True)
        found.append(best)

    if found:
        new = pd.concat(found, ignore_index=True)[["name", "source_id", "ra", "dec", "phot_g_mean_mag", "phot_g_n_obs", "sep_arcsec"]]
        CROSSMATCH_FILE.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([old_matches, new], ignore_index=True).to_csv(CROSSMATCH_FILE, index=False)

matches = pd.read_csv(CROSSMATCH_FILE, dtype={"source_id": str})

# 2) download raw epoch photometry (only sources without a raw file, unless OVERWRITE_RAW)
# DR4 needs data_structure="DATAMODEL_STANDARD" ("INDIVIDUAL" is deprecated and gives an error).
# valid_data=False keeps rejected points with their flags, so the cleaning is decided later in read_gaia.
to_download = matches if OVERWRITE_RAW else matches[[not raw_file(s).exists() for s in matches["source_id"]]]
if len(to_download) == 0:
    print(f"All {len(matches)} raw files already in {RAW_PATH}, nothing to download", flush=True)
else:
    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            print(f"{time.strftime('%H:%M:%S')}  downloading epoch photometry for {len(to_download)} sources "
                  f"(attempt {attempt} of {N_ATTEMPTS}) ...", flush=True)
            datalink = Gaia.load_data(ids=to_download["source_id"].tolist(), data_release="Gaia DR4",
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

# 3) convert to the format of the other light curves: data/lightcurves/gaia_dr4/<name>.csv
OUT_PATH.mkdir(parents=True, exist_ok=True)
for _, row in matches.iterrows():
    if not raw_file(row["source_id"]).exists():
        print(f"{row['name']}: no raw file (no DR4 epoch photometry?), skipped")
        continue
    raw = pd.read_csv(raw_file(row["source_id"]))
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