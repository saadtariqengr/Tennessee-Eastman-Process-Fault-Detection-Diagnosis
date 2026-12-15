"""Helpers to fetch the TEP files (meant for Colab, which has internet access).

Options, in order of preference:
  1. download_dataverse: the original source, Harvard Dataverse (doi:10.7910/DVN/6C3JR1)
  2. download_kaggle:    a Kaggle mirror, needs Kaggle credentials and the dataset slug
  3. upload the files by hand into data/raw/
Whatever you use, build_dataset() checks the files against the documented sizes and
warns when they differ.
"""
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from . import config as C

DOI = "doi:10.7910/DVN/6C3JR1"
SERVER = "https://dataverse.harvard.edu"


HEADERS = {
    # Some servers answer 403 to the default Python user agent, so look like a browser.
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36"),
    "Accept": "*/*",
}

FALLBACK_HELP = (
    "The server refused the request. Colab IP addresses are sometimes blocked. Options:\n"
    "  1. Open https://doi.org/10.7910/DVN/6C3JR1 in your own browser, download the four files "
    "(choose 'Original File Format', RData, if the site offers it), put them in a Google Drive "
    "folder and use DATA_SOURCE = 'drive'.\n"
    "  2. Use DATA_SOURCE = 'kaggle' with a Kaggle mirror you have checked.\n"
    "  3. Upload the files into data/raw with the Colab file browser and use DATA_SOURCE = 'existing'."
)


def _open(url):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        return urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403, 429):
            raise RuntimeError(f"HTTP {err.code} from {url}\n{FALLBACK_HELP}") from err
        raise


def parse_dataverse_listing(listing):
    """From the dataset JSON, return {expected_key: (file_id, is_tabular_ingested)}."""
    wanted = {Path(name).stem.lower(): key for key, name in C.RAW_FILES.items()}
    out = {}
    files = listing["data"]["latestVersion"]["files"]
    for f in files:
        df = f["dataFile"]
        name = df.get("originalFileName") or df.get("filename") or f.get("label", "")
        key = wanted.get(Path(name).stem.lower())
        if key:
            out[key] = (df["id"], bool(df.get("originalFileName")))
    return out


def download_dataverse(raw_dir=C.RAW_DIR, server=SERVER, doi=DOI):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with _open(f"{server}/api/datasets/:persistentId/?persistentId={doi}") as r:
        listing = json.load(r)
    found = parse_dataverse_listing(listing)
    missing = [k for k in C.RAW_FILES if k not in found]
    if missing:
        raise RuntimeError(f"Dataverse record does not list these files: {missing}")
    for key, (file_id, ingested) in found.items():
        target = raw_dir / C.RAW_FILES[key]
        if target.exists() and target.stat().st_size > 0:
            print("already there:", target.name)
            continue
        url = f"{server}/api/access/datafile/{file_id}" + ("?format=original" if ingested else "")
        print("downloading", target.name, "...")
        with _open(url) as r, open(target, "wb") as out:
            shutil.copyfileobj(r, out, length=1 << 20)
        print("  done,", round(target.stat().st_size / 1e6), "MB")
    return raw_dir


def download_kaggle(slug, raw_dir=C.RAW_DIR):
    """Download a Kaggle dataset with kagglehub and copy the TEP files into raw_dir.

    On Colab, add your Kaggle API token first (kagglehub.login() or the KAGGLE_USERNAME /
    KAGGLE_KEY secrets). Check that the dataset really is the Rieth et al. TEP data."""
    import kagglehub

    src = Path(kagglehub.dataset_download(slug))
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    stems = {Path(n).stem.lower() for n in C.RAW_FILES.values()}
    copied = 0
    for f in src.rglob("*"):
        if f.is_file() and f.stem.lower() in stems and f.suffix.lower() in (".rdata", ".rda", ".csv"):
            shutil.copy2(f, raw_dir / f.name)
            copied += 1
            print("copied", f.name)
    if copied == 0:
        raise RuntimeError(f"No TEP files found in {src}. Files there: "
                           f"{[p.name for p in src.rglob('*') if p.is_file()][:20]}")
    return raw_dir
