#!/usr/bin/env python3
"""
Download the WESAD and Stress-Predict datasets into a fixed folder layout.

Resulting structure (under --root, default: the folder this script is in):

    <root>/
    ├── wesad-wearable-stress-affect-detection-dataset/
    │   └── versions/
    │       └── 1/
    │           └── WESAD/
    │               ├── wesad_readme.pdf
    │               ├── S2/ ... S17/
    └── Stress-Predict-Dataset-main/
        ├── Processed_data/
        ├── Raw_data/
        └── README.md ...

Sources:
  * WESAD:          Kaggle dataset "orvile/wesad-wearable-stress-affect-detection-dataset" (version 1),
                    downloaded with the `kagglehub` package (installed automatically if missing).
  * Stress-Predict: GitHub repo "italha-d/Stress-Predict-Dataset" (branch zip archive).

Usage:
    python download_datasets.py                 # both datasets next to this script
    python download_datasets.py --root /path/to/folder
    python download_datasets.py --only wesad    # or: --only stress-predict
    python download_datasets.py --force         # re-download even if already present

Please cite the original papers when using these datasets:
  * Schmidt et al., "Introducing WESAD, a Multimodal Dataset for Wearable Stress and
    Affect Detection", ICMI 2018.
  * Iqbal et al., "Stress Monitoring Using Wearable Sensors: A Pilot Study and
    Stress-Predict Dataset", Sensors 22(21):8135, 2022.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------- configuration
WESAD_HANDLE = "orvile/wesad-wearable-stress-affect-detection-dataset"
WESAD_VERSION = 1
WESAD_DIRNAME = "wesad-wearable-stress-affect-detection-dataset"
WESAD_SUBJECTS = [f"S{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)]

SP_REPO = "italha-d/Stress-Predict-Dataset"
SP_BRANCHES = ("main", "master")
SP_DIRNAME = "Stress-Predict-Dataset-main"
SP_SUBJECTS = [f"S{i:02d}" for i in range(1, 36)]


# ---------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def wesad_is_complete(wesad_dir: Path) -> bool:
    return wesad_dir.is_dir() and all(
        (wesad_dir / s / f"{s}.pkl").is_file() for s in WESAD_SUBJECTS
    )


def stress_predict_is_complete(sp_dir: Path) -> bool:
    raw = sp_dir / "Raw_data"
    return (
        raw.is_dir()
        and (sp_dir / "Processed_data").is_dir()
        and all((raw / s / "BVP.csv").is_file() for s in SP_SUBJECTS)
    )


def ensure_kagglehub():
    try:
        import kagglehub  # noqa: F401
    except ImportError:
        log("Installing kagglehub ...")
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "kagglehub"]
        if subprocess.call(cmd) != 0:
            # Some system Pythons need this flag
            if subprocess.call(cmd + ["--break-system-packages"]) != 0:
                sys.exit("Could not install kagglehub. Run: pip install kagglehub")
    import kagglehub
    return kagglehub


def find_wesad_folder(base: Path) -> Path:
    """Return the folder that contains the S2, S3, ... subject folders."""
    if (base / "WESAD" / "S2").is_dir():
        return base / "WESAD"
    if (base / "S2").is_dir():
        return base
    for candidate in base.rglob("S2"):
        if candidate.is_dir():
            return candidate.parent
    sys.exit(f"Downloaded WESAD files, but could not find the subject folders in {base}")


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            else:
                print(f"\r  {done / 1e6:7.1f} MB", end="", flush=True)
    print()


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest / member).resolve()
            if dest not in target.parents and target != dest:
                sys.exit(f"Unsafe path in archive: {member}")
        zf.extractall(dest)


# ---------------------------------------------------------------- WESAD
def download_wesad(root: Path, force: bool) -> None:
    final_dir = root / WESAD_DIRNAME / "versions" / str(WESAD_VERSION) / "WESAD"
    if wesad_is_complete(final_dir) and not force:
        log(f"WESAD already present: {final_dir}")
        return

    # Download into a cache folder inside root so the final move is a quick rename.
    cache = root / ".kagglehub_cache"
    os.environ["KAGGLEHUB_CACHE"] = str(cache)
    kagglehub = ensure_kagglehub()

    log(f"Downloading WESAD from Kaggle ({WESAD_HANDLE}, version {WESAD_VERSION}) — about 3 GB ...")
    try:
        path = kagglehub.dataset_download(
            f"{WESAD_HANDLE}/versions/{WESAD_VERSION}", force_download=force
        )
    except Exception as e:  # network / auth problems
        sys.exit(
            f"WESAD download failed: {e}\n"
            "If Kaggle asks for credentials, create an API token at "
            "https://www.kaggle.com/settings and save it as ~/.kaggle/kaggle.json "
            "(or set KAGGLE_USERNAME and KAGGLE_KEY)."
        )

    src = find_wesad_folder(Path(path))
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(final_dir))
    shutil.rmtree(cache, ignore_errors=True)

    if not wesad_is_complete(final_dir):
        sys.exit(f"WESAD moved to {final_dir}, but some subject .pkl files are missing.")
    log(f"WESAD ready: {final_dir}")


# ---------------------------------------------------------------- Stress-Predict
def download_stress_predict(root: Path, force: bool) -> None:
    final_dir = root / SP_DIRNAME
    if stress_predict_is_complete(final_dir) and not force:
        log(f"Stress-Predict already present: {final_dir}")
        return

    root.mkdir(parents=True, exist_ok=True)
    try:
        _download_stress_predict_zip(root, final_dir)
    except Exception as e:
        if not shutil.which("git"):
            sys.exit(f"Stress-Predict download failed: {e}")
        log(f"Zip download failed ({e}); trying git clone instead ...")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        cmd = ["git", "clone", "--depth", "1", f"https://github.com/{SP_REPO}.git", str(final_dir)]
        if subprocess.call(cmd) != 0:
            sys.exit("Stress-Predict download failed (zip and git clone).")
        shutil.rmtree(final_dir / ".git", ignore_errors=True)

    if not stress_predict_is_complete(final_dir):
        sys.exit(f"Stress-Predict extracted to {final_dir}, but some subject files are missing.")
    log(f"Stress-Predict ready: {final_dir}")


def _download_stress_predict_zip(root: Path, final_dir: Path) -> None:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        zip_path = tmp / "stress_predict.zip"

        for branch in SP_BRANCHES:
            url = f"https://github.com/{SP_REPO}/archive/refs/heads/{branch}.zip"
            log(f"Downloading Stress-Predict from {url} ...")
            try:
                download_file(url, zip_path)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise
        else:
            raise RuntimeError(f"Could not find a main/master branch for {SP_REPO}.")

        extract_dir = tmp / "extract"
        safe_extract(zip_path, extract_dir)
        tops = [p for p in extract_dir.iterdir() if p.is_dir()]
        if len(tops) != 1:
            raise RuntimeError("Unexpected archive layout for Stress-Predict.")

        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.move(str(tops[0]), str(final_dir))  # renames to Stress-Predict-Dataset-main


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Download WESAD and Stress-Predict datasets.")
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent),
        help="Folder to put the datasets in (default: the folder this script is in)",
    )
    ap.add_argument("--only", choices=["wesad", "stress-predict"], help="Download only one dataset")
    ap.add_argument("--force", action="store_true", help="Re-download even if already present")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    log(f"Target folder: {root}")

    if args.only in (None, "stress-predict"):
        download_stress_predict(root, args.force)
    if args.only in (None, "wesad"):
        download_wesad(root, args.force)

    log("Done.")


if __name__ == "__main__":
    main()
