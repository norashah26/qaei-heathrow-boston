"""Read the verified daily forcing produced by the completed CoCiP run."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from qaei.contrails import load_year

CACHE = Path(__file__).resolve().parents[1] / "saved_cocip"
FIELDS = ("advanced_conventional_outward_EF_J",
          "advanced_SAF_outward_EF_J")


def load_saved_pairs(data_root, config):
    manifest = json.loads((CACHE / "manifest.json").read_text())
    if config != manifest["config"]:
        raise ValueError("The mission config differs from the saved CoCiP run. Use --stage basic "
                         "or simulate CoCiP for the changed mission.")
    path = CACHE / "2019_heathrow_boston.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Saved daily CoCiP file failed its SHA-256 check")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    archive = load_year(data_root)
    dates = archive.time.astype("datetime64[D]").astype(str).tolist()
    if [row["date_UTC"] for row in rows] != dates:
        raise ValueError("Saved CoCiP dates do not match the 365 course archive dates")
    for row in rows:
        for field in FIELDS:
            row[field] = float(row[field])
    if not np.isfinite([[row[field] for field in FIELDS] for row in rows]).all():
        raise ValueError("Saved CoCiP values must be finite")
    archive_hash = hashlib.sha256(np.asarray(archive.ef_j, dtype="<f8").tobytes()).hexdigest()
    if archive_hash != manifest["course_archive_ef_sha256"]:
        raise ValueError("The supplied contrail archive differs from the archive used for the saved comparison")
    return [{"date_UTC": row["date_UTC"], "basic_archive_outward_EF_J": basic_ef,
             **{key: row[key] for key in FIELDS}}
            for row, basic_ef in zip(rows, archive.ef_j, strict=True)]
