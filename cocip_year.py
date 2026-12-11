"""Run and checkpoint the 365 paired CoCiP flights for the 2019 assessment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pycontrails

from cocip_pilot import PARAMETERS, run_pair
from qaei.contrails import load_year

ROOT = Path(__file__).resolve().parent
WORK = (ROOT / "../../work").resolve()
CACHED_WEATHER = {
    "2019-01-07": "pilot_weather_12h",
    **{day: f"pilot_weather_{day}" for day in ("2019-04-07", "2019-07-07", "2019-10-07")},
}


def get_weather(day, scratch):
    cached = WORK / CACHED_WEATHER.get(day, f"pilot_weather_{day}")
    if all((cached / f"{name}.nc").is_file() for name in ("met", "radiation")):
        return cached
    weather = scratch / day
    subprocess.run([sys.executable, "-u", "-m", "qaei.arco_subset", day, str(weather)],
                   cwd=ROOT, check=True)
    return weather


def run_annual_pair(weather, output, day, config):
    """Use a wider interpolation window if the plume leaves the default one."""
    attempt = dict(max_age_hours=12, departure=f"{day}T09:00:00Z",
                   config=config, save_segments=False)
    try:
        return run_pair(weather, output, **attempt)
    except ValueError as error:
        if "requested xi is out of bounds" not in str(error):
            raise
        print(f"{day}: retrying both fuels with a wider ERA5 interpolation window.", flush=True)
    original = PARAMETERS.copy()
    try:
        for buffer in (
            {"met_longitude_buffer": (25.0, 25.0)},
            {"met_longitude_buffer": (35.0, 35.0), "met_latitude_buffer": (20.0, 20.0),
             "met_level_buffer": (75.0, 100.0)},
        ):
            PARAMETERS.update(buffer)
            try:
                return run_pair(weather, output, **attempt)
            except ValueError as error:
                if "requested xi is out of bounds" not in str(error):
                    raise
                last_error = error
        raise last_error
    finally:
        PARAMETERS.clear()
        PARAMETERS.update(original)


def run_year(data, scratch, records, config, *, workers=3):
    if workers < 1:
        raise ValueError("At least one weather worker is required")
    scratch.mkdir(parents=True, exist_ok=True)
    archive = load_year(data)
    dates = [str(stamp) for stamp in archive.time.astype("datetime64[D]")]
    signature = {
        "config": config, "pycontrails": pycontrails.__version__, "year": 2019,
        "parameters": {**PARAMETERS, "max_age": "12 hours"},
        "humidity": "native ERA5", "source_resolution": "0.25 degree, 2 h pressure, 1 h radiation",
        "code": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                 for name in ("cocip_pilot.py", "qaei/contrail_inputs.py", "qaei/arco_subset.py")},
    }
    manifest = records / "settings.json"
    records.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(signature, default=str)):
        raise ValueError("Existing checkpoints use different settings. Choose a new checkpoint directory.")
    manifest.write_text(json.dumps(signature, default=str, indent=2) + "\n")
    pending = [day for day in dates if not (records / day / "summary.json").is_file()]
    pending.sort(key=lambda day: day not in CACHED_WEATHER)
    print(f"2019 pairs complete: {len(dates) - len(pending)}/365; processing remaining dates.", flush=True)

    failures = []
    remaining = iter(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = {}
        for day in remaining:
            queue[day] = pool.submit(get_weather, day, scratch)
            if len(queue) == workers:
                break
        for day in pending:
            try:
                weather = queue.pop(day).result()
                print(f"Running {day} at 09:00 UTC | native ERA5, 12-hour cap", flush=True)
                run_annual_pair(weather, records / day, day, config)
                if weather == scratch / day:
                    shutil.rmtree(weather)
                count = sum((records / stamp / "summary.json").is_file() for stamp in dates)
                print(f"PAIRED CHECKPOINTS {count}/365", flush=True)
            except Exception as error:
                print(f"{day} needs retry: {error}", flush=True)
                failures.append({"date": day, "error": str(error)})
            next_day = next(remaining, None)
            if next_day is not None:
                queue[next_day] = pool.submit(get_weather, next_day, scratch)
    (records / "retry.json").write_text(json.dumps(failures, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"{len(failures)} dates need retry. Completed pairs are saved.")

    rows = []
    for day, basic_ef in zip(dates, archive.ef_j, strict=True):
        result = json.loads((records / day / "summary.json").read_text())
        pair = [result[fuel] for fuel in ("conventional", "SAF")]
        for flight in pair:
            if flight["flight"]["departure_UTC"] != f"{day}T09:00:00+00:00":
                raise ValueError(f"Wrong checkpoint departure for {day}")
        conventional, saf = (flight["signed_ef_J"] for flight in pair)
        if not np.isfinite([conventional, saf]).all():
            raise ValueError(f"Invalid checkpoint forcing for {day}")
        rows.append({"date_UTC": day, "basic_archive_outward_EF_J": basic_ef,
                     "advanced_conventional_outward_EF_J": conventional,
                     "advanced_SAF_outward_EF_J": saf})
    return rows


def main():
    from qaei.assessment import write_both
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=ROOT / "data")
    parser.add_argument("--weather-workers", type=int, default=3)
    parser.add_argument("--work", type=Path, default=WORK / "cocip_annual")
    args = parser.parse_args()
    config, climate, impact = (
        json.loads((ROOT / f"config/{name}.json").read_text())
        for name in ("legacy_basic", "climate_basic", "impact_basic")
    )
    work = args.work.resolve()
    rows = run_year(args.data.resolve(), work / "weather", work / "checkpoints", config,
                    workers=args.weather_workers)
    print("All 365 pairs available. Writing comparison for 730 annual legs.", flush=True)
    write_both(args.data, ROOT, config, climate, impact, rows)
    print(f"Annual comparison written to {ROOT / 'Results_Advanced'}", flush=True)


if __name__ == "__main__":
    main()
