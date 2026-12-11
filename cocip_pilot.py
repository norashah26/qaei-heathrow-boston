"""Tutorial 3 exercise: one paired Heathrow–Boston contrail simulation."""
import argparse
import json
from pathlib import Path
from datetime import date

import numpy as np
import pycontrails
import xarray as xr
from pycontrails import MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling

from qaei.contrail_inputs import prep_pycontrails_input
from qaei.pilot_weather import URL, fetch_weather

DEPARTURE = "2019-01-07T09:00:00Z"
PARAMETERS = {
    "process_emissions": False,
    "nvpm_ei_n_enhancement_factor": 1.0,
    "dt_integration": np.timedelta64(10, "m"),
    "max_age": np.timedelta64(8, "h"),
    "interpolation_bounds_error": True,
}


def run_pair(weather_dir, output, *, max_age_hours=8, humidity_divisor=None,
             departure=DEPARTURE, config=None, save_segments=True):
    settings = {**PARAMETERS, "max_age": np.timedelta64(max_age_hours, "h")}
    if config is None:
        config = json.loads((Path(__file__).parent / "config/legacy_basic.json").read_text())
    print("1. Preparing paired flights with 10 km maximum waypoint spacing", flush=True)
    conventional, bau_meta = prep_pycontrails_input(config, departure)
    saf, saf_meta = prep_pycontrails_input(config, departure, scenario="SAF")
    for field in conventional.data:
        expected = conventional[field] * 0.5 if field == "nvpm_ei_n" else conventional[field]
        np.testing.assert_array_equal(saf[field], expected, err_msg=field)

    print("2. Loading the same ERA5 weather and radiation for both scenarios", flush=True)
    if not all((weather_dir / f"{name}.nc").is_file() for name in ("met", "radiation")):
        fetch_weather(weather_dir, flight_date=date.fromisoformat(departure[:10]),
                      extended=max_age_hours > 8)
    met = MetDataset(xr.load_dataset(weather_dir / "met.nc"))
    rad = MetDataset(xr.load_dataset(weather_dir / "radiation.nc"))
    for dataset in (met, rad):
        for name, array in dataset.data.data_vars.items():
            if not np.isfinite(array.values).all():
                raise ValueError(f"Missing ERA5 values in {name}")
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "scope": "single outward flight; no annualisation",
        "pycontrails_version": pycontrails.__version__,
        "weather_source": URL,
        "weather_time_UTC": [str(met.data.time.values[i]) for i in (0, -1)],
        "weather_longitude_deg": [float(met.data.longitude.values[i]) for i in (0, -1)],
        "weather_latitude_deg": [float(met.data.latitude.values[i]) for i in (0, -1)],
        "weather_levels_hPa": met.data.level.values.tolist(),
        "settings": {key: str(value) if isinstance(value, np.timedelta64) else value
                     for key, value in settings.items()},
        "specific_humidity_divisor": humidity_divisor,
        "humidity_scaling": "native ERA5" if humidity_divisor is None else "constant q / rhi_adj",
    }
    print("3. Running CoCiP with the supplied particle indices", flush=True)
    for label, flight, metadata in (("conventional", conventional, bau_meta), ("SAF", saf, saf_meta)):
        humidity = (None if humidity_divisor is None else
                    ConstantHumidityScaling(rhi_adj=humidity_divisor))
        model = Cocip(met=met, rad=rad, humidity_scaling=humidity, **settings)
        result = model.eval(flight)
        np.testing.assert_array_equal(result["nvpm_ei_n"], flight["nvpm_ei_n"])
        ef = np.asarray(result["ef"], dtype=np.float64)
        if not np.isfinite(ef).all():
            raise ValueError(f"{label}: missing segment energy forcing")
        total = ef.sum()
        plume = model.contrail
        if not plume.empty:
            np.testing.assert_allclose(plume["ef"].sum(), total, rtol=1e-6, atol=1e3)
        metadata.pop("status")
        summary[label] = {
            "flight": metadata,
            "signed_ef_J": float(total),
            "positive_segment_ef_J": float(ef[ef > 0].sum()),
            "negative_segment_ef_J": float(ef[ef < 0].sum()),
            "persistent_contrail_segments": int(np.count_nonzero(result["cocip"] == 1)),
            "maximum_simulated_plume_age_hours": float(plume["age"].max() / np.timedelta64(1, "h"))
            if not plume.empty else 0.0,
        }
        if save_segments:
            result.dataframe.to_csv(output / f"{label}_segments.csv", index=False)
        print(f"   {label}: {total:.6g} J signed contrail energy forcing", flush=True)
    print("4. Writing the one-flight comparison", flush=True)
    summary["SAF_minus_conventional_J"] = summary["SAF"]["signed_ef_J"] - summary["conventional"]["signed_ef_J"]
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", type=Path, default=Path("../../work/pilot_weather"))
    parser.add_argument("--output", type=Path, default=Path("Pilot_CoCiP"))
    args = parser.parse_args()
    run_pair(args.weather, args.output)
