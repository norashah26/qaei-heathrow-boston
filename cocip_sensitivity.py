"""Change one contrail setting at a time on the January 2019 pilot flight."""
import csv
from pathlib import Path

from cocip_pilot import run_pair
from qaei.pilot_weather import fetch_weather

ROOT = Path(__file__).resolve().parent
WEATHER = ROOT / "../../work/pilot_weather"
EXTENDED_WEATHER = ROOT / "../../work/pilot_weather_12h"
OUTPUT = ROOT / "Pilot_CoCiP_Sensitivity"


def main():
    cases = [
        ("baseline", 8, None, "Original setup: native ERA5 humidity, 8-hour cap"),
        ("cap_4h", 4, None, "Shorter cap: retire each contrail after at most 4 hours"),
        ("humidity_drier", 8, 1.05, "Drier: divide ERA5 specific humidity by 1.05"),
        ("humidity_moister", 8, 0.95, "Moister: divide ERA5 specific humidity by 0.95"),
        ("cap_12h", 12, None, "Longer cap: allow up to 12 hours with extended ERA5 coverage"),
    ]
    fetch_weather(WEATHER)
    fetch_weather(EXTENDED_WEATHER, base_weather=WEATHER)
    rows = []
    for name, cap, divisor, explanation in cases:
        print(f"\n{name} — {explanation}", flush=True)
        result = run_pair(
            EXTENDED_WEATHER, OUTPUT / name, max_age_hours=cap, humidity_divisor=divisor
        )
        conventional = result["conventional"]["signed_ef_J"] / 1e12
        saf = result["SAF"]["signed_ef_J"] / 1e12
        # Percent reduction is interpretable here only for a warming baseline.
        reduction = 100 * (conventional - saf) / conventional if conventional > 0 else None
        base = reduction if not rows else rows[0]["SAF_reduction_percent"]
        row = {
            "case": name,
            "max_age_hours": cap,
            "specific_humidity_factor": 1 if divisor is None else 1 / divisor,
            "conventional_EF_TJ": conventional,
            "SAF_EF_TJ": saf,
            "conventional_minus_SAF_TJ": conventional - saf,
            "SAF_reduction_percent": reduction,
            "change_from_baseline_percentage_points": (
                reduction - base if reduction is not None and base is not None else None
            ),
            "conventional_max_plume_age_hours": result["conventional"]["maximum_simulated_plume_age_hours"],
            "SAF_max_plume_age_hours": result["SAF"]["maximum_simulated_plume_age_hours"],
        }
        rows.append(row)
        if reduction is not None:
            print(f"   {conventional:.2f} TJ → {saf:.2f} TJ; SAF reduction {reduction:.2f}%", flush=True)
        with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
