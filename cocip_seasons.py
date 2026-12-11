"""Paired CoCiP comparison for four dates at a common departure time."""
import csv
from pathlib import Path

from cocip_pilot import run_pair

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "../../work"
OUTPUT = ROOT / "Pilot_CoCiP_Seasons"
DATES = {"winter": "2019-01-07", "spring": "2019-04-07",
         "summer": "2019-07-07", "autumn": "2019-10-07"}


def main():
    rows = []
    for season, day in DATES.items():
        print(f"\n{season.capitalize()}, {day}, 09:00 UTC | native ERA5, 12-hour cap", flush=True)
        weather = WORK / ("pilot_weather_12h" if season == "winter" else f"pilot_weather_{day}")
        result = run_pair(weather, OUTPUT / season, max_age_hours=12, departure=f"{day}T09:00:00Z")
        conventional = result["conventional"]["signed_ef_J"] / 1e12
        saf = result["SAF"]["signed_ef_J"] / 1e12
        avoided = conventional - saf
        percent = 100 * avoided / conventional if conventional > 0 else None
        row = {
            "season": season,
            "departure_UTC": f"{day}T09:00:00Z",
            "conventional_EF_TJ": conventional,
            "SAF_EF_TJ": saf,
            "conventional_minus_SAF_TJ": avoided,
            "SAF_reduction_percent_if_conventional_warms": percent,
            "conventional_max_age_hours": result["conventional"]["maximum_simulated_plume_age_hours"],
            "SAF_max_age_hours": result["SAF"]["maximum_simulated_plume_age_hours"],
        }
        rows.append(row)
        print(f"   Change in net EF (SAF minus conventional): {-avoided:.2f} TJ", flush=True)
        with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
