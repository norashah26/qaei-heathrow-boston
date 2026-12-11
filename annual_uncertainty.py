"""Season-stratified paired block bootstrap for the 2019 CoCiP results."""
import csv
import json
from pathlib import Path

import numpy as np

from qaei.climate import contrail_ef_to_tco2e

ROOT = Path(__file__).resolve().parent
ADVANCED = ROOT / "Results_Advanced"
DRAWS = 50_000
SEED = 2019
# December and January–February are separate so a winter block cannot span
# the nearly year-long gap between them in the observed record.
SEASONS = (
    ("winter_Jan_Feb", 1, 2), ("spring", 3, 5), ("summer", 6, 8),
    ("autumn", 9, 11), ("winter_Dec", 12, 12),
)
FIELDS = ("advanced_conventional_outward_EF_J", "advanced_SAF_outward_EF_J")


def resample_totals(pairs, months, block_days, rng):
    totals = np.zeros((DRAWS, 2))
    for _, first, last in SEASONS:
        season = pairs[(months >= first) & (months <= last)]
        n = len(season)
        starts = rng.integers(n, size=(DRAWS, (n + block_days - 1) // block_days))
        indices = (starts[..., None] + np.arange(block_days)) % n
        # Both fuels use these exact day indices. The last block is trimmed.
        totals += season[indices.reshape(DRAWS, -1)[:, :n]].sum(axis=1)
    return 2 * totals  # Coursework: copy each outward EF to the return leg.


def interval(draws, observed):
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"observed": float(observed), "p025": float(low), "p975": float(high)}


def main():
    with (ADVANCED / "daily_contrails.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [row["date_UTC"] for row in rows]
    expected = np.arange(np.datetime64("2019-01-01"), np.datetime64("2020-01-01"))
    if dates != expected.astype(str).tolist():
        raise ValueError("Expected all 365 dates in chronological order")
    pairs = np.array([[float(row[field]) for field in FIELDS] for row in rows])
    if not np.isfinite(pairs).all():
        raise ValueError("Non-finite daily energy forcing")
    months = np.array([int(day[5:7]) for day in dates])
    print("1. Loaded 365 matched dates. Seasonal day counts:",
          [int(((months >= a) & (months <= b)).sum()) for _, a, b in SEASONS], flush=True)

    comparison = json.loads((ADVANCED / "comparison.json").read_text())["advanced"]
    parameters = json.loads((ROOT / "config/climate_basic.json").read_text())
    impact = json.loads((ROOT / "config/impact_basic.json").read_text())
    scc = impact["scc_usd2024_per_t"]
    observed = contrail_ef_to_tco2e(2 * pairs.sum(axis=0), parameters)
    np.testing.assert_allclose(observed, [comparison[fuel]["climate_contrails_tCO2e"]
                                        for fuel in ("BAU", "SAF")])
    avoided = observed[0] - observed[1]
    economics = comparison["SAF_comparison"]
    fixed_benefit = economics["environmental_benefit_USD2024"] - scc * avoided
    premium = economics["additional_fuel_expenditure_USD2024"]
    premium_mass = (impact["saf_price_multiplier"] * comparison["SAF"]["fuel_kg"]
                    - comparison["BAU"]["fuel_kg"])
    required_tonnes = (premium - fixed_benefit) / scc

    results = {}
    for block in (7, 3, 14):
        print(f"2. Resampling {DRAWS:,} paired years with {block}-day blocks", flush=True)
        annual = contrail_ef_to_tco2e(resample_totals(pairs, months, block, np.random.default_rng(SEED)),
                                     parameters)
        saved = annual[:, 0] - annual[:, 1]
        benefit = fixed_benefit + scc * saved
        net = benefit - premium
        cooling_or_zero = annual[:, 0] <= 0
        relative = 100 * saved[~cooling_or_zero] / annual[~cooling_or_zero, 0]
        break_even_draws = int(np.count_nonzero(net >= 0))
        results[str(block)] = {
            "conventional_contrail_tCO2e": interval(annual[:, 0], observed[0]),
            "SAF_contrail_tCO2e": interval(annual[:, 1], observed[1]),
            "avoided_contrail_tCO2e": interval(saved, avoided),
            "SAF_percent_reduction_if_conventional_warms": interval(relative, 100 * avoided / observed[0]),
            "draws_with_conventional_cooling_or_zero": int(cooling_or_zero.sum()),
            "environmental_benefit_USD2024": interval(benefit, economics["environmental_benefit_USD2024"]),
            "net_benefit_USD2024": interval(net, economics["net_monetised_benefit_USD2024"]),
            "break_even_conventional_price_USD2024_kg": interval(
                benefit / premium_mass, economics["break_even_conventional_price_USD2024_per_kg"]
            ),
            "draws_breaking_even": break_even_draws,
        }
        print(f"   Net benefit 95% range: ${np.quantile(net, .025):,.0f} to "
              f"${np.quantile(net, .975):,.0f}; {break_even_draws:,} draws break even.", flush=True)

    output = ADVANCED / "annual_uncertainty.json"
    output.write_text(json.dumps({
        "draws_per_block_size": DRAWS, "seed": SEED, "primary_block_days": 7,
        "season_windows": SEASONS, "other_environmental_benefit_USD2024_fixed": fixed_benefit,
        "additional_fuel_expenditure_USD2024_fixed": premium,
        "avoided_contrail_tCO2e_required_for_break_even": required_tonnes,
        "results_by_block_days": results,
    }, indent=2) + "\n")
    print(f"3. Break-even requires {required_tonnes:,.0f} avoided contrail tCO2e; saved {output.name}.",
          flush=True)


if __name__ == "__main__":
    main()
