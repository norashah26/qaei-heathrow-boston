"""Course basic composition, mortality, valuation and result generation."""
from pathlib import Path
import json

import numpy as np
from netCDF4 import Dataset

from qaei.climate import calculate_climate
from qaei.course_plotting import plot_sfc_cs
from qaei.contrails import load_year
from qaei.emissions import calculate
from qaei.gridding import build_grid
from qaei.plotting import plot_fuel_grid


def checked_array(values, shape, name):
    if np.ma.is_masked(values):
        raise ValueError(f"{name} has missing cells")
    values = np.asarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite and have shape {shape}")
    return values


def load_composition(data_root):
    folder = Path(data_root) / "GC_Output"
    surface = (6, 48, 48)
    with (
        Dataset(folder / "c48_grid.nc4") as grid,
        Dataset(folder / "Population_2015_c48.nc") as population,
        np.load(folder / "atlantic_data_v2.npz", allow_pickle=False) as case,
        np.load(folder / "base_data_v2.npz", allow_pickle=False) as baseline,
    ):
        area = checked_array(grid["area"][:], surface, "C48 area")
        people = checked_array(population["pop"][:], (1, *surface), "population")[0]
        density = checked_array(population["pop_per_m2"][:], (1, *surface), "population density")[0]
        if (area <= 0).any() or (people < 0).any() or people.sum() <= 0:
            raise ValueError("Invalid grid area or population")
        np.testing.assert_allclose(density * area, people, rtol=1e-10, atol=1e-8)
        # These two files use different index origins. Check order after removing the offset.
        for dim in ("nf", "Ydim", "Xdim"):
            index = grid[dim][:]
            pop_index = population[dim][:]
            np.testing.assert_array_equal(index - index[0], pop_index - pop_index[0])
        for archive in (case, baseline):
            np.testing.assert_array_equal(checked_array(archive["cs_area"], surface, "archive area"), area)
        delta = {}
        for key, shape in (("mean_sfc_O3", surface), ("mean_sfc_PM", surface),
                           ("mean_global_O3", (72, *surface))):
            delta[key] = checked_array(case[key], shape, key) - checked_array(baseline[key], shape, key)
        corners = (6, 49, 49)
        lon = checked_array(grid["lon_b"][:], corners, "longitude corners")
        lat = checked_array(grid["lat_b"][:], corners, "latitude corners")
    return delta, people, lon, lat


def health_and_composition(delta, people, nox_kg, params):
    """Apply the route perturbation, then T4 risk functions to each cell."""
    factor = nox_kg / params["reference_nox_kg_as_NO2"]
    ozone_ppbv = delta["mean_sfc_O3"] * factor * 1e9
    pm_ug_m3 = delta["mean_sfc_PM"] * factor
    ozone_beta = np.log(params["ozone_rr_per_10_ppbv"]) / 10
    pm_beta = np.log(params["pm_rr_per_ug_m3"])
    ozone_deaths = np.sum(people * params["ozone_respiratory_death_rate"]
                          * np.expm1(ozone_beta * ozone_ppbv))
    pm_deaths = np.sum(people * params["pm_adult_population_fraction"]
                       * params["pm_baseline_death_rate"] * np.expm1(pm_beta * pm_ug_m3))
    return {
        "nox_reference_scale": factor,
        "global_ozone_change_Tg": float(delta["mean_global_O3"].sum() * factor / 1e9),
        "population_weighted_ozone_pptv": float(np.average(ozone_ppbv, weights=people) * 1e3),
        "population_weighted_pm25_ng_m3": float(np.average(pm_ug_m3, weights=people) * 1e3),
        "ozone_mortalities_per_year": float(ozone_deaths),
        "pm25_mortalities_per_year": float(pm_deaths),
        "total_mortalities_per_year": float(ozone_deaths + pm_deaths),
    }


def evaluate(data_root, config, climate_params, params):
    delta, people, lon, lat = load_composition(data_root)
    emissions = calculate(config)
    climate = calculate_climate(emissions, load_year(data_root), climate_params)
    contrail_accounting = climate["contrail_accounting"]
    price = params["jet_fuel_usd2024_per_us_gallon"] / (3.785411784 * params["fuel_density_kg_per_l"])
    result = {"annual_flights": emissions["annual_flights"], "population_people": float(people.sum()),
              "conventional_fuel_price_USD2024_per_kg": price}
    for scenario, climate_key, price_multiplier in (
        ("BAU", "BAU", 1),
        ("SAF_fixed_EF", "SAF_restricted_case_holding_contrail_EF_fixed", params["saf_price_multiplier"]),
    ):
        mass = emissions["annual"]["BAU" if scenario == "BAU" else "SAF"]
        health = health_and_composition(delta, people, mass["nox_kg_as_NO2"], params)
        components = climate[climate_key]
        damages = {f"damage_{key}_USD2024": components[key] * params["scc_usd2024_per_t"]
                   for key in ("CO2", "NOx", "contrails")}
        damages["damage_ozone_USD2024"] = health["ozone_mortalities_per_year"] * params["vsl_usd2024"]
        damages["damage_pm25_USD2024"] = health["pm25_mortalities_per_year"] * params["vsl_usd2024"]
        fractions = {f"{name}_flights_percent": climate["contrail_accounting"][f"{name}_flights_percent"]
                     for name in ("warming", "cooling", "net_zero")}
        result[scenario] = {
            **mass, **health, **fractions, **damages,
            "water_vapour_kg": 1.24 * mass["fuel_kg"],
            "fuel_sulphur_kg_assuming_600ppm_BAU": (600e-6 * mass["fuel_kg"]
                                                   if scenario == "BAU" else 0.0),
            "mean_outward_contrail_EF_GJ_per_km_per_flight": (
                contrail_accounting["native_annual_EF_J"] / emissions["annual_flights"]
                / contrail_accounting["native_archive_distance_km"] / 1e9
            ),
            "contrail_GWP100_relative_to_flight_CO2": components["contrails"] / components["CO2"],
            **{f"climate_{key}_tCO2e": value for key, value in components.items() if key != "note"},
            "total_environmental_damage_USD2024": sum(damages.values()),
            "fuel_expenditure_USD2024": price * price_multiplier * mass["fuel_kg"],
        }
    bau, saf = result["BAU"], result["SAF_fixed_EF"]
    benefit = bau["total_environmental_damage_USD2024"] - saf["total_environmental_damage_USD2024"]
    premium = saf["fuel_expenditure_USD2024"] - bau["fuel_expenditure_USD2024"]
    premium_mass = params["saf_price_multiplier"] * saf["fuel_kg"] - bau["fuel_kg"]
    result["SAF_comparison"] = {
        "environmental_benefit_USD2024": benefit,
        "additional_fuel_expenditure_USD2024": premium,
        "net_monetised_benefit_USD2024": benefit - premium,
        "break_even_conventional_price_USD2024_per_kg": benefit / premium_mass,
    }
    return result, emissions, delta, lon, lat


def write_basic(data_root, output, config, climate_params, params):
    result, emissions, delta, lon, lat = evaluate(data_root, config, climate_params, params)
    output.mkdir(parents=True, exist_ok=True)
    grid, _ = build_grid(config, emissions)
    plot_fuel_grid(grid, output / "Fuelburn.png")
    factor = result["BAU"]["nox_reference_scale"]
    plot_sfc_cs(lon, lat, delta["mean_sfc_O3"] * factor * 1e12, "Change in surface ozone (pptv)",
                 "Heathrow–Boston | Conventional fuel", output / "Ozone.png")
    plot_sfc_cs(lon, lat, delta["mean_sfc_PM"] * factor * 1e3, "Change in surface PM₂.₅ (ng m⁻³)",
                 "Heathrow–Boston | Conventional fuel", output / "PM.png")
    lines = [
        "# Legacy Heathrow–Boston, 365 daily round trips, cruise only; 2024 USD",
        "# SAF_fixed_EF holds archive contrail forcing fixed; actual SAF contrail forcing is unresolved.",
        "# Ozone mortality uses annual-mean surface ozone as a proxy for tutorial MDA8.",
        "# UNDEFINED SAF nvPM mass: specification supplies a particle-number change.",
        "# Water and fuel sulphur are supplemental cruise inventories, excluded from damages.",
        "# Sulphur uses the tutorial's illustrative 600 ppm by mass for conventional fuel.",
    ]
    for key, value in result.items():
        fields = value.items() if isinstance(value, dict) else [(key, value)]
        for name, scalar in fields:
            label = f"{key}.{name}" if isinstance(value, dict) else name
            lines.append(f"{label} = {scalar:.12g}" if scalar is not None else f"{label} = UNDEFINED")
    (output / "numerical.dat").write_text("\n".join(lines) + "\n")
    (output / "parameters.json").write_text(json.dumps({
        "mission_and_emissions": config, "climate": climate_params, "composition_health_and_cost": params,
    }, indent=2) + "\n")
    return result


def write_advanced(basic, basic_dir, output, rows, climate_params, impact_params, mission_distance_km):
    """Apply the advanced daily EF to the same health and economic accounting."""
    from copy import deepcopy
    from shutil import copyfile

    from qaei.climate import contrail_ef_to_tco2e

    dates = np.array([row["date_UTC"] for row in rows], dtype="datetime64[D]")
    expected = np.arange(np.datetime64("2019-01-01"), np.datetime64("2020-01-01"))
    if not np.array_equal(dates, expected) or basic["annual_flights"] != 2 * len(expected):
        raise ValueError("Results_Advanced needs all 365 dates for 730 legs")
    advanced = deepcopy(basic)
    advanced["SAF"] = advanced.pop("SAF_fixed_EF")
    for scenario, name in (("BAU", "conventional"), ("SAF", "SAF")):
        outward = np.array([row[f"advanced_{name}_outward_EF_J"] for row in rows], dtype=float)
        result = advanced[scenario]
        previous_damage = result["damage_contrails_USD2024"]
        signed_ef = 2 * outward.sum()
        tonnes = contrail_ef_to_tco2e(signed_ef, climate_params)
        damages = tonnes * impact_params["scc_usd2024_per_t"]
        result.update(
            annual_contrail_energy_forcing_J=float(signed_ef),
            mean_outward_contrail_EF_GJ_per_km_per_flight=float(outward.mean() / mission_distance_km / 1e9),
            contrail_GWP100_relative_to_flight_CO2=tonnes / result["climate_CO2_tCO2e"],
            annual_warming_flight_energy_forcing_J=float(2 * outward[outward > 0].sum()),
            annual_cooling_flight_energy_forcing_J=float(2 * outward[outward < 0].sum()),
            warming_flights_percent=float(100 * np.mean(outward > 0)),
            cooling_flights_percent=float(100 * np.mean(outward < 0)),
            net_zero_flights_percent=float(100 * np.mean(outward == 0)),
            climate_contrails_tCO2e=tonnes,
            climate_sum_of_three_components_tCO2e=(result["climate_CO2_tCO2e"]
                                                   + result["climate_NOx_tCO2e"] + tonnes),
            damage_contrails_USD2024=damages,
            total_environmental_damage_USD2024=(result["total_environmental_damage_USD2024"]
                                                - previous_damage + damages),
        )
    bau, saf = advanced["BAU"], advanced["SAF"]
    benefit = bau["total_environmental_damage_USD2024"] - saf["total_environmental_damage_USD2024"]
    premium = saf["fuel_expenditure_USD2024"] - bau["fuel_expenditure_USD2024"]
    premium_mass = impact_params["saf_price_multiplier"] * saf["fuel_kg"] - bau["fuel_kg"]
    advanced["SAF_comparison"].update(
        environmental_benefit_USD2024=benefit,
        additional_fuel_expenditure_USD2024=premium,
        net_monetised_benefit_USD2024=benefit - premium,
        break_even_conventional_price_USD2024_per_kg=benefit / premium_mass,
    )
    metrics = ("climate_contrails_tCO2e", "warming_flights_percent", "cooling_flights_percent",
               "total_environmental_damage_USD2024")
    difference = {
        case: {key: advanced[case][key] - basic[baseline][key] for key in metrics}
        for case, baseline in (("BAU", "BAU"), ("SAF", "SAF_fixed_EF"))
    }
    difference["SAF_comparison"] = {
        key: advanced["SAF_comparison"][key] - basic["SAF_comparison"][key]
        for key in advanced["SAF_comparison"]
    }
    output.mkdir(parents=True, exist_ok=True)
    for name in ("Fuelburn.png", "Ozone.png", "PM.png"):
        copyfile(basic_dir / name, output / name)
    lines = [
        "# Full 2019 CoCiP, 365 paired outward dates, 730 legs with same EF on return",
        "# Actual LHR–BOS mission geometry; prescribed basic archive has a different endpoint",
        "# ERA5 native humidity, 12-hour cap, 10-minute integration; 2024 USD",
        "# Ozone mortality uses annual-mean surface ozone as a proxy for tutorial MDA8.",
        "# UNDEFINED SAF nvPM mass: specification supplies a particle-number change",
    ]
    for key, value in advanced.items():
        fields = value.items() if isinstance(value, dict) else [(key, value)]
        for name, scalar in fields:
            label = f"{key}.{name}" if isinstance(value, dict) else name
            lines.append(f"{label} = {scalar:.12g}" if scalar is not None else f"{label} = UNDEFINED")
    (output / "numerical.dat").write_text("\n".join(lines) + "\n")
    (output / "comparison.json").write_text(json.dumps({
        "basic": basic, "advanced": advanced, "advanced_minus_basic": difference,
    }, indent=2) + "\n")


def write_both(data_root, output_root, config, climate_params, impact_params, rows):
    """Generate the two coursework directories from one mission and paired EF."""
    import csv

    basic_dir = output_root / "Results_Basic"
    advanced_dir = output_root / "Results_Advanced"
    basic = write_basic(data_root, basic_dir, config, climate_params, impact_params)
    from qaei.mission import great_circle_distance_m

    distance_km = great_circle_distance_m(config["origin_lat_lon_deg"], config["destination_lat_lon_deg"]) / 1000
    write_advanced(basic, basic_dir, advanced_dir, rows, climate_params, impact_params, distance_km)
    with (advanced_dir / "daily_contrails.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    basic_distance_km = load_year(data_root).distance_km
    monthly = []
    for month in range(1, 13):
        label = f"2019-{month:02d}"
        days = [row for row in rows if row["date_UTC"].startswith(label)]
        monthly.append({
            "month_UTC": label,
            "outward_flights": len(days),
            "basic_archive_mean_EF_GJ_per_km_per_flight": np.mean(
                [row["basic_archive_outward_EF_J"] for row in days]
            ) / basic_distance_km / 1e9,
            "CoCiP_conventional_mean_EF_GJ_per_km_per_flight": np.mean(
                [row["advanced_conventional_outward_EF_J"] for row in days]
            ) / distance_km / 1e9,
            "CoCiP_SAF_mean_EF_GJ_per_km_per_flight": np.mean(
                [row["advanced_SAF_outward_EF_J"] for row in days]
            ) / distance_km / 1e9,
        })
    with (advanced_dir / "monthly_contrail_EF_per_km.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=monthly[0])
        writer.writeheader()
        writer.writerows(monthly)
