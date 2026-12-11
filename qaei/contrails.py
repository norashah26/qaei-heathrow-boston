"""Basic contrail accounting from the course's daily energy-forcing archives.

Energy forcing (EF) is already integrated over contrail lifetime, in joules.
The specification, p5, permits using outward-flight EF for the return flight.
No EF-to-CO2e conversion is embedded here until its conventions are verified.
"""
from __future__ import annotations

import calendar
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ContrailYear:
    time: np.ndarray
    ef_j: np.ndarray
    distance_km: float
    waypoints_lon_lat: np.ndarray
    route_code: str = "ATLANTIC"


def load_year(data_root: Path, route: str = "ATLANTIC", year: int = 2019) -> ContrailYear:
    """Validate and load exactly one outward flight per calendar day.

    data_root must contain QAEI_Contrails/. Archive loading disallows pickle.
    Checks detect duplicate/missing dates, inconsistent routes, nonfinite values,
    invalid coordinates, wrong timestamp conventions, and truncated months.
    """
    folder = Path(data_root) / "QAEI_Contrails"
    times, energies = [], []
    reference_distance = reference_waypoints = None
    for month in range(1, 13):
        path = folder / f"{route}_{month:02d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            required = {"time", "ef", "distance_in_km", "waypoints"}
            if not required.issubset(archive.files):
                raise ValueError(f"{path}: missing fields {required - set(archive.files)}")
            time = archive["time"]
            ef = np.asarray(archive["ef"], dtype=float)
            distance = np.asarray(archive["distance_in_km"], dtype=float)
            points = np.asarray(archive["waypoints"], dtype=float)
        days = calendar.monthrange(year, month)[1]
        if time.dtype.kind != "M" or time.shape != (days,) or ef.shape != (days,):
            raise ValueError(f"{path}: expected {days} datetime and EF entries")
        expected = np.arange(
            np.datetime64(f"{year}-{month:02d}-01"),
            np.datetime64(f"{year}-{month:02d}-01") + np.timedelta64(days, "D"),
        ).astype("datetime64[s]") + np.timedelta64(9, "h")
        if not np.array_equal(time.astype("datetime64[s]"), expected):
            raise ValueError(f"{path}: dates must cover the month once, ordered, at 09:00 UTC")
        if not np.isfinite(ef).all():
            raise ValueError(f"{path}: nonfinite EF")
        if distance.ndim != 0 or not np.isfinite(distance) or float(distance) <= 0:
            raise ValueError(f"{path}: distance must be a positive finite scalar in km")
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError(f"{path}: expected [N,2] longitude/latitude waypoints")
        if (not np.isfinite(points).all() or np.any(np.abs(points[:, 0]) > 180)
                or np.any(np.abs(points[:, 1]) > 90)):
            raise ValueError(f"{path}: invalid longitude/latitude")
        if reference_distance is None:
            reference_distance, reference_waypoints = float(distance), points
        elif (not np.isclose(distance, reference_distance, rtol=1e-10, atol=0)
              or points.shape != reference_waypoints.shape
              or not np.allclose(points, reference_waypoints, rtol=0, atol=1e-10)):
            raise ValueError(f"{path}: monthly distance/trajectory differs")
        times.append(time.astype("datetime64[s]"))
        energies.append(ef)
    return ContrailYear(np.concatenate(times), np.concatenate(energies),
                        reference_distance, reference_waypoints, route)


def summarize(series: ContrailYear, flights_per_day: int = 2) -> dict:
    """Annualise the course's outward-flight records using identical return EF.

    Warming/cooling fractions use ALL flights as denominator. Exact zeros are a
    separate net-zero class; zero net EF alone cannot prove no contrail formed.
    Mean EF/km uses every day, weighted equally rather than every month equally.
    """
    if flights_per_day != 2:
        raise ValueError("This coursework requires one round trip: two flights/day")
    ef = np.asarray(series.ef_j, dtype=float)
    if ef.ndim != 1 or len(ef) == 0 or not np.isfinite(ef).all():
        raise ValueError("EF must be a nonempty finite vector")
    if not np.isfinite(series.distance_km) or series.distance_km <= 0:
        raise ValueError("Route distance must be finite and positive")
    return {
        "status": "validated basic contrail EF accounting only; not a full impact assessment",
        "meteorological_year": int(str(series.time[0])[:4]),
        "days": len(ef),
        "flights_per_day": flights_per_day,
        "annual_flights": flights_per_day * len(ef),
        "route_distance_km": series.distance_km,
        "archive_start_longitude_latitude": series.waypoints_lon_lat[0].tolist(),
        "archive_end_longitude_latitude": series.waypoints_lon_lat[-1].tolist(),
        "route_identity_note": (
            "ATLANTIC archive does not end within 0.05 degrees of the BOS coordinate "
            "in Tutorial 1 p22 (approximately [-71.00528,42.36306]). Results describe "
            "the prescribed archive pending lecturer clarification."
            if series.route_code == "ATLANTIC" and not np.allclose(
                series.waypoints_lon_lat[-1], [-71.00528, 42.36306], rtol=0, atol=.05)
            else "Route identity must be checked against source provenance."
        ),
        "annual_distance_km": series.distance_km * flights_per_day * len(ef),
        "annual_contrail_energy_forcing_J": float(flights_per_day * ef.sum()),
        "annual_positive_energy_forcing_J": float(flights_per_day * ef[ef > 0].sum()),
        "annual_negative_energy_forcing_J": float(flights_per_day * ef[ef < 0].sum()),
        "mean_energy_forcing_J_per_flight": float(ef.mean()),
        "mean_energy_forcing_J_per_km": float(ef.mean() / series.distance_km),
        "warming_flights": int(flights_per_day * np.count_nonzero(ef > 0)),
        "cooling_flights": int(flights_per_day * np.count_nonzero(ef < 0)),
        "net_zero_flights": int(flights_per_day * np.count_nonzero(ef == 0)),
        "warming_flights_percent": float(100 * np.mean(ef > 0)),
        "cooling_flights_percent": float(100 * np.mean(ef < 0)),
        "net_zero_flights_percent": float(100 * np.mean(ef == 0)),
        "assumptions": [
            "One round trip/day; return-flight EF equals outward EF (specification p5).",
            "Daily input timestamps are UTC; 2019 is the representative weather year.",
            "Negative EF is retained as cooling; exact zero is a distinct net-zero class.",
            "No SAF contrail reduction is inferred from fixed BAU EF archives.",
            "CO2e conversion, SAF response and other impacts are not yet included.",
        ],
    }


def write_daily_csv(series: ContrailYear, path: Path) -> None:
    """Write one row per supplied day, retaining signed outward-flight EF."""
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_UTC", "outward_EF_J", "round_trip_EF_J",
                         "route_distance_km", "net_effect"])
        for time, ef in zip(series.time, series.ef_j, strict=True):
            writer.writerow([str(time) + "Z", float(ef), float(2 * ef),
                             series.distance_km,
                             "warming" if ef > 0 else "cooling" if ef < 0 else "net_zero"])


def write_monthly_csv(series: ContrailYear, path: Path) -> None:
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["month", "days", "annualised_flights_in_month",
                         "round_trip_total_EF_J", "warming_percent", "cooling_percent",
                         "net_zero_percent"])
        months = series.time.astype("datetime64[M]")
        for month in np.unique(months):
            ef = series.ef_j[months == month]
            writer.writerow([str(month), len(ef), 2 * len(ef), float(2 * ef.sum()),
                             100 * np.mean(ef > 0), 100 * np.mean(ef < 0),
                             100 * np.mean(ef == 0)])
