"""Checks for errors that would materially change annual contrail accounting."""
import calendar
from pathlib import Path

import numpy as np
import pytest

from qaei.contrails import ContrailYear, load_year, summarize


def test_signed_annual_accounting_and_all_flight_denominator():
    series = ContrailYear(np.array(["2019-01-01", "2019-01-02", "2019-01-03"],
                                  dtype="datetime64[D]"),
                          np.array([-2., 0., 5.]), 100., np.array([[0., 0.], [1., 1.]]))
    result = summarize(series)
    assert result["annual_contrail_energy_forcing_J"] == 6
    assert result["annual_positive_energy_forcing_J"] == 10
    assert result["annual_negative_energy_forcing_J"] == -4
    assert result["annual_flights"] == 6
    assert result["warming_flights"] == result["cooling_flights"] == result["net_zero_flights"] == 2
    assert result["mean_energy_forcing_J_per_km"] == pytest.approx(.01)
    assert sum(result[k] for k in ["warming_flights_percent", "cooling_flights_percent",
                                  "net_zero_flights_percent"]) == pytest.approx(100)


def create_archives(root: Path, year=2019):
    folder = root / "QAEI_Contrails"
    folder.mkdir()
    for month in range(1, 13):
        start = np.datetime64(f"{year}-{month:02d}-01")
        n = calendar.monthrange(year, month)[1]
        time = np.arange(start, start + np.timedelta64(n, "D")).astype("datetime64[s]")
        time += np.timedelta64(9, "h")
        np.savez(folder / f"ATLANTIC_{month:02d}.npz", time=time, ef=np.full(n, month),
                 waypoints=np.array([[0., 50.], [-70., 40.]]), distance_in_km=np.array(5000.))


def rewrite(path, **changes):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    data.update(changes)
    np.savez(path, **data)


def test_month_lengths_weighted_by_days_not_months(tmp_path):
    create_archives(tmp_path)
    result = summarize(load_year(tmp_path))
    expected = sum(calendar.monthrange(2019, m)[1] * m for m in range(1, 13))
    assert result["annual_contrail_energy_forcing_J"] == 2 * expected
    assert result["annual_flights"] == 730
    assert result["mean_energy_forcing_J_per_flight"] == pytest.approx(expected / 365)


def test_leap_year_has_366_days(tmp_path):
    create_archives(tmp_path, year=2020)
    assert summarize(load_year(tmp_path, year=2020))["annual_flights"] == 732


@pytest.mark.parametrize("fault", ["duplicate_date", "nan_ef", "distance", "coordinates", "route"])
def test_reject_corrupt_inputs(tmp_path, fault):
    create_archives(tmp_path)
    path = tmp_path / "QAEI_Contrails" / "ATLANTIC_02.npz"
    if fault == "duplicate_date":
        with np.load(path) as archive:
            time = archive["time"].copy()
        time[1] = time[0]
        rewrite(path, time=time)
    elif fault == "nan_ef":
        ef = np.full(28, 1.); ef[0] = np.nan
        rewrite(path, ef=ef)
    elif fault == "distance":
        rewrite(path, distance_in_km=np.array(0.))
    elif fault == "coordinates":
        rewrite(path, waypoints=np.array([[0., 91.], [-70., 40.]]))
    else:
        rewrite(path, waypoints=np.array([[0., 50.], [-69., 40.]]))
    with pytest.raises(ValueError):
        load_year(tmp_path)


def test_missing_month_does_not_silently_underestimate_year(tmp_path):
    create_archives(tmp_path)
    (tmp_path / "QAEI_Contrails" / "ATLANTIC_12.npz").unlink()
    with pytest.raises(FileNotFoundError):
        load_year(tmp_path)
