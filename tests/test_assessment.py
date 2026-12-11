import json
from pathlib import Path

import numpy as np
import pytest

from qaei.assessment import health_and_composition


PARAMS = json.loads((Path(__file__).parents[1] / "config/impact_basic.json").read_text())


def test_zero_no_x_produces_zero_increment():
    delta = {key: np.ones(2) for key in ("mean_sfc_O3", "mean_sfc_PM", "mean_global_O3")}
    result = health_and_composition(delta, np.array([1000, 1000]), 0, PARAMS)
    assert all(value == 0 for value in result.values())


def test_units_population_weighting_and_risk_factors():
    delta = {
        "mean_sfc_O3": np.array([1e-8, 0]),
        "mean_sfc_PM": np.array([1, 0]),
        "mean_global_O3": np.array([4e8, -1e8]),
    }
    result = health_and_composition(delta, np.array([1000, 3000]),
                                    PARAMS["reference_nox_kg_as_NO2"], PARAMS)
    assert result["global_ozone_change_Tg"] == pytest.approx(0.3)
    assert result["population_weighted_ozone_pptv"] == pytest.approx(2500)
    assert result["population_weighted_pm25_ng_m3"] == pytest.approx(250)
    assert result["ozone_mortalities_per_year"] == pytest.approx(1000 * .00049 * .14)
    assert result["pm25_mortalities_per_year"] == pytest.approx(1000 * .65 * .007 * .01)
