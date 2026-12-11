"""Physical limits, independent numerical fuel integration and BFFM2 oracle."""
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from qaei.mission import (G, EARTH_RADIUS_M, breguet_fuel_kg, great_circle_distance_m,
                          isa_atmosphere, cruise_mission)
from qaei.emissions import calculate, cruise_indices, loglog_ei


@pytest.fixture
def config():
    return json.loads((Path(__file__).parents[1]/'config/legacy_basic.json').read_text())


def test_airport_coordinates_and_engine_card_transcription(config):
    assert config['destination_lat_lon_deg'] == pytest.approx([42+21/60+47/3600,-71-23/3600])
    assert config['origin_lat_lon_deg'] == pytest.approx([51+28/60+39/3600,-27/60-41/3600])
    assert config['engine_nvpm_number_ei_per_kg'] == [3.25e14,4.07e13,4.01e14,3.12e14]


def test_geodesic_limits_and_reverse_route():
    assert great_circle_distance_m([0,0],[0,0]) == 0
    assert great_circle_distance_m([0,0],[0,90]) == pytest.approx(np.pi*EARTH_RADIUS_M/2)
    assert great_circle_distance_m([51,-.5],[42,-71]) == pytest.approx(great_circle_distance_m([42,-71],[51,-.5]))


def test_isa_reference_values():
    assert isa_atmosphere(0) == (288.15,101325.)
    t,p = isa_atmosphere(11000)
    assert t == pytest.approx(216.65)
    assert p == pytest.approx(22632., rel=2e-5)
    assert isa_atmosphere(12000)[1] < p


def test_breguet_against_numerical_mass_ode(config):
    m=cruise_mission(config)
    k=G/(config['lift_to_drag']*config['overall_efficiency']*config['fuel_lower_heating_value_J_kg'])
    # Independently integrate dm/dx = -D/(eta Q) from computed start mass.
    solution=solve_ivp(lambda x,y:-k*y,[0,m['distance_km']*1000],
                       [m['start_cruise_mass_kg']],rtol=1e-11,atol=1e-7)
    assert solution.y[0,-1] == pytest.approx(m['end_cruise_mass_kg'],rel=1e-10)
    assert m['mean_engine_fuel_flow_kg_s']*2*m['duration_s'] == pytest.approx(m['fuel_burn_kg'])
    assert breguet_fuel_kg(70000,0,20,.3,43.2e6) == 0


def test_loglog_power_law_and_reject_extrapolation():
    assert loglog_ei(2,[1,4],[10,160]) == pytest.approx(40)
    with pytest.raises(ValueError): loglog_ei(5,[1,4],[10,160])
    with pytest.raises(ValueError): loglog_ei(2,[1,4],[0,160])


def test_nox_matches_independent_pycontrails_implementation(config):
    from pycontrails.models.emissions import gaseous
    m=cruise_mission(config); own=cruise_indices(config,m)
    profile=gaseous.nitrogen_oxide_emissions_index_profile_ffm2(
        *config['engine_fuel_flow_kg_s'],
        *[v/1000 for v in config['engine_nox_ei_g_kg']])
    oracle=gaseous.estimate_nox_ffm2(profile,
        np.array([m['mean_engine_fuel_flow_kg_s']]),np.array([m['true_airspeed_m_s']]),
        np.array([m['pressure_Pa']]),np.array([m['temperature_K']]),np.array([0.]))
    assert own['nox_ei_g_kg']/1000 == pytest.approx(float(oracle[0]),rel=1e-12)


def test_emission_units_annualisation_and_saf(config):
    r=calculate(config); b=r['per_flight']['BAU'];a=r['annual']['BAU'];s=r['annual']['SAF']
    assert a['fuel_kg'] == pytest.approx(b['fuel_kg']*730)
    assert a['co2_kg'] == pytest.approx(a['fuel_kg']*3.16)
    assert b['nvpm_mass_kg'] == pytest.approx(b['fuel_kg']*r['emission_indices_BAU']['nvpm_mass_ei_mg_kg']*1e-6)
    assert s['nox_kg_as_NO2'] == pytest.approx(a['nox_kg_as_NO2']*.95)
    assert s['nvpm_number_particles'] == pytest.approx(a['nvpm_number_particles']*.5)
    assert s['nvpm_mass_kg'] is None
    assert s['fuel_kg'] == a['fuel_kg']


def test_more_mass_means_more_fuel_and_infeasible_mission_is_rejected(config):
    base=cruise_mission(config)['fuel_burn_kg']
    config['operating_empty_mass_kg'] += 5000
    assert cruise_mission(config)['fuel_burn_kg'] > base
    config['operating_empty_mass_kg'] = 90000
    with pytest.raises(ValueError,match='MTOW'): cruise_mission(config)
