"""Metric units, signed EF, explicit NOx basis and paired model inputs."""
import json
from pathlib import Path
import numpy as np
import pytest
from qaei.climate import contrail_ef_to_tco2e,nox_to_tco2e,calculate_climate
from qaei.contrails import ContrailYear
from qaei.emissions import calculate
from qaei.contrail_inputs import prep_pycontrails_input,load_prepared_flight,write_prepared_inputs

ROOT=Path(__file__).parents[1]


@pytest.fixture
def config(): return json.loads((ROOT/'config/legacy_basic.json').read_text())


@pytest.fixture
def parameters(): return json.loads((ROOT/'config/climate_basic.json').read_text())


def test_energy_units_zero_sign_and_linear_scaling(parameters):
    # One tonne CO2's 100-year integrated forcing in joules, adjusted for efficacy.
    energy=1000*8.8e-14*5.1e14*(365*24*3600)/.42
    assert contrail_ef_to_tco2e(energy,parameters)==pytest.approx(1.)
    np.testing.assert_allclose(contrail_ef_to_tco2e(np.array([-energy,0,2*energy]),parameters),[-1,0,2])
    with pytest.raises(ValueError):contrail_ef_to_tco2e(np.nan,parameters)


def test_nox_basis_equivalence(parameters):
    assert nox_to_tco2e(46,mass_basis='NO2',parameters=parameters)==pytest.approx(
        nox_to_tco2e(14,mass_basis='N',parameters=parameters))
    assert nox_to_tco2e(1000,mass_basis='NO2',parameters=parameters)==pytest.approx(34.7)
    with pytest.raises(ValueError):nox_to_tco2e(1,mass_basis='NO',parameters=parameters)


def test_annual_component_sums_distance_scaling_and_unknown_saf(config,parameters):
    emissions=calculate(config)
    series=ContrailYear(np.arange('2019-01-01','2020-01-01',dtype='datetime64[D]'),
                        np.ones(365)*1e12,emissions['mission']['distance_km']/2,
                        np.array([[-.46,51.48],[-71.01,43.466]]))
    r=calculate_climate(emissions,series,parameters)
    assert r['contrail_accounting']['distance_scaled_annual_EF_J']==pytest.approx(2*730e12)
    assert r['BAU']['sum_of_three_components']==pytest.approx(sum(r['BAU'][k] for k in ['CO2','NOx','contrails']))
    assert r['SAF']['contrails'] is None and r['SAF']['sum_of_three_components'] is None
    assert r['SAF']['NOx']==pytest.approx(.95*r['BAU']['NOx'])
    assert r['SAF_restricted_case_holding_contrail_EF_fixed']['contrails']==r['BAU']['contrails']


def test_paired_inputs_keep_performance_and_halve_only_particle_ei(config):
    bau,meta=prep_pycontrails_input(config,'2019-01-01T09:00:00Z')
    saf,_=prep_pycontrails_input(config,'2019-01-01T09:00:00Z',scenario='SAF')
    for name in ['longitude','latitude','altitude','time','fuel_flow','aircraft_mass','engine_efficiency','true_airspeed']:
        np.testing.assert_array_equal(bau[name],saf[name])
    np.testing.assert_allclose(saf['nvpm_ei_n'],.5*bau['nvpm_ei_n'])
    assert bau.fuel.q_fuel==saf.fuel.q_fuel==43.2e6
    assert bau.fuel.ei_h2o==saf.fuel.ei_h2o==1.24
    assert meta['CoCiP_parameters_to_preserve_inputs']['process_emissions'] is False
    assert meta['mean_aircraft_fuel_flow_kg_s']==pytest.approx(2*calculate(config)['mission']['mean_engine_fuel_flow_kg_s'])


def test_input_mass_time_geometry_and_fuel_integral(config):
    flight,meta=prep_pycontrails_input(config,'2019-01-01T09:00:00Z')
    duration=(flight['time'][-1]-flight['time'][0])/np.timedelta64(1,'s')
    fuel=flight['fuel_flow'][0]*duration
    assert flight['aircraft_mass'][0]-flight['aircraft_mass'][-1]==pytest.approx(fuel)
    assert duration==pytest.approx(calculate(config)['mission']['duration_s'])
    assert meta['maximum_segment_length_m']<=10000.001
    np.testing.assert_allclose([flight['latitude'][-1],flight['longitude'][-1]],config['destination_lat_lon_deg'],atol=1e-10)
    assert str(flight['time'][0])=='2019-01-01T09:00:00.000000000'


def test_timezone_conversion_and_invalid_inputs(config):
    f,_=prep_pycontrails_input(config,'2019-01-01T10:00:00+01:00')
    assert str(f['time'][0]).startswith('2019-01-01T09:00:00')
    with pytest.raises(ValueError):prep_pycontrails_input(config,'NaT')
    with pytest.raises(ValueError):prep_pycontrails_input(config,'2019-01-01',spacing_km=50)


def test_saved_flight_roundtrip_preserves_units_and_attributes(config,tmp_path):
    f,m=prep_pycontrails_input(config,'2019-01-01T09:00:00Z',scenario='SAF')
    f.dataframe.to_csv(tmp_path/'flight.csv',index=False)
    (tmp_path/'meta.json').write_text(json.dumps(m))
    loaded=load_prepared_flight(tmp_path/'flight.csv',tmp_path/'meta.json')
    for name in ['fuel_flow','aircraft_mass','nvpm_ei_n']:
        np.testing.assert_allclose(loaded[name],f[name],rtol=1e-14)
    assert loaded.attrs==f.attrs
    assert loaded.fuel.q_fuel==f.fuel.q_fuel


def test_archive_and_true_geometry_exports_have_unique_times(config,tmp_path):
    from qaei.gridding import arc_basis,arc_positions
    u,v,a=arc_basis([51.468,-.455],[43.466,-71.01])
    lat,lon=arc_positions(u,v,np.linspace(0,a,517))
    points=np.column_stack([lon,lat])
    series=ContrailYear(np.array(['2019-01-01'],dtype='datetime64[D]'),np.array([0.]),5168.,points)
    inventory=write_prepared_inputs(config,series,tmp_path,'2019-01-01T09:00:00Z')
    assert len(inventory)==4
    for record in inventory:
        flight=load_prepared_flight(tmp_path/record['flight_csv'],tmp_path/record['metadata_json'])
        assert np.all(np.diff(flight['time'])>np.timedelta64(0,'ns'))
        assert np.nanmax(flight.segment_length())<=10000.001
