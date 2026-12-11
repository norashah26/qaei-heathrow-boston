"""Course basic GWP100 conversions; signed contrail EF is integrated energy [J]."""
from __future__ import annotations
import math
import numpy as np
from qaei.contrails import summarize


def contrail_ef_to_tco2e(ef_J, parameters):
    """Cancel AGWP's year with seconds/year, then J/(J/kg) gives kg CO2e.

    This is an absolute equivalent MASS, not the dimensionless contrail-to-CO2
    GWP ratio in the tutorial's intermediate equation. It applies the course's
    global-average efficacy to a route as an explicit approximate convention.
    """
    if parameters['metric'] != 'GWP100':
        raise ValueError('These conversion constants support GWP100 only')
    keys=['contrail_erf_rf_ratio','co2_agwp100_yr_W_m2_per_kg',
          'earth_surface_area_m2','seconds_per_metric_year']
    if any(not math.isfinite(parameters[k]) or parameters[k]<=0 for k in keys):
        raise ValueError('Climate conversion constants must be finite and positive')
    ef=np.asarray(ef_J,dtype=float)
    if not np.isfinite(ef).all():
        raise ValueError('Contrail EF must be finite')
    joules_per_kg=(parameters['co2_agwp100_yr_W_m2_per_kg']
                   *parameters['earth_surface_area_m2']*parameters['seconds_per_metric_year'])
    answer=ef*parameters['contrail_erf_rf_ratio']/joules_per_kg/1000
    return answer.item() if answer.ndim==0 else answer


def nox_to_tco2e(mass_kg, *, mass_basis, parameters):
    """Explicit mass basis prevents the 46/14 error; factor is for kg NO2."""
    if not math.isfinite(mass_kg) or mass_kg<0:
        raise ValueError('NOx mass must be finite and nonnegative')
    if mass_basis not in ('NO2','N'):
        raise ValueError('NOx mass_basis must explicitly be NO2 or N')
    factor=parameters['nox_gwp_kg_co2e_per_kg_NO2']
    if not math.isfinite(factor):
        raise ValueError('NOx GWP must be finite')
    mass_NO2=mass_kg if mass_basis=='NO2' else mass_kg*46/14
    return mass_NO2*factor/1000


def calculate_climate(emissions, series, parameters):
    if parameters['contrail_distance_convention'] != 'EF_per_km_scaled_to_mission_distance':
        raise ValueError('Unsupported distance convention; change explicitly in code and documentation')
    contrails=summarize(series)
    if emissions['annual_flights'] != contrails['annual_flights']:
        raise ValueError('Mission and contrail annualisation differ')
    distance=emissions['mission']['distance_km']
    ratio=distance/series.distance_km
    native=contrails['annual_contrail_energy_forcing_J']
    scaled=native*ratio
    co2_bau=emissions['annual']['BAU']['co2_kg']/1000
    nox_bau=nox_to_tco2e(emissions['annual']['BAU']['nox_kg_as_NO2'],mass_basis='NO2',parameters=parameters)
    contrail_bau=contrail_ef_to_tco2e(scaled,parameters)
    co2_saf=emissions['annual']['SAF']['co2_kg']/1000
    nox_saf=nox_to_tco2e(emissions['annual']['SAF']['nox_kg_as_NO2'],mass_basis='NO2',parameters=parameters)
    return {
        'status':'partial basic GWP100 estimate with provisional emissions and archived contrail geometry',
        'metric':'GWP100','units':'tCO2e for one year of operations',
        'BAU':{'CO2':co2_bau,'NOx':nox_bau,'contrails':contrail_bau,
               'sum_of_three_components':co2_bau+nox_bau+contrail_bau},
        'SAF':{'CO2':co2_saf,'NOx':nox_saf,'contrails':None,'sum_of_three_components':None},
        'SAF_restricted_case_holding_contrail_EF_fixed':{
            'CO2':co2_saf,'NOx':nox_saf,'contrails':contrail_bau,
            'sum_of_three_components':co2_saf+nox_saf+contrail_bau,
            'note':'Restricted-model accounting case only, not a SAF contrail prediction.'},
        'CO2_plus_NOx_benefit_of_SAF_tco2e':co2_bau+nox_bau-co2_saf-nox_saf,
        'contrail_accounting':{
            'native_archive_distance_km':series.distance_km,'mission_distance_km':distance,
            'distance_scaling_ratio':ratio,'native_annual_EF_J':native,'distance_scaled_annual_EF_J':scaled,
            'native_archive_tco2e':contrail_ef_to_tco2e(native,parameters),
            'distance_scaled_tco2e':contrail_bau,
            'scaled_positive_EF_J':contrails['annual_positive_energy_forcing_J']*ratio,
            'scaled_negative_EF_J':contrails['annual_negative_energy_forcing_J']*ratio,
            'warming_flights_percent':contrails['warming_flights_percent'],
            'cooling_flights_percent':contrails['cooling_flights_percent'],
            'net_zero_flights_percent':contrails['net_zero_flights_percent']},
        'parameters':parameters,
        'limitations':[
            'GWP100 is a 100-year integrated comparison, not present-day RF, annual damage or GWP*.',
            'NOx factor is a global aviation approximation and includes net chemical climate effects; do not add ozone climate forcing again.',
            'Course global-average contrail efficacy 0.42 is applied approximately to route totals; efficacy is uncertain and not route-specific.',
            'Distance scaling follows course EF/km convention but does not correct the archived endpoint or meteorology.',
            'SAF contrail response is unknown until matched model runs; null is intentional. No lifecycle CO2 credit.',
            'These three components do not include every aviation climate effect; no monetary or health damage calculation yet.']}
