"""Basic BFFM2 NOx and explicitly provisional nvPM fuel-flow interpolation."""
from __future__ import annotations
import math
import numpy as np
from qaei.mission import cruise_mission


def loglog_ei(fuel_flow, reference_flows, indices):
    """Piecewise log/log interpolation; reject extrapolation instead of clipping."""
    x, y = np.asarray(reference_flows, float), np.asarray(indices, float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(x <= 0) or np.any(y <= 0) or np.any(np.diff(x) <= 0)):
        raise ValueError("Log interpolation needs ordered positive finite flows and EIs")
    if not math.isfinite(fuel_flow) or not x[0] <= fuel_flow <= x[-1]:
        raise ValueError(f"Reference flow {fuel_flow} outside tabulated interpolation range {x[0]}–{x[-1]}")
    return float(np.exp(np.interp(np.log(fuel_flow), np.log(x), np.log(y))))


def cruise_indices(config, mission):
    c, m = config, mission
    q = c['specific_humidity_kg_kg']
    if not math.isfinite(q) or not 0 <= q < 1:
        raise ValueError("Specific humidity must be a mass fraction in [0,1)")
    theta, delta = m['temperature_K']/288.15, m['pressure_Pa']/101325.
    reference_flow = m['mean_engine_fuel_flow_kg_s'] * theta**3.8/delta * math.exp(.2*c['mach']**2)
    reference_flows = np.asarray(c['engine_fuel_flow_kg_s']) * np.asarray(c['installation_factors'])
    nox_sl = loglog_ei(reference_flow, reference_flows, c['engine_nox_ei_g_kg'])
    correction = (delta**1.02/theta**3.3)**.5 * math.exp(-19*(q-.00634))
    return {'reference_engine_fuel_flow_kg_s': reference_flow,
            'nox_reference_ei_g_kg': nox_sl, 'nox_ambient_correction': correction,
            'nox_ei_g_kg': nox_sl*correction,
            'nvpm_mass_ei_mg_kg': loglog_ei(reference_flow, reference_flows, c['engine_nvpm_mass_ei_mg_kg']),
            'nvpm_number_ei_per_kg': loglog_ei(reference_flow, reference_flows, c['engine_nvpm_number_ei_per_kg'])}


def calculate(config):
    """One representative cruise flight and 365×2 annual operations, BAU/SAF."""
    c = config
    if c['days_per_year'] != 365 or c['flights_per_day'] != 2:
        raise ValueError("This case uses 2019: 365 days and one round trip daily")
    m = cruise_mission(c)
    ei = cruise_indices(c, m)
    fuel = m['fuel_burn_kg']
    if not math.isfinite(c['co2_ei_kg_kg']) or c['co2_ei_kg_kg'] <= 0:
        raise ValueError("CO2 EI must be finite and positive")
    bau = {'fuel_kg': fuel, 'co2_kg': fuel*c['co2_ei_kg_kg'],
           'nox_kg_as_NO2': fuel*ei['nox_ei_g_kg']/1000,
           'nvpm_mass_kg': fuel*ei['nvpm_mass_ei_mg_kg']/1e6,
           'nvpm_number_particles': fuel*ei['nvpm_number_ei_per_kg']}
    saf = dict(bau)
    saf['nox_kg_as_NO2'] *= .95
    saf['nvpm_number_particles'] *= .5
    saf['nvpm_mass_kg'] = None  # Particle-number reduction does not prescribe mass reduction.
    n = c['days_per_year']*c['flights_per_day']
    return {'status': 'basic cruise emissions with provisional mission inputs and nvPM method',
            'annual_flights': n, 'mission': m, 'emission_indices_BAU': ei,
            'per_flight': {'BAU': bau, 'SAF': saf},
            'annual': {name: {k: (v*n if v is not None else None) for k,v in values.items()}
                       for name, values in [('BAU',bau),('SAF',saf)]},
            'assumptions': c['provenance'],
            'limitations': [
                'Great-circle airport-to-airport distance treated entirely as cruise; no LTO/climb/descent or wind.',
                'Constant ISA altitude, Mach, L/D and overall efficiency; mean cruise fuel flow used for all EIs.',
                'Same representative fuel burn/emissions on outbound and return legs; 730 flights/year.',
                'MTOW and tank checks are necessary, not sufficient: pre-cruise fuel/runway/payload limits not modelled.',
                'nvPM uses log-log interpolation at the equivalent reference flow without an additional ambient correction.',
                'SAF: unchanged fuel burn/CO2 under controlled assumptions, NOx ×0.95, particle number ×0.5; mass unspecified.',
                'True BOS tutorial coordinate used; supplied contrail archive has a different endpoint.',
                'NOx expressed as NO2-equivalent mass, not nitrogen mass; no NOx climate factor applied here.']}


def sensitivity(config):
    """One-at-a-time illustrative sensitivity, not confidence bounds."""
    cases = [('overall_efficiency', .27), ('overall_efficiency', .33),
             ('lift_to_drag', 18.), ('lift_to_drag', 22.),
             ('operating_empty_mass_kg',45000.), ('operating_empty_mass_kg',55000.),
             ('cruise_altitude_m',10000.), ('cruise_altitude_m',12000.)]
    base = calculate(config)['annual']['BAU']
    rows = []
    for parameter, value in cases:
        changed = dict(config); changed[parameter] = value
        totals = calculate(changed)['annual']['BAU']
        rows.append({'parameter':parameter, 'value':value,
                     **totals, 'fuel_change_percent':100*(totals['fuel_kg']/base['fuel_kg']-1),
                     'nox_change_percent':100*(totals['nox_kg_as_NO2']/base['nox_kg_as_NO2']-1)})
    return rows
