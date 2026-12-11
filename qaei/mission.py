"""Transparent basic cruise mission: great circle, ISA and energy-form Breguet."""
from __future__ import annotations
import math

G = 9.80665
R_AIR = 287.05
GAMMA_AIR = 1.4
EARTH_RADIUS_M = 6371000.0


def great_circle_distance_m(origin_lat_lon, destination_lat_lon):
    """Spherical haversine distance; coordinate ordering is latitude, longitude."""
    for lat, lon in [origin_lat_lon, destination_lat_lon]:
        if not math.isfinite(lat + lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Invalid airport latitude/longitude")
    p1, l1 = map(math.radians, origin_lat_lon)
    p2, l2 = map(math.radians, destination_lat_lon)
    a = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin((l2-l1)/2)**2
    a = min(1.0, max(0.0, a))
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


def isa_atmosphere(altitude_m):
    """ISA lapse-rate troposphere and isothermal 11–20 km layer; Pa and K."""
    if not math.isfinite(altitude_m) or not 0 <= altitude_m <= 20000:
        raise ValueError("Basic ISA supports 0 to 20,000 m")
    h = min(altitude_m, 11000.)
    temperature = 288.15 - .0065*h
    pressure = 101325. * (temperature/288.15)**(G/(R_AIR*.0065))
    if altitude_m > 11000:
        pressure *= math.exp(-G*(altitude_m-11000)/(R_AIR*temperature))
    return temperature, pressure


def breguet_fuel_kg(end_mass_kg, distance_m, lift_to_drag, efficiency, lhv_J_kg):
    """F = m_end expm1(g D / [(L/D) eta Q]); all inputs use SI units."""
    if (not all(math.isfinite(v) for v in [end_mass_kg, distance_m, lift_to_drag, efficiency, lhv_J_kg])
            or min(end_mass_kg, lift_to_drag, efficiency, lhv_J_kg) <= 0
            or distance_m < 0 or efficiency > 1):
        raise ValueError("Invalid mass, range, L/D, efficiency or heating value")
    return end_mass_kg * math.expm1(G*distance_m/(lift_to_drag*efficiency*lhv_J_kg))


def cruise_mission(config):
    c = config
    if not 0 <= c['load_factor'] <= 1 or c['seats'] <= 0 or c['engine_count'] != 2:
        raise ValueError("Invalid legacy seating/load/engine count")
    mass_keys = ['operating_empty_mass_kg', 'passenger_and_baggage_mass_kg',
                 'cargo_mass_kg', 'reserve_fuel_kg']
    if any(not math.isfinite(c[k]) or c[k] < 0 for k in mass_keys):
        raise ValueError("Mass inputs must be finite and nonnegative")
    if not 0 < c['mach'] < 1 or not 0 <= c['cruise_altitude_m'] <= 40000*.3048:
        raise ValueError("Cruise Mach/altitude outside assumed subsonic case limits")
    distance = great_circle_distance_m(c['origin_lat_lon_deg'], c['destination_lat_lon_deg'])
    if distance <= 0:
        raise ValueError("Cruise route must have nonzero length")
    passengers = c['seats'] * c['load_factor']
    payload = passengers*c['passenger_and_baggage_mass_kg'] + c['cargo_mass_kg']
    end_mass = c['operating_empty_mass_kg'] + payload + c['reserve_fuel_kg']
    fuel = breguet_fuel_kg(end_mass, distance, c['lift_to_drag'], c['overall_efficiency'],
                          c['fuel_lower_heating_value_J_kg'])
    if end_mass + fuel > c['maximum_takeoff_mass_kg']:
        raise ValueError("Cruise-start mass exceeds MTOW (already infeasible before climb)")
    if fuel + c['reserve_fuel_kg'] > c['fuel_capacity_kg']:
        raise ValueError("Cruise fuel plus reserves exceed tank capacity")
    temperature, pressure = isa_atmosphere(c['cruise_altitude_m'])
    speed = c['mach'] * math.sqrt(GAMMA_AIR*R_AIR*temperature)
    duration = distance/speed
    return {'distance_km': distance/1000, 'duration_s': duration,
            'true_airspeed_m_s': speed, 'temperature_K': temperature,
            'pressure_Pa': pressure, 'expected_passengers': passengers,
            'payload_kg': payload, 'end_cruise_mass_kg': end_mass,
            'start_cruise_mass_kg': end_mass+fuel, 'fuel_burn_kg': fuel,
            'mean_aircraft_fuel_flow_kg_s': fuel/duration,
            'mean_engine_fuel_flow_kg_s': fuel/duration/c['engine_count']}
