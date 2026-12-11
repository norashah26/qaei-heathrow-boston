"""Tutorial 3 p16 prep_pycontrails_input: build real Flight inputs, not EF results."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from pycontrails import Flight,JetA
from qaei.emissions import calculate
from qaei.gridding import arc_basis,arc_positions


def prep_pycontrails_input(config, departure, *, scenario='BAU', spacing_km=10., archive_waypoints=None):
    """Mean-flow cruise, linearly decreasing mass; no meteorological download.

    Tutorial asks for aircraft-total fuel flow, per-fuel particle-number EI,
    aircraft mass, wingspan, altitude, Mach, coordinates and UTC timestamps.
    Provide these explicitly so CoCiP need not substitute performance/emissions.
    """
    if scenario not in ('BAU','SAF'):
        raise ValueError('Scenario must be BAU or SAF')
    if not math.isfinite(spacing_km) or not 0<spacing_km<=30:
        raise ValueError('Waypoint spacing must be >0 and <=30 km for CoCiP')
    stamp=pd.Timestamp(departure)
    if pd.isna(stamp):
        raise ValueError('Departure must be a valid timestamp')
    if stamp.tzinfo is None:
        stamp=stamp.tz_localize('UTC')
    stamp=stamp.tz_convert('UTC')
    c=dict(config)
    if archive_waypoints is not None:
        points=np.asarray(archive_waypoints,float)
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError('Archive waypoints must be finite [N,2] longitude/latitude')
        c['origin_lat_lon_deg']=points[0,::-1].tolist()
        c['destination_lat_lon_deg']=points[-1,::-1].tolist()
    result=calculate(c);m=result['mission']
    u,v,angle=arc_basis(c['origin_lat_lon_deg'],c['destination_lat_lon_deg'])
    # Subdivide the preserved archive polyline if a requested spacing requires it.
    if archive_waypoints is None:
        fractions=np.linspace(0,1,math.ceil(m['distance_km']/spacing_km)+1)
        lat,lon=arc_positions(u,v,fractions*angle)
        geometry='true_BOS_great_circle'
    else:
        from qaei.mission import great_circle_distance_m
        segments=np.array([great_circle_distance_m(a[::-1],b[::-1]) for a,b in zip(points[:-1],points[1:])])
        if np.any(segments<=0):
            raise ValueError('Archive trajectory has repeated waypoints')
        distance=segments.sum()
        if not np.isclose(distance,m['distance_km']*1000,rtol=1e-6):
            raise ValueError('Archive is not the assumed shortest great-circle route')
        original=np.r_[0,np.cumsum(segments)]/distance
        fractions=np.sort(np.r_[original,np.linspace(0,1,math.ceil(distance/1000/spacing_km)+1)])
        # Cumulative sums can put the last original point infinitesimally below 1;
        # np.unique alone would retain both and round them to duplicate timestamps.
        fractions=fractions[np.r_[True,np.diff(fractions)>1e-12]]
        fractions[0]=0.;fractions[-1]=1.
        lat,lon=arc_positions(u,v,fractions*angle)
        geometry='archive_geometry_great_circle'
    times=stamp.tz_localize(None).to_datetime64().astype('datetime64[ns]') + np.rint(fractions*m['duration_s']*1e9).astype('timedelta64[ns]')
    particle_ei=result['emission_indices_BAU']['nvpm_number_ei_per_kg']*(.5 if scenario=='SAF' else 1)
    df=pd.DataFrame({'longitude':lon,'latitude':lat,'altitude':c['cruise_altitude_m'],
                     'time':times,'true_airspeed':m['true_airspeed_m_s'],
                     'mach_number':c['mach'],'aircraft_mass':m['start_cruise_mass_kg']-fractions*m['fuel_burn_kg'],
                     'fuel_flow':m['mean_aircraft_fuel_flow_kg_s'],
                     'engine_efficiency':c['overall_efficiency'],'nvpm_ei_n':particle_ei})
    fuel=JetA(q_fuel=c['fuel_lower_heating_value_J_kg'],ei_co2=c['co2_ei_kg_kg'],ei_h2o=1.24,
              **({'ei_so2':0.,'ei_sulphates':0.} if scenario=='SAF' else {}))
    flight=Flight(df,attrs={'aircraft_type':'A21N','wingspan':35.80,
                           'engine_uid':c['engine_uid'],'flight_id':f'{geometry}_{scenario}_{stamp.strftime("%Y%m%dT%H%M%S")}',
                           'scenario':scenario,'geometry':geometry},fuel=fuel)
    lengths=flight.segment_length()
    if np.nanmax(lengths)>40000 or not np.all(np.diff(times)>np.timedelta64(0,'ns')):
        raise ValueError('Nonmonotone times or CoCiP segment-length limit exceeded')
    required={'engine_efficiency','fuel_flow','aircraft_mass','nvpm_ei_n','wingspan'}
    if not required.issubset(set(flight.data)|set(flight.attrs)):
        raise ValueError('Missing explicitly supplied CoCiP aircraft fields')
    metadata={
        'status':'prepared aircraft/trajectory input only; no contrail simulation performed',
        'geometry':geometry,'scenario':scenario,'departure_UTC':stamp.isoformat(),
        'arrival_UTC':pd.Timestamp(times[-1]).tz_localize('UTC').isoformat(),
        'waypoints':len(df),'distance_km':m['distance_km'],
        'maximum_segment_length_m':float(np.nanmax(lengths)),
        'aircraft_attributes':flight.attrs,'mean_aircraft_fuel_flow_kg_s':m['mean_aircraft_fuel_flow_kg_s'],
        'particle_number_EI_per_kg_fuel':particle_ei,
        'fuel_used_by_CoCiP':{'q_fuel_J_kg':fuel.q_fuel,'ei_h2o_kg_kg':fuel.ei_h2o,'ei_co2_kg_kg':fuel.ei_co2},
        'CoCiP_parameters_to_preserve_inputs':{'process_emissions':False,'aircraft_performance':None,'nvpm_ei_n_enhancement_factor':1.0},
        'warnings':[
            'Same Q, water EI, efficiency and fuel burn for BAU/SAF; only particle number differs in CoCiP inputs.',
            'Fuel water EI 1.24 from T1 p8 and wingspan 35.80 m from T1 p17. Fuel sulphur fields are not used by this CoCiP input stage.',
            'JetA other default composition fields are not course-prescribed measurements and must not be used to calculate additional emissions.',
            'Constant mean fuel flow and linear mass decrease match its integrated fuel; this is not a measured flight profile.',
            'Aircraft trajectory alone is insufficient: real weather and radiation, adequate lifecycle buffers, and convergence checks remain necessary.',
            'Archive geometry is an input sensitivity, not a reproduction of unknown original altitude/engine/model settings.']}
    return flight,metadata


def load_prepared_flight(csv_path: Path, metadata_path: Path):
    """Reload a saved pair without silently reverting relevant JetA properties."""
    metadata=json.loads(metadata_path.read_text())
    properties=metadata['fuel_used_by_CoCiP']
    fuel=JetA(q_fuel=properties['q_fuel_J_kg'],ei_h2o=properties['ei_h2o_kg_kg'],
              ei_co2=properties['ei_co2_kg_kg'],
              **({'ei_so2':0.,'ei_sulphates':0.} if metadata['scenario']=='SAF' else {}))
    return Flight(pd.read_csv(csv_path,parse_dates=['time']),
                  attrs=metadata['aircraft_attributes'],fuel=fuel)


def write_prepared_inputs(config, series, output: Path, departure, spacing_km=10.):
    output.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for geometry,points in [('true_BOS',None),('archive_geometry',series.waypoints_lon_lat)]:
        for scenario in ('BAU','SAF'):
            flight,metadata=prep_pycontrails_input(config,departure,scenario=scenario,
                                      spacing_km=spacing_km,archive_waypoints=points)
            stem=f'{geometry}_{scenario}'
            flight.dataframe.to_csv(output/f'{stem}_flight.csv',index=False)
            (output/f'{stem}_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
            inventory.append({'flight_csv':f'{stem}_flight.csv','metadata_json':f'{stem}_metadata.json',
                              'scenario':scenario,'geometry':geometry,'waypoints':metadata['waypoints']})
    (output/'input_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    return inventory
