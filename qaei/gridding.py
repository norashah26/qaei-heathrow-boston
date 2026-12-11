"""Conservative allocation of a spherical great circle to the course's 1° grid.

Split at actual latitude/longitude cell boundaries, rather than assigning sparse
waypoints to cells. Fuel is uniform per distance (the basic mean-flow model).
The reverse leg has the same distribution, so annual mass is 730×one-way mass.
"""
from __future__ import annotations
import math
import numpy as np
from qaei.mission import EARTH_RADIUS_M, great_circle_distance_m

LAT_EDGES = np.arange(-90., 91.)
LON_EDGES = np.arange(-180., 181.)


def _unit(lat_lon):
    lat, lon = np.radians(lat_lon)
    return np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])


def arc_basis(origin, destination):
    """Position at angle t is u cos(t)+v sin(t), 0<=t<=central angle."""
    distance = great_circle_distance_m(origin, destination)
    angle = distance/EARTH_RADIUS_M
    if not 1e-12 < angle < np.pi-1e-10:
        raise ValueError("Route must be nonzero and not antipodal (ambiguous great circle)")
    u = _unit(origin)
    v = _unit(destination) - np.dot(_unit(destination), u)*u
    v /= np.linalg.norm(v)
    return u, v, angle


def arc_positions(u, v, angles):
    xyz = np.cos(angles)[...,None]*u + np.sin(angles)[...,None]*v
    lat = np.degrees(np.arctan2(xyz[...,2], np.hypot(xyz[...,0], xyz[...,1])))
    lon = np.degrees(np.arctan2(xyz[...,1], xyz[...,0]))
    return lat, lon


def cell_indices(lat, lon):
    lat, lon = np.asarray(lat), np.asarray(lon)
    # Deterministic treatment of paths lying on grid boundaries and the dateline.
    lat = np.where(np.abs(lat-np.rint(lat)) < 1e-10, np.rint(lat), lat)
    lon = np.where(np.abs(lon-np.rint(lon)) < 1e-10, np.rint(lon), lon)
    lon = (lon+180.) % 360. - 180.
    return np.clip(np.floor(lat+90).astype(int),0,179), np.floor(lon+180).astype(int)


def route_cell_lengths(origin, destination):
    """Return exact boundary-split cell lengths [m] and boundary waypoints.

    Meridians are planes through the origin; parallels have fixed z=sin(lat).
    Intersect each with u cos(t)+v sin(t), retaining roots on the short arc.
    Duplicate intersections at grid corners are merged to roundoff tolerance.
    """
    u, v, angle = arc_basis(origin, destination)
    cuts = [0., angle]
    for lon in np.radians(LON_EDGES[:-1]):
        normal = np.array([-np.sin(lon), np.cos(lon), 0.])
        a, b = np.dot(normal,u), np.dot(normal,v)
        if np.hypot(a,b) < 1e-13:  # Whole arc lies in this meridian's plane.
            continue
        root = math.atan2(-a,b)
        cuts.extend(t for n in range(-2,3) if 0 < (t := root+n*np.pi) < angle)
    amplitude = np.hypot(u[2],v[2])
    if amplitude > 1e-13:
        phase = math.atan2(v[2],u[2])
        for lat in np.radians(LAT_EDGES):
            ratio = np.sin(lat)/amplitude
            if abs(ratio) > 1+1e-13:
                continue
            offset = math.acos(float(np.clip(ratio,-1,1)))
            for root in (phase-offset,phase+offset):
                cuts.extend(t for n in range(-1,2) if 0 < (t := root+2*n*np.pi) < angle)
    cuts = np.sort(cuts)
    cuts = cuts[np.r_[True,np.diff(cuts)>1e-12]]
    if angle-cuts[-1] < 1e-12:
        cuts[-1] = angle
    mids = (cuts[:-1]+cuts[1:])/2
    lat, lon = arc_positions(u,v,mids)
    i,j = cell_indices(lat,lon)
    lengths = np.zeros((180,360))
    np.add.at(lengths,(i,j),np.diff(cuts)*EARTH_RADIUS_M)
    end_lat,end_lon = arc_positions(u,v,cuts)
    return lengths, np.column_stack([end_lon,end_lat])


def spherical_cell_area_km2():
    """A=R² Δlongitude [sin(lat_north)-sin(lat_south)], spherical Earth."""
    bands = (EARTH_RADIUS_M/1000)**2 * np.radians(1.) * np.diff(np.sin(np.radians(LAT_EDGES)))
    return np.broadcast_to(bands[:,None],(180,360)).copy()


def build_grid(config, emissions_result):
    """Annual cruise grid with one occupied 100 m altitude bin.

    The singleton altitude axis represents the occupied bin, not a hybrid-pressure
    model layer. Surface-map density is annual fuel / horizontal cell area.
    """
    import xarray as xr
    lengths, crossings = route_cell_lengths(config['origin_lat_lon_deg'],
                                            config['destination_lat_lon_deg'])
    distance_m = emissions_result['mission']['distance_km']*1000
    if not np.isclose(lengths.sum(), distance_m, rtol=1e-12, atol=1e-6):
        raise ValueError("Route lengths do not conserve mission distance")
    fractions = lengths/distance_m
    areas = spherical_cell_area_km2()
    z0 = math.floor(config['cruise_altitude_m']/100)*100
    ds = xr.Dataset(coords={'altitude': [z0+50.], 'lat': LAT_EDGES[:-1]+.5,
                            'lon': LON_EDGES[:-1]+.5, 'bounds': [0,1]})
    ds['altitude'].attrs = {'units':'m', 'bounds':'altitude_bounds',
                            'long_name':'centre of occupied 100 m cruise altitude bin'}
    ds['lat'].attrs = {'units':'degrees_north', 'bounds':'lat_bounds'}
    ds['lon'].attrs = {'units':'degrees_east', 'bounds':'lon_bounds'}
    ds['altitude_bounds'] = (('altitude','bounds'), [[z0,z0+100.]])
    ds['lat_bounds'] = (('lat','bounds'), np.column_stack([LAT_EDGES[:-1],LAT_EDGES[1:]]))
    ds['lon_bounds'] = (('lon','bounds'), np.column_stack([LON_EDGES[:-1],LON_EDGES[1:]]))
    ds['cell_area_km2'] = (('lat','lon'),areas,{'units':'km2'})
    ds['one_way_route_length_m'] = (('lat','lon'),lengths,{'units':'m'})
    for name,total in emissions_result['annual']['BAU'].items():
        units = 'particles' if name == 'nvpm_number_particles' else 'kg'
        ds[name] = (('altitude','lat','lon'), (fractions*total)[None,...],
                    {'units':units, 'long_name':f'annual BAU {name} per grid cell'})
        if not np.isclose(ds[name].sum().item(), total, rtol=1e-12):
            raise ValueError(f"Grid does not conserve {name}")
    ds['fuel_density_kg_km2'] = (('lat','lon'), ds['fuel_kg'].values.sum(axis=0)/areas,
                                {'units':'kg km-2','long_name':'annual cruise fuel burned per unit surface area'})
    ds.attrs = {'case':'Heathrow–Boston legacy, basic cruise, BAU',
                'operations':'365 days; one round trip/day; 730 identical one-way fuel distributions',
                'allocation':'Uniform fuel per distance using basic mean flow; exact great-circle boundary intersections',
                'vertical_grid':'Only occupied 100 m bin exported; all omitted altitude bins contain zero cruise emissions',
                'limitations':'Provisional mission inputs and nvPM interpolation. True BOS route differs from contrail archive.',
                'saf':'Fuel grid also applies to SAF under unchanged fuel burn; emissions variables here are BAU only.'}
    return ds,crossings
