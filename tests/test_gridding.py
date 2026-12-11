"""Conservation, exact known cell lengths, dateline, poles and independent geodesy."""
import json
from pathlib import Path
import numpy as np
import pytest
from pyproj import Geod
from qaei.emissions import calculate
from qaei.gridding import (route_cell_lengths,spherical_cell_area_km2,build_grid,
                           EARTH_RADIUS_M,arc_basis)


def test_spherical_area_closes_and_latitude_cells_are_smaller():
    area=spherical_cell_area_km2()
    assert area.sum() == pytest.approx(4*np.pi*(EARTH_RADIUS_M/1000)**2,rel=1e-14)
    assert area[140,0] < area[90,0]
    assert (area>0).all()


def test_exact_equator_crossings():
    grid,_=route_cell_lengths([0,.25],[0,2.75])
    assert grid[90,180:183]/grid.sum() == pytest.approx([.3,.4,.3],abs=1e-12)
    assert np.count_nonzero(grid)==3
    assert grid.sum() == pytest.approx(EARTH_RADIUS_M*np.radians(2.5))


def test_dateline_is_short_and_does_not_draw_across_globe():
    grid,_=route_cell_lengths([0,179.5],[0,-179.5])
    assert grid.sum() == pytest.approx(EARTH_RADIUS_M*np.radians(1.))
    assert np.count_nonzero(grid)==2
    assert grid[90,359] == pytest.approx(grid[90,0])


def test_meridian_crosses_latitude_boundaries():
    grid,_=route_cell_lengths([.25,.5],[2.75,.5])
    assert grid[90:93,180]/grid.sum() == pytest.approx([.3,.4,.3],abs=1e-12)


def test_pole_crossing_conserves_distance():
    grid,_=route_cell_lengths([80,0],[80,180])
    assert grid.sum() == pytest.approx(EARTH_RADIUS_M*np.radians(20))
    assert np.isfinite(grid).all()
    assert (grid>=0).all()


@pytest.fixture
def config():
    return json.loads((Path(__file__).parents[1]/'config/legacy_basic.json').read_text())


def test_reverse_leg_matches(config):
    start,end=config['origin_lat_lon_deg'],config['destination_lat_lon_deg']
    forward,_=route_cell_lengths(start,end);reverse,_=route_cell_lengths(end,start)
    np.testing.assert_allclose(forward,reverse,atol=1e-6,rtol=1e-10)


def test_actual_route_against_independent_dense_pyproj_midpoints(config):
    start,end=config['origin_lat_lon_deg'],config['destination_lat_lon_deg']
    exact,_=route_cell_lengths(start,end)
    geod=Geod(a=EARTH_RADIUS_M,b=EARTH_RADIUS_M)
    azimuth,_,distance=geod.inv(start[1],start[0],end[1],end[0])
    n=200000
    lon,lat,_=geod.fwd(np.full(n,start[1]),np.full(n,start[0]),np.full(n,azimuth),
                       (np.arange(n)+.5)*distance/n)
    sample=np.zeros((180,360))
    i=np.floor(lat+90).astype(int);j=np.floor((lon+180)%360).astype(int)
    np.add.at(sample,(i,j),distance/n)
    # Independent midpoint approximation should converge to analytic allocation.
    assert np.abs(sample-exact).sum()/distance < .0006


def test_all_emissions_and_area_normalisation_conserve_mass(config,tmp_path):
    result=calculate(config);grid,_=build_grid(config,result)
    for key,total in result['annual']['BAU'].items():
        assert grid[key].sum().item() == pytest.approx(total,rel=1e-12)
    recovered=(grid['fuel_density_kg_km2']*grid['cell_area_km2']).sum().item()
    assert recovered == pytest.approx(result['annual']['BAU']['fuel_kg'],rel=1e-12)
    assert grid['fuel_kg'].shape==(1,180,360)
    np.testing.assert_array_equal(grid['altitude_bounds'].values,[[11000,11100]])
    grid.to_netcdf(tmp_path/'grid.nc')
    import xarray as xr
    with xr.open_dataset(tmp_path/'grid.nc') as saved:
        assert saved['fuel_kg'].sum().item() == pytest.approx(recovered)
        assert saved['nox_kg_as_NO2'].attrs['units']=='kg'


def test_reject_ambiguous_and_zero_length_arcs():
    with pytest.raises(ValueError): arc_basis([0,0],[0,180])
    with pytest.raises(ValueError): arc_basis([0,0],[0,0])
