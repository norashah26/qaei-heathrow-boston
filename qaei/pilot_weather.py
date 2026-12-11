"""Retrieve and locally subset the public ARCO ERA5 data for the pilot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

from numcodecs import get_codec
import numpy as np
import xarray as xr

URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
PRESSURE_FIELDS = {
    "temperature": "air_temperature",
    "specific_humidity": "specific_humidity",
    "u_component_of_wind": "eastward_wind",
    "v_component_of_wind": "northward_wind",
    "vertical_velocity": "lagrangian_tendency_of_air_pressure",
    "specific_cloud_ice_water_content": "specific_cloud_ice_water_content",
}
RADIATION_FIELDS = {
    "top_net_solar_radiation": "top_net_solar_radiation",
    "top_net_thermal_radiation": "top_net_thermal_radiation",
}


def read_object(key):
    # Direct HTTPS avoids cloud credential discovery and keeps retries bounded.
    command = [
        "curl", "--fail", "--silent", "--show-error", "--connect-timeout", "12",
        "--max-time", "100", f"{URL}/{key}",
    ]
    with TemporaryFile() as stream:
        for _ in range(3):
            # Reset output between attempts so a partial body cannot corrupt a retry.
            stream.seek(0)
            stream.truncate()
            result = subprocess.run(command, stdout=stream, check=False)
            if result.returncode == 0:
                stream.seek(0)
                return stream.read()
    result.check_returncode()


def fetch_weather(dest: Path, *, base_weather: Path | None = None,
                  flight_date: date = date(2019, 1, 7), extended: bool = False) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f"{kind}.nc").is_file() for kind in ("met", "radiation")):
        return

    metadata = json.loads(read_object(".zmetadata"))["metadata"]
    # Query coordinates independently to identify source indices before reading chunks.
    with xr.open_zarr(URL, consolidated=True, chunks=None) as source:
        # An extension downloads only the hours after the original cache.
        next_day = flight_date + timedelta(days=1)
        start = np.datetime64(f"{next_day}T01:00" if base_weather else f"{flight_date}T08:00")
        stop = np.datetime64(f"{next_day}T04:00" if base_weather or extended else f"{next_day}T00:00")
        first = source.indexes["time"].get_loc(start)
        last = source.indexes["time"].get_loc(stop)
        times = source.time.values[first:last + 1]
        longitude = (source.longitude.values + 180) % 360 - 180
        latitude = source.latitude.values
        pressure = source.level.values
    x = np.flatnonzero((longitude >= -95) & (longitude <= 25))
    y = np.flatnonzero((latitude >= 22) & (latitude <= 74))
    z = np.flatnonzero((pressure >= 125) & (pressure <= 400))
    attrs = {"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis", "source": URL}

    for kind, fields in (("met", PRESSURE_FIELDS), ("radiation", RADIATION_FIELDS)):
        target = dest / f"{kind}.nc"
        if target.exists():
            continue
        arrays = {}
        stride = 2 if kind == "met" else 1
        offset = 1 if base_weather and kind == "met" else 0
        hours = range(first + offset, last + 1, stride)
        for field, variable in fields.items():
            cached = dest / f"{field}.nc"
            if cached.is_file():
                arrays[variable] = xr.load_dataarray(cached)
                continue
            details = metadata[f"{field}/.zarray"]
            dimensions = metadata[f"{field}/.zattrs"]["_ARRAY_DIMENSIONS"]
            chunk_shape = tuple(details["chunks"])
            if chunk_shape != (1, *details["shape"][1:]):
                raise ValueError(f"Unexpected chunk layout for {field}: {chunk_shape}")
            codec = get_codec(details["compressor"])

            def read_hour(index):
                chunk = read_object(f"{field}/{index}" + ".0" * (len(dimensions) - 1))
                full = np.frombuffer(codec.decode(chunk), dtype=details["dtype"]).reshape(chunk_shape)[0]
                return full[np.ix_(z, y, x)] if "level" in dimensions else full[np.ix_(y, x)]

            print(f"   Retrieving {len(hours)} fields for {field}", flush=True)
            with ThreadPoolExecutor(max_workers=6) as executor:
                data = np.stack(list(executor.map(read_hour, hours)))
            coordinates = {"time": times[offset::stride], "latitude": latitude[y], "longitude": longitude[x]}
            if "level" in dimensions:
                coordinates["level"] = pressure[z]
            array = xr.DataArray(data, dims=dimensions, coords=coordinates, name=variable,
                                 attrs={"units": metadata[f"{field}/.zattrs"]["units"]})
            array = array.sortby(["longitude", "latitude"])
            array.to_netcdf(cached.with_suffix(".tmp"), encoding={variable: {"zlib": True, "complevel": 2}})
            cached.with_suffix(".tmp").replace(cached)
            arrays[variable] = array
        dataset = xr.Dataset(arrays, attrs=attrs)
        if kind == "radiation":
            dataset = dataset.expand_dims(level=[-1])
        if base_weather:
            with xr.open_dataset(base_weather / f"{kind}.nc") as original:
                dataset = xr.concat([original.load(), dataset], dim="time", join="exact")
        dataset.to_netcdf(target.with_suffix(".tmp"), encoding={
            name: {"zlib": True, "complevel": 2} for name in dataset.data_vars
        })
        target.with_suffix(".tmp").replace(target)
