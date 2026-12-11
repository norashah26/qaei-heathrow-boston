"""Download the route subset of ARCO ERA5 using independent Blosc blocks."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from threading import local
import json
import struct
import sys
import time

from numcodecs import get_codec
import numpy as np
import requests
import xarray as xr
from qaei.pilot_weather import URL, PRESSURE_FIELDS, RADIATION_FIELDS, read_object

POOL = local()
HEADER = struct.Struct("<BBBBIII")


def read_range(key, start, stop):
    if not hasattr(POOL, "session"):
        POOL.session = requests.Session()
    for attempt in range(5):
        try:
            with POOL.session.get(f"{URL}/{key}", headers={"Range": f"bytes={start}-{stop - 1}"},
                                  timeout=(10, 35), stream=True) as response:
                if response.status_code != 206:
                    response.raise_for_status()
                    raise ValueError("ARCO range request did not return partial content")
                if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop-1}/"):
                    raise ValueError("ARCO returned an unexpected byte range")
                block = response.content
                if len(block) != stop - start:
                    raise ValueError("Incomplete ARCO byte range")
                return block
        except (ValueError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def subset(key, details, z, y, x):
    shape = details["chunks"]
    codec = get_codec(details["compressor"])
    dtype = np.dtype(details["dtype"])
    ordinary = lambda: np.frombuffer(codec.decode(read_object(key)), dtype=dtype).reshape(shape)[0]
    if len(shape) != 4:
        return ordinary()[np.ix_(y, x)]
    header = read_range(key, 0, 4096)
    version, compressor, flags, typesize, size, block_size, compressed = HEADER.unpack_from(header)
    count = (size + block_size - 1) // block_size
    if flags & 2 or (version, typesize) != (2, dtype.itemsize):
        return ordinary()[np.ix_(z, y, x)]
    table_end = 16 + 4 * count
    if table_end > len(header):
        header = read_range(key, 0, table_end)
    offsets = struct.unpack_from(f"<{count}I", header, 16)
    ends = dict(zip(sorted(offsets), [*sorted(offsets)[1:], compressed]))
    if len(ends) != count or min(ends) < table_end or max(ends) >= compressed:
        raise ValueError("Unexpected ARCO Blosc block table")
    _, _, ny, nx = shape
    wanted = set()
    for lev in z:
        left = ((int(lev) * ny + int(y.min())) * nx + int(x.min())) * dtype.itemsize
        right = ((int(lev) * ny + int(y.max())) * nx + int(x.max()) + 1) * dtype.itemsize
        wanted.update(range(left // block_size, (right - 1) // block_size + 1))
    if any((idx + 1) * block_size > size for idx in wanted):
        return ordinary()[np.ix_(z, y, x)]
    selected = sorted((offsets[idx], ends[offsets[idx]], idx) for idx in wanted)
    groups = []
    for item in selected:
        if groups and item[0] - groups[-1][-1][1] <= 65536:
            groups[-1].append(item)
        else:
            groups.append([item])
    storage = np.empty(size // dtype.itemsize, dtype=dtype)
    for group in groups:
        start = group[0][0]
        data = read_range(key, start, group[-1][1])
        for begin, end, idx in group:
            payload = data[begin-start:end-start]
            wrapped = (HEADER.pack(version, compressor, flags, typesize, block_size, block_size,
                                   20 + len(payload)) + struct.pack("<I", 20) + payload)
            decoded = np.frombuffer(codec.decode(wrapped), dtype=dtype)
            offset = idx * block_size // dtype.itemsize
            storage[offset:offset + decoded.size] = decoded
    return storage.reshape(shape)[0][np.ix_(z, y, x)]


def fetch(day, dest):
    date0 = date.fromisoformat(day)
    date1 = date0 + timedelta(days=1)
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    metadata = json.loads(read_object(".zmetadata"))["metadata"]
    with xr.open_zarr(URL, consolidated=True, chunks=None) as ds:
        first = ds.indexes["time"].get_loc(np.datetime64(f"{date0}T08:00"))
        last = ds.indexes["time"].get_loc(np.datetime64(f"{date1}T04:00"))
        times = ds.time.values[first:last+1]
        longitude = (ds.longitude.values + 180) % 360 - 180
        latitude = ds.latitude.values
        pressure = ds.level.values
    x = np.flatnonzero((longitude >= -95) & (longitude <= 25))
    y = np.flatnonzero((latitude >= 22) & (latitude <= 74))
    z = np.flatnonzero((pressure >= 125) & (pressure <= 400))
    for kind, fields in (("met", PRESSURE_FIELDS), ("radiation", RADIATION_FIELDS)):
        if (dest / f"{kind}.nc").is_file():
            continue
        stride = 2 if kind == "met" else 1
        arrays = {}
        for field, variable in fields.items():
            target = dest / f"{field}.nc"
            if target.exists():
                arrays[variable] = xr.load_dataarray(target)
                continue
            print("Retrieving", day, field, flush=True)
            dims = metadata[f"{field}/.zattrs"]["_ARRAY_DIMENSIONS"]
            details = metadata[f"{field}/.zarray"]
            def hour(index):
                part = dest / f"{field}_{index}.npy"
                if part.exists():
                    return np.load(part, allow_pickle=False)
                values = subset(f"{field}/{index}" + ".0" * (len(dims)-1), details, z, y, x)
                with part.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                part.with_suffix(".tmp").replace(part)
                return values
            with ThreadPoolExecutor(max_workers=6) as pool:
                values = np.stack(list(pool.map(hour, range(first, last+1, stride))))
            coords = {"time": times[::stride], "latitude": latitude[y], "longitude": longitude[x]}
            if kind == "met":
                coords["level"] = pressure[z]
            da = xr.DataArray(values, dims=dims, coords=coords, name=variable,
                              attrs={"units": metadata[f"{field}/.zattrs"]["units"]}).sortby(["longitude","latitude"])
            da.to_netcdf(target.with_suffix(".tmp"), encoding={variable: {"zlib":True,"complevel":2}})
            target.with_suffix(".tmp").replace(target)
            arrays[variable] = da
        ds = xr.Dataset(arrays, attrs={"provider":"ECMWF","dataset":"ERA5","product":"reanalysis","source":URL})
        if kind == "radiation":
            ds = ds.expand_dims(level=[-1])
        target = dest / f"{kind}.nc"
        ds.to_netcdf(target.with_suffix(".tmp"), encoding={k: {"zlib":True,"complevel":2} for k in ds.data_vars})
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2])
