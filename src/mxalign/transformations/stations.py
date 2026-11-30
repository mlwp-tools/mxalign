"""Transformations for station (SYNOP) verification, from the UWC-West July-2026 setup (previously code/mx_ext.py).

- `mask_ranges`: per-variable [min, max] plausibility check of the observations; values outside -> NaN, count printed.
- `lapse_rate_grid` / `lapse_rate_obs`: 2t height correction T_fc + gamma * (z_grid@station - station elevation) with
  gamma = 0.0065 K/m, done as 2t_grid += gamma * z_grid (before the interpolation) and 2t_obs += gamma * elevation: after
  the (linear) bilinear interpolation fc' - obs' = [T_fc + gamma * (z_grid@station - elev)] - T_obs, i.e. exactly the
  corrected error, so CRPS, spread and RMSE are those of the corrected forecast. Stations without elevation -> NaN.

    transformations:
      lapse_rate_grid: {datasets: [model], orography_file: <anemoi zarr with 'orog'>, variable: "2t", gamma: 0.0065}
      lapse_rate_obs:  {datasets: [synop], variable: "2t", gamma: 0.0065}
      mask_ranges:     {datasets: [synop], ranges: {"10si": [null, 50.0], "msl": [96000.0, 105000.0]}}
"""

import json

import numpy as np
import xarray as xr

from .registry import register_transformation

GAMMA = 0.0065  # K/m


@register_transformation("mask_ranges")
def _mask_ranges(ds, ranges):
    """ranges: {var: [min, max]} (None = open); values outside -> NaN. Prints the number of reports removed."""
    for var, (vmin, vmax) in ranges.items():
        if var not in ds:
            continue
        x = ds[var]
        keep = x.notnull()
        if vmin is not None:
            keep = keep & (x >= vmin)
        if vmax is not None:
            keep = keep & (x <= vmax)
        removed = int((x.notnull() & ~keep).sum())
        print(f"[mask_ranges] {var} outside [{vmin}, {vmax}]: {removed} reports set to NaN")
        ds[var] = x.where(keep)
    return ds


@register_transformation("lapse_rate_grid")
def _lapse_rate_grid(ds, orography_file, variable="2t", gamma=GAMMA, orography_variable="orog"):
    """Gridded forecast: variable += gamma * orography (m), the constant field `orography_variable` of an anemoi-datasets
    zarr on the same grid (e.g. the UWC-W analysis 'orog')."""
    import zarr

    z = zarr.open(orography_file, mode="r")
    names = json.load(open(f"{orography_file}/.zattrs"))["variables"]
    orog = np.asarray(z["data"][0, names.index(orography_variable), 0, :], dtype="float64")
    if orog.size != ds.sizes["grid_index"]:
        raise ValueError(f"lapse_rate_grid: orography has {orog.size} points, dataset {ds.sizes['grid_index']}")
    for c, zc in (("latitude", "latitudes"), ("longitude", "longitudes")):
        a = np.mod(ds[c].values, 360) if c == "longitude" else ds[c].values
        b = np.mod(z[zc][:], 360) if c == "longitude" else z[zc][:]
        if not np.allclose(a, b, atol=1e-4):
            raise ValueError(f"lapse_rate_grid: {c} of the dataset differs from the orography file")
    ds[variable] = ds[variable] + xr.DataArray(gamma * orog, dims="grid_index").astype(ds[variable].dtype)
    return ds


@register_transformation("lapse_rate_obs")
def _lapse_rate_obs(ds, variable="2t", gamma=GAMMA):
    """Station obs: variable += gamma * station elevation ('altitude' coord); no elevation -> NaN."""
    alt = ds["altitude"].astype("float64")
    print(f"[lapse_rate_obs] {int(alt.isnull().sum())} stations without elevation -> {variable} NaN: "
          f"{sorted(int(c) for c in ds['code'].values[alt.isnull().values])}")
    ds[variable] = ds[variable] + gamma * alt
    return ds
