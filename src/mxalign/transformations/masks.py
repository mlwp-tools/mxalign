"""Observation quality-control masks (values set to NaN), e.g. for radar verification.

- `max_distance`: NaN where the great-circle distance (Earth radius 6371 km) to the nearest of `sites` is above `max_km`,
  e.g. beyond the range of a radar network, where the product holds false zeros instead of missing values.
- `drop_where`: NaN where a QC variable of the same dataset is above `above` (strict, compared in the QC variable's dtype),
  e.g. the largest 5-minute radar value of the window `tp_max5m` above 50 mm.
- `drop_dates`: NaN for valid times in [start, end] (both included), e.g. a radar artefact episode.

A case whose observation is NaN then leaves the scores (the mxalign.metrics functions use complete cases), so these
masks act on the observations only. For the KNMI radar on the UWC-West grid (same rules as paper_v8)::

    transformations:
      max_distance:
        datasets: [radar]
        variables: [tp]
        max_km: 175.0
        sites: {Den Helder: [4.79061, 52.95279], Herwijnen: [5.1381, 51.8369], ...}   # lon, lat
      drop_where: {datasets: [radar], variables: [tp], qc_variable: tp_max5m, above: 0.05}
      drop_dates: {datasets: [radar], variables: [tp], start: "2026-07-29T06", end: "2026-07-30T06"}
"""

import numpy as np
import xarray as xr

from .registry import register_transformation

EARTH_RADIUS_KM = 6371.0


def distance_to_nearest_km(latitude, longitude, sites):
    """Great-circle distance in km from each point to the nearest of `sites` ({name: [lon, lat]})."""
    lat = np.radians(np.asarray(latitude, dtype=np.float64))
    lon = np.radians(np.asarray(longitude, dtype=np.float64))
    nearest = np.full(lat.shape, np.inf)
    for site_lon, site_lat in sites.values():
        lat0, lon0 = np.radians(float(site_lat)), np.radians(float(site_lon))
        a = np.sin((lat0 - lat) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon0 - lon) / 2) ** 2
        nearest = np.minimum(nearest, 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))
    return nearest


def _variables(ds, variables):
    variables = [variables] if isinstance(variables, str) else list(variables)
    return [v for v in variables if v in ds]


@register_transformation("max_distance")
def _max_distance(ds, variables, sites, max_km):
    """NaN farther than `max_km` from every site; needs `latitude` / `longitude` coordinates along `grid_index`."""
    if not sites or any(len(site) != 2 for site in sites.values()):
        raise ValueError("max_distance: `sites` maps each name to [lon, lat]")
    near = distance_to_nearest_km(ds["latitude"].values, ds["longitude"].values, sites) <= float(max_km)
    keep = xr.DataArray(near, dims="grid_index")
    for var in _variables(ds, variables):
        removed = int((ds[var].notnull() & ~keep).sum())
        print(f"[max_distance] {var}: {int((~near).sum())} points beyond {max_km} km, {removed} values set to NaN")
        ds[var] = ds[var].where(keep)
    return ds


@register_transformation("drop_where")
def _drop_where(ds, variables, qc_variable, above):
    """NaN where `qc_variable` (a variable of the same dataset) is above `above`; NaN in the QC field drops nothing."""
    if qc_variable not in ds:
        raise ValueError(f"drop_where: {qc_variable} is not in the dataset (load it with the observations)")
    qc = ds[qc_variable]
    bad = qc > np.asarray(above, dtype=qc.dtype)
    for var in _variables(ds, variables):
        removed = int((ds[var].notnull() & bad).sum())
        print(f"[drop_where] {var}: {qc_variable} > {above}: {removed} values set to NaN")
        ds[var] = ds[var].where(~bad)
    return ds


@register_transformation("drop_dates")
def _drop_dates(ds, variables, start, end):
    """NaN for valid times in [start, end]; the dataset needs a `valid_time` dimension (observations)."""
    if "valid_time" not in ds.dims:
        raise ValueError("drop_dates: the dataset has no valid_time dimension (apply it to the observations)")
    start, end = np.datetime64(start, "ns"), np.datetime64(end, "ns")
    if end < start:
        raise ValueError(f"drop_dates: end {end} before start {start}")
    inside = (ds["valid_time"] >= start) & (ds["valid_time"] <= end)
    for var in _variables(ds, variables):
        removed = int((ds[var].notnull() & inside).sum())
        print(f"[drop_dates] {var}: {int(inside.sum())} valid times in [{start}, {end}], {removed} values set to NaN")
        ds[var] = ds[var].where(~inside)
    return ds
