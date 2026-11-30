"""Bilinear interpolation from the containing cell of a structured grid.

For each station, the cell of the grid (``shape`` = rows, columns, row-major ``grid_index``) that contains it is found
by inverting the bilinear map of the stored latitudes/longitudes (Newton), starting from the nearest grid node; the
forecast at the station is the bilinear combination of the cell's 4 corners. Stations in no cell are dropped (all
variables). Any structured grid works (no projection needed), e.g. the UWC-West 2 km grid ``shape: [1609, 1909]``::

    alignment:
      space:
        interpolation:
          method: bilinear_cell
          shape: [1609, 1909]
"""

import numpy as np
import xarray as xr
from scipy.sparse import csr_matrix

from ..properties.properties import Space
from .base import BaseInterpolator
from .delaunay import interpolate_da
from .registry import register_interpolator


def _xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _inv_bilinear(p00, p10, p01, p11, q, n_iter=20):
    """Solve p(s,t) = q for the bilinear map of a cell (vectorised); p(s,t) = (1-s)(1-t)p00 + s(1-t)p10 + (1-s)t p01 + st p11."""
    s = np.full(len(q), 0.5)
    t = np.full(len(q), 0.5)
    for _ in range(n_iter):
        f = ((1 - s) * (1 - t))[:, None] * p00 + (s * (1 - t))[:, None] * p10 + ((1 - s) * t)[:, None] * p01 \
            + (s * t)[:, None] * p11 - q
        ds_ = (1 - t)[:, None] * (p10 - p00) + t[:, None] * (p11 - p01)
        dt_ = (1 - s)[:, None] * (p01 - p00) + s[:, None] * (p11 - p10)
        det = ds_[:, 0] * dt_[:, 1] - ds_[:, 1] * dt_[:, 0]
        det = np.where(det == 0, np.nan, det)
        s = s - (f[:, 0] * dt_[:, 1] - f[:, 1] * dt_[:, 0]) / det
        t = t - (ds_[:, 0] * f[:, 1] - ds_[:, 1] * f[:, 0]) / det
    return s, t


def bilinear_cell_weights(grid_lat, grid_lon, st_lat, st_lon, shape, eps=1e-9):
    """Return (W csr (n_inside, n_grid), inside mask (n_station,)) for bilinear interpolation from the containing cell."""
    from scipy.spatial import cKDTree

    ny, nx = (int(n) for n in shape)
    grid_lat = np.asarray(grid_lat, dtype=np.float64)
    grid_lon = np.asarray(grid_lon, dtype=np.float64)
    if grid_lat.size != ny * nx:
        raise ValueError(f"bilinear_cell: the grid has {grid_lat.size} points, shape {ny}x{nx} needs {ny * nx}")
    glon = np.where(grid_lon > 180, grid_lon - 360, grid_lon).reshape(ny, nx)
    glat = grid_lat.reshape(ny, nx)
    st_lat = np.asarray(st_lat, dtype=np.float64)
    slon = np.asarray(st_lon, dtype=np.float64)
    slon = np.where(slon > 180, slon - 360, slon)
    q = np.column_stack([slon, st_lat])

    # first guess: the nearest node, a corner of the containing cell (then a wider ring, for safety)
    _, nearest = cKDTree(_xyz(glat.ravel(), glon.ravel())).query(_xyz(st_lat, slon))
    jn, in_ = np.divmod(np.asarray(nearest, dtype=np.int64), nx)
    first = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
    offsets = first + [(dj, di) for dj in (-2, -1, 0, 1) for di in (-2, -1, 0, 1) if (dj, di) not in first]

    n = len(q)
    best = np.full(n, -1, dtype=np.int64)
    s_out = np.full(n, np.nan)
    t_out = np.full(n, np.nan)
    for dj, di in offsets:
        todo = best < 0
        if not todo.any():
            break
        j0, i0 = jn[todo] + dj, in_[todo] + di
        ok = (i0 >= 0) & (i0 <= nx - 2) & (j0 >= 0) & (j0 <= ny - 2)
        idx = np.where(todo)[0][ok]
        j0, i0 = j0[ok], i0[ok]
        if len(idx) == 0:
            continue

        def corner(jj, ii):
            return np.column_stack([glon[jj, ii], glat[jj, ii]])

        s, t = _inv_bilinear(corner(j0, i0), corner(j0, i0 + 1), corner(j0 + 1, i0), corner(j0 + 1, i0 + 1), q[idx])
        hit = (s >= -eps) & (s <= 1 + eps) & (t >= -eps) & (t <= 1 + eps)
        sel = idx[hit]
        best[sel] = j0[hit] * nx + i0[hit]
        s_out[sel] = np.clip(s[hit], 0, 1)
        t_out[sel] = np.clip(t[hit], 0, 1)

    inside = best >= 0
    k = best[inside]
    s, t = s_out[inside], t_out[inside]
    cols = np.column_stack([k, k + 1, k + nx, k + nx + 1]).ravel()
    vals = np.column_stack([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t]).ravel()
    rows = np.repeat(np.arange(inside.sum()), 4)
    W = csr_matrix((vals, (rows, cols)), shape=(int(inside.sum()), ny * nx))
    return W, inside


@register_interpolator
class BilinearCellInterpolator(BaseInterpolator):
    """Grid -> stations, from the 4 corners of the containing cell; option `shape` (rows, columns) is required."""

    name = "bilinear_cell"
    source_space = Space.GRID
    target_space = Space.POINT

    def __init__(self, target_dataset, **options):
        super().__init__(target_dataset, **options)
        if "shape" not in self.options:
            raise ValueError("bilinear_cell needs the grid `shape` (rows, columns), e.g. [1609, 1909] for UWC-West")
        self._W = None

    def _interpolate(self, source_dataset):
        if "grid_index" not in source_dataset.dims:
            raise NotImplementedError("bilinear_cell needs a stacked grid (grid_index)")
        if self._W is None:
            W, inside = bilinear_cell_weights(
                source_dataset["latitude"].values, source_dataset["longitude"].values,
                np.atleast_1d(self.target_dataset["latitude"].values),
                np.atleast_1d(self.target_dataset["longitude"].values),
                self.options["shape"],
            )
            dropped = self.target_dataset["code"].values[~inside] if "code" in self.target_dataset.coords else []
            print(f"[bilinear_cell] {(~inside).sum()}/{inside.size} stations in no grid cell, dropped: "
                  f"{sorted(int(c) for c in dropped)}")
            self.target_dataset = self.target_dataset.isel(point_index=inside)
            self._W = W
        dummy = np.empty((self._W.shape[0], 2))
        arrays_out = {}
        for var in source_dataset.data_vars:
            da = source_dataset[var]
            if da.dims[-1] != "grid_index":
                print(f"[bilinear_cell] skipping '{var}' (last dim is not grid_index)")
                continue
            arrays_out[var] = interpolate_da(da, self._W, dummy)
        ds_out = xr.Dataset(arrays_out).assign_coords(
            latitude=self.target_dataset["latitude"], longitude=self.target_dataset["longitude"])
        ds_out.attrs["properties"] = source_dataset.attrs["properties"]
        return ds_out
