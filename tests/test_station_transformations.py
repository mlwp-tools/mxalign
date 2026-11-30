"""Unit tests for the station transformations (mxalign.transformations.stations): mask_ranges, lapse_rate_grid,
lapse_rate_obs.

Runs standalone (``python tests/test_station_transformations.py``), like test_spread_skill.py.
"""
import json
import os
import sys
import tempfile
import traceback

import numpy as np
import xarray as xr
import zarr

from mxalign.transformations.registry import available_transformations
from mxalign.transformations.registry import get_transformation


def _obs():
    return xr.Dataset(
        {"2t": ("point_index", np.array([280.0, 281.0, 282.0])), "10si": ("point_index", np.array([3.0, 60.0, np.nan])),
         "msl": ("point_index", np.array([101000.0, 95000.0, 106000.0]))},
        coords={"code": ("point_index", [1, 2, 3]), "altitude": ("point_index", np.array([100.0, np.nan, 10.0]))},
    )


def test_registered():
    assert {"mask_ranges", "lapse_rate_grid", "lapse_rate_obs"} <= set(available_transformations())


def test_mask_ranges():
    ds = get_transformation("mask_ranges")(_obs(), ranges={"10si": [None, 50.0], "msl": [96000.0, 105000.0], "tp": [0, 1]})
    assert np.isnan(ds["10si"].values).tolist() == [False, True, True]
    assert np.isnan(ds["msl"].values).tolist() == [False, True, True]
    assert not np.isnan(ds["2t"].values).any()


def test_lapse_rate_obs():
    ds = get_transformation("lapse_rate_obs")(_obs(), variable="2t", gamma=0.0065)
    np.testing.assert_allclose(ds["2t"].values[[0, 2]], [280.0 + 0.65, 282.0 + 0.065])
    assert np.isnan(ds["2t"].values[1])  # no elevation


def test_lapse_rate_grid():
    lat, lon = np.array([50.0, 50.0, 51.0]), np.array([0.0, 1.0, 0.0])
    orog = np.array([0.0, 100.0, 1000.0])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "orog.zarr")
        z = zarr.open_group(path, mode="w")
        z.create_dataset("data", data=np.stack([np.zeros(3), orog])[None, :, None, :])  # (time, variable, ensemble, cell)
        z.create_dataset("latitudes", data=lat)
        z.create_dataset("longitudes", data=lon)
        with open(os.path.join(path, ".zattrs"), "w") as f:
            json.dump({"variables": ["2t", "orog"]}, f)
        grid = xr.Dataset({"2t": (("member", "grid_index"), np.full((2, 3), 290.0, dtype="float32"))},
                          coords={"latitude": ("grid_index", lat), "longitude": ("grid_index", lon)})
        out = get_transformation("lapse_rate_grid")(grid.copy(), orography_file=path, variable="2t", gamma=0.0065)
        expected = np.float32(290.0) + (0.0065 * orog).astype("float32")
        np.testing.assert_allclose(out["2t"].values, np.broadcast_to(expected, (2, 3)))  # every member
        assert out["2t"].dtype == np.float32
        moved = grid.assign_coords(latitude=("grid_index", lat + 1.0))
        try:
            get_transformation("lapse_rate_grid")(moved, orography_file=path)
        except ValueError as error:
            assert "latitude" in str(error)
        else:
            raise AssertionError("a different grid must raise")


def _main():
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
        else:
            print(f"ok    {fn.__name__}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
