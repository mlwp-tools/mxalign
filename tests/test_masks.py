"""Unit tests for the observation masks (mxalign.transformations.masks): max_distance, drop_where, drop_dates.

Runs standalone (``python tests/test_masks.py``), like test_spread_skill.py.
"""
import sys
import traceback

import numpy as np
import xarray as xr

from mxalign.transformations.masks import distance_to_nearest_km
from mxalign.transformations.registry import available_transformations
from mxalign.transformations.registry import get_transformation

TIMES = np.array(["2026-07-29T00", "2026-07-29T06", "2026-07-30T06", "2026-07-30T12"], dtype="datetime64[ns]")


def _radar():
    lat, lon = np.array([52.0, 52.0, 55.0]), np.array([5.0, 6.0, 5.0])
    tp = np.ones((4, 3), dtype="float32")
    tp[0, 2] = np.nan
    qc = np.zeros((4, 3), dtype="float32")
    qc[3, 1] = 0.06
    qc[2, 0] = 0.05  # equal: kept (strict)
    return xr.Dataset({"tp": (("valid_time", "grid_index"), tp), "tp_max5m": (("valid_time", "grid_index"), qc)},
                      coords={"valid_time": TIMES, "latitude": ("grid_index", lat), "longitude": ("grid_index", lon)})


def test_registered():
    assert {"max_distance", "drop_where", "drop_dates"} <= set(available_transformations())


def test_distance():
    d = distance_to_nearest_km(np.array([0.0, 0.0, 90.0]), np.array([0.0, 45.0, 0.0]), {"a": [0.0, 0.0], "b": [90.0, 0.0]})
    quarter = np.pi * 6371.0 / 2
    np.testing.assert_allclose(d, [0.0, quarter / 2, quarter], rtol=1e-12, atol=1e-9)


def test_max_distance():
    ds = get_transformation("max_distance")(_radar(), variables=["tp"], sites={"s": [5.0, 52.0]}, max_km=100.0)
    # (52, 6) is ~68 km away, (55, 5) ~334 km
    assert np.isnan(ds["tp"].values[1]).tolist() == [False, False, True]
    assert not np.isnan(ds["tp_max5m"].values).any()  # only the listed variables


def test_drop_where():
    ds = get_transformation("drop_where")(_radar(), variables=["tp"], qc_variable="tp_max5m", above=0.05)
    assert np.isnan(ds["tp"].values).sum() == 2  # the original NaN + (t3, point 1); 0.05 is not above 0.05
    assert np.isnan(ds["tp"].values[3, 1]) and not np.isnan(ds["tp"].values[2, 0])
    try:
        get_transformation("drop_where")(_radar(), variables=["tp"], qc_variable="nope", above=0)
    except ValueError as error:
        assert "nope" in str(error)
    else:
        raise AssertionError("a missing QC variable must raise")


def test_drop_dates():
    ds = get_transformation("drop_dates")(_radar(), variables=["tp"], start="2026-07-29T06", end="2026-07-30T06")
    assert np.isnan(ds["tp"].values).all(axis=1).tolist() == [False, True, True, False]  # inclusive
    forecast = xr.Dataset({"tp": (("reference_time", "lead_time", "grid_index"), np.ones((1, 2, 3)))})
    try:
        get_transformation("drop_dates")(forecast, variables=["tp"], start="2026-07-29", end="2026-07-30")
    except ValueError as error:
        assert "valid_time" in str(error)
    else:
        raise AssertionError("a dataset without valid_time must raise")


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
