"""Unit tests for the anemoi-datasets-forecast loader (one anemoi-datasets zarr per forecast run and member).

Runs standalone (``python tests/test_anemoi_datasets_forecast.py``), like test_spread_skill.py.
Each test writes small anemoi-datasets-like zarrs (data (time, variable, ensemble, cell), dates, latitudes,
longitudes, attrs["variables"]) in a temporary folder. Values encode run, member, date and variable, so every
loaded value can be traced back to its source row.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from mxalign.loaders.loader import load
from mxalign.properties.utils import properties_from_attrs
from mxalign.properties.properties import Time, Uncertainty

VARIABLES = ["10u", "2t", "cos_latitude", "msl"]  # cos_latitude is dropped by the anemoi-datasets post-processing
N_CELLS = 3


def _value(run, member, t, v):
    return 1000.0 * run + 100.0 * member + 10.0 * t + v


def _write_run(folder, run, member, first, n_dates=4, lats=(50.0, 51.0, 52.0), lons=(1.0, 2.0, 3.0)):
    dates = pd.date_range(first, periods=n_dates, freq="6h").values.astype("datetime64[s]")
    data = np.empty((n_dates, len(VARIABLES), 1, N_CELLS), dtype=np.float32)
    for t in range(n_dates):
        for v in range(len(VARIABLES)):
            data[t, v, 0, :] = _value(run, member, t, v)
    ds = xr.Dataset(
        {
            "data": (("time", "variable", "ensemble", "cell"), data),
            "dates": (("time",), dates),
            "latitudes": (("cell",), np.array(lats)),
            "longitudes": (("cell",), np.array(lons)),
        },
        attrs={"variables": VARIABLES},
    )
    path = Path(folder) / f"run{run}_mbr{member}.zarr"
    # as in anemoi-datasets zarrs: coordinates with zarr fill_value 0.0, data with fill_value NaN
    encoding = {"latitudes": {"_FillValue": 0.0}, "longitudes": {"_FillValue": 0.0}, "data": {"_FillValue": np.nan}}
    ds.to_zarr(path, mode="w", consolidated=False, encoding=encoding)
    return str(path)


def _runs(folder, firsts, members, n_dates=4):
    return [_write_run(folder, r, m, first, n_dates) for r, first in enumerate(firsts) for m in range(members)]


def test_reference_offset_runs_and_members():
    with tempfile.TemporaryDirectory() as tmp:
        files = _runs(tmp, ["2026-07-01T00", "2026-07-01T06"], members=2)
        ds = load("anemoi-datasets-forecast", files, variables=["2t", "msl"], ens_size=2, reference_offset="6h")
        assert list(ds.reference_time.values) == list(pd.to_datetime(["2026-07-01T06", "2026-07-01T12"]).values)
        assert list(ds.lead_time.values) == list(pd.to_timedelta([0, 6, 12], "h").values)  # dates[0] (lead -6h) dropped
        assert list(ds.member.values) == [0, 1]
        assert sorted(ds.data_vars) == ["2t", "msl"]
        assert set(ds["2t"].dims) == {"reference_time", "member", "lead_time", "grid_index"}
        # run 1, member 1, lead 6h = the file's 3rd date (t = 2); 2t is variable index 1
        got = ds["2t"].sel(reference_time="2026-07-01T12", member=1, lead_time=pd.Timedelta("6h")).values
        assert np.all(got == _value(1, 1, 2, 1)), got
        got = ds["msl"].sel(reference_time="2026-07-01T06", member=0, lead_time=pd.Timedelta("0h")).values
        assert np.all(got == _value(0, 0, 1, 3)), got
        assert np.allclose(ds["latitude"].values, [50.0, 51.0, 52.0])
        props = properties_from_attrs(ds)
        assert props.time == Time.FORECAST and props.uncertainty == Uncertainty.ENSEMBLE


def test_zero_offset_keeps_the_first_date_as_lead_zero():
    with tempfile.TemporaryDirectory() as tmp:
        files = _runs(tmp, ["2026-07-01T00"], members=2)
        ds = load("anemoi-datasets-forecast", files, variables=["2t"], ens_size=2)
        assert ds.reference_time.values[0] == np.datetime64("2026-07-01T00", "ns")
        assert list(ds.lead_time.values) == list(pd.to_timedelta([0, 6, 12, 18], "h").values)
        got = ds["2t"].sel(member=1, lead_time=pd.Timedelta("0h")).isel(reference_time=0).values
        assert np.all(got == _value(0, 1, 0, 1)), got


def test_deterministic_without_ens_size():
    with tempfile.TemporaryDirectory() as tmp:
        files = _runs(tmp, ["2026-07-01T00", "2026-07-01T06", "2026-07-01T12"], members=1)
        ds = load("anemoi-datasets-forecast", files, variables=["2t"], reference_offset="6h")
        assert "member" not in ds.dims and ds.sizes["reference_time"] == 3
        assert properties_from_attrs(ds).uncertainty == Uncertainty.DETERMINISTIC


def test_zero_coordinates_are_not_masked():
    # anemoi-datasets zarrs have fill_value 0.0 on latitudes/longitudes: a point at lon 0 or lat 0 (e.g. the N320
    # points on the Greenwich meridian) must keep its coordinate, not become NaN (both anemoi-datasets loaders)
    with tempfile.TemporaryDirectory() as tmp:
        files = [_write_run(tmp, 0, m, "2026-07-01T00", lats=(0.0, 51.0, -30.0), lons=(0.0, 359.71875, 0.0))
                 for m in range(2)]
        ds = load("anemoi-datasets-forecast", files, variables=["2t"], ens_size=2, reference_offset="6h")
        assert np.array_equal(ds["latitude"].values, np.float32([0.0, 51.0, -30.0])), ds["latitude"].values
        assert np.array_equal(ds["longitude"].values, np.float32([0.0, 359.71875, 0.0])), ds["longitude"].values
        obs = load("anemoi-datasets", files[0], variables=["2t"])
        assert np.array_equal(obs["latitude"].values, np.float32([0.0, 51.0, -30.0])), obs["latitude"].values
        assert np.array_equal(obs["longitude"].values, np.float32([0.0, 359.71875, 0.0])), obs["longitude"].values
        assert np.all(np.isfinite(ds["2t"].values)) and np.all(np.isfinite(obs["2t"].values))


def _raises(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError(f"expected a ValueError with {text!r}")


def test_errors():
    with tempfile.TemporaryDirectory() as tmp:
        files = _runs(tmp, ["2026-07-01T00", "2026-07-01T06"], members=2)
        _raises(lambda: load("anemoi-datasets-forecast", files[:3], variables=["2t"], ens_size=2), "divisible")
        _raises(lambda: load("anemoi-datasets-forecast", files, variables=["2t", "tp"], ens_size=2), "not in the dataset")
        short = _write_run(tmp, 9, 0, "2026-07-01T12", n_dates=3)
        _raises(lambda: load("anemoi-datasets-forecast", files[:2] + [short, short], variables=["2t"], ens_size=2),
                "lead times")
        _raises(lambda: load("anemoi-datasets-forecast", [files[0], files[2]], variables=["2t"], ens_size=2),
                "share the reference time")
        _raises(lambda: load("anemoi-datasets-forecast", files[:2], variables=["2t"], ens_size=2, reference_offset="24h"),
                "no valid time")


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
