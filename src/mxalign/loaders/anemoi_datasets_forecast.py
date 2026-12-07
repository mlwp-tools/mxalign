import numpy as np
import pandas as pd
import xarray as xr

from .registry import register_loader
from ..properties.properties import Properties, Space, Time, Uncertainty
from .base import BaseLoader
from .anemoi_datasets import _postprocess


@register_loader
class AnemoiDatasetsForecastLoader(BaseLoader):
    """
    Loader for forecasts stored as anemoi-datasets zarrs, one file per forecast run (and per member).

    Each file holds ONE run: its `dates` are the valid times of that run (e.g. lateral boundary files of a
    limited-area model). The run's reference time is `dates[0] + reference_offset`; lead times are
    `dates - reference_time`, and negative leads are dropped. With `reference_offset: 6h`, a file whose
    dates are T-6h, T, ..., T+138h is scored as a run from T with leads 0..138h (the forecast an LBC-driven
    model initialised at T receives).

    Files are given run by run: [run0 member0 .. member(N-1), run1 member0 .. member(N-1), ...] with
    `ens_size: N` (as in the anemoi-inference loader). Without `ens_size` (or ens_size 1) the files are
    deterministic runs. Every file must give the same lead times.

    Config example:
      loader: anemoi-datasets-forecast
      files:
        - /path/lbc_20260701_06_mbr001.zarr
        - /path/lbc_20260701_06_mbr002.zarr
        - /path/lbc_20260701_12_mbr001.zarr
        - /path/lbc_20260701_12_mbr002.zarr
      ens_size: 2
      reference_offset: 6h
      variables: ["2t", "10u", "10v", "msl"]
    """

    name = "anemoi-datasets-forecast"

    space = Space.GRID
    time = Time.FORECAST
    uncertainty = Uncertainty.ENSEMBLE

    def __init__(self, files, variables=None, grid_mapping=None, ens_size=None, reference_offset="0h", **kwargs):
        super().__init__(files, variables, grid_mapping, **kwargs)
        self.ens_size = int(ens_size) if ens_size is not None else 1
        self.reference_offset = pd.to_timedelta(reference_offset).to_timedelta64().astype("timedelta64[ns]")

    def _load(self):
        files = [self.files] if isinstance(self.files, str) else list(self.files)
        if self.ens_size < 1 or len(files) % self.ens_size != 0:
            raise ValueError(f"Number of files ({len(files)}) must be divisible by ens_size ({self.ens_size}).")

        runs = [files[i:i + self.ens_size] for i in range(0, len(files), self.ens_size)]
        leads = None
        run_datasets = []
        for batch in runs:
            members = []
            for member_idx, path in enumerate(batch):
                ds = self._load_run(path)
                if leads is None:
                    leads = ds["lead_time"].values
                elif not np.array_equal(ds["lead_time"].values, leads):
                    raise ValueError(
                        f"{path}: lead times {ds['lead_time'].values} differ from those of the first file {leads}"
                    )
                if self.ens_size > 1:
                    ds = ds.expand_dims("member").assign_coords(member=("member", [member_idx]))
                members.append(ds)
            if self.ens_size > 1:
                if len({ds["reference_time"].item() for ds in members}) != 1:
                    raise ValueError(f"the members of one run must share the reference time: {batch}")
                run = xr.concat(members, dim="member", coords="minimal", compat="override")
            else:
                run = members[0]
            run_datasets.append(run)

        ds = xr.concat(run_datasets, dim="reference_time", coords="minimal", compat="override")
        if ds.indexes["reference_time"].has_duplicates:
            raise ValueError("two runs have the same reference time")
        chunks = {"grid_index": -1, "lead_time": 1, "reference_time": 1}
        if self.ens_size > 1:
            chunks["member"] = -1
        return ds.chunk(chunks)

    def _load_run(self, path):
        # mask_and_scale=False: coordinates have zarr fill_value 0.0, CF masking would make lon 0 / lat 0 NaN
        da = _postprocess(xr.open_zarr(path, consolidated=False, mask_and_scale=False))  # (valid_time, variable, grid_index)
        if self.variables:
            missing = [v for v in self.variables if v not in da["variable"].values]
            if missing:
                raise ValueError(f"{path}: variables {missing} not in the dataset")
            da = da.sel(variable=self.variables)
        valid = da["valid_time"].values
        reference = valid[0] + self.reference_offset
        lead = (valid - reference).astype("timedelta64[ns]")
        keep = lead >= np.timedelta64(0, "ns")
        if not keep.any():
            raise ValueError(f"{path}: no valid time at or after the reference time {reference}")
        da = (
            da.isel(valid_time=np.flatnonzero(keep))
            .assign_coords(lead_time=("valid_time", lead[keep]))
            .swap_dims({"valid_time": "lead_time"})
            .drop_vars("valid_time")
            .expand_dims("reference_time")
            .assign_coords(reference_time=("reference_time", [reference]))
        )
        return da.to_dataset(dim="variable")

    def _get_properties(self, ds):
        uncertainty = Uncertainty.ENSEMBLE if self.ens_size > 1 else Uncertainty.DETERMINISTIC
        return Properties(space=self.space, time=self.time, uncertainty=uncertainty)
