# Ensemble verification on the UWC-West 2 km grid: analysis, SYNOP, radar

Example configs for verifying an ensemble forecast (e.g. 5 members of a data-driven regional model) against three truths,
with the scores computed on **complete cases**: a case (init, lead, point) counts only if the observation and every member are
finite. Replace the `/path/to/...` entries with your files and run:

    mxalign local --n_workers 8 --threads_per_worker 1 <config>.yaml

| config | truth | variables | scores |
|---|---|---|---|
| `analysis_crps.yaml`, `analysis_spread_skill.yaml` | UWC-West analysis member 0 (same grid) | 2t, 10si, msl | fair CRPS + n_cases; spread, RMSE, unbiased RMSE, spread / unbiased RMSE |
| `synop_crps.yaml`, `synop_spread_skill.yaml` | SYNOP stations (harp obstable) | 2t, 10si, msl | same |
| `radar_crps.yaml`, `radar_spread_skill.yaml` | KNMI radar, 6 h precipitation on the grid | tp | same |

Scores are pooled over all inits and points of a lead time (`reduce_dims: [grid_index or point_index, reference_time]`).
Units stay native (K, m/s, Pa, m); convert at plot time. `unbiased_rmse = sqrt(rmse^2 - spread^2 / M)` and the ratio
`spread / unbiased_rmse` (1 = calibrated) are reported by `mxalign.metrics.unbiased_spread_skill`; NaN where
`rmse^2 < spread^2 / M`.

## Rules (all applied to the observations, never depending on a forecast)

**All truths**
- Complete cases (`mxalign.metrics.fair_crps`, `n_cases`, `unbiased_spread_skill`): obs and all members finite.
- 10si is computed per member from 10u / 10v on the native grid, before any interpolation.
- Run all run hours of a period in one config (`period: 6h`) rather than combining per-run-hour results: the observation QC
  removes different cases at different run hours.

**SYNOP**
- Each report keeps the position (lat, lon, elevation) it was reported with; a station that moved gets one point per
  position (`harp-obstable` loader).
- Interpolation `bilinear_cell`: the 4 corners of the UWC-West cell (`shape: [1609, 1909]`) containing the station; stations
  in no cell are dropped.
- 2t height correction `T_fc + 0.0065 K/m * (z_grid@station - station elevation)` with the grid orography (`orog` of the
  analysis zarr), as `lapse_rate_grid` + `lapse_rate_obs`; a station without elevation is dropped for 2t.
- Observation QC `mask_ranges`: 10si <= 50 m/s, msl in 96000-105000 Pa.

**Radar (tp, 6 h accumulation)**
- The radar value at date t is the accumulation over (t - 6 h, t], compared with the forecast at init + lead (no lead 0).
- Forecast tp below 0 is set to 0 (`clip`).
- `max_distance`: cells farther than 175 km from the 8 radars are dropped (beyond ~180 km the product holds false zeros).
- `drop_where`: a cell's window is dropped if any of its radar pixels has a 5-minute value above 50 mm (`tp_max5m > 0.05` m).
- `drop_dates`: every window from 2026-07-29 06Z to 2026-07-30 06Z is dropped (artefact episode).
- Windows with missing 5-minute files are kept (as in the reference paper scores).

## Data

- **Forecasts**: anemoi-inference netcdf output, `ens_size` files per init time (members 1..M), init after init.
- **Analysis**: anemoi-datasets zarr of the UWC-West analysis member 0 on the forecast grid (also the orography source).
- **SYNOP**: harp obstable sqlite, table `SYNOP` with `SID, lat, lon, elev, validdate, 2t, 10si, msl` (K, m/s, Pa).
- **Radar**: an anemoi-datasets zarr on the forecast grid with two variables, in m:
  - `tp`: 6 h total of the KNMI RTCOR 5-minute radar, area mean of the 1 km pixels nearest to each grid point, NaN unless
    the point has at least 3 pixels, all valid;
  - `tp_max5m`: the largest 5-minute value over the point's pixels in the window (QC field, NaN where no radar);
  - `dates` as `datetime64[s]` (end of the window), the grid's exact float64 latitudes / longitudes, and the dataset
    attributes anemoi-datasets needs (`frequency`, `start_date`, `end_date`, `variables`, `variables_metadata` with
    `tp: {process: accumulation, period: [0h, 6h]}`).
