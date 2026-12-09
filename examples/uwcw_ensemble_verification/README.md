# Ensemble verification on the UWC-West 2 km grid: analysis, SYNOP, radar

Example configs for verifying an ensemble forecast (e.g. 5 members of a data-driven regional model) against three truths,
with the scores computed on **complete cases**: a case (init, lead, point) counts only if the observation and every member are
finite. Replace the `/path/to/...` entries with your files and run:

    mxalign local --n_workers 8 --threads_per_worker 1 <config>.yaml

| config | truth | variables | scores |
|---|---|---|---|
| `analysis_crps.yaml`, `analysis_spread_skill.yaml` | UWC-West analysis member 0 (same grid) | 2t, 10si, msl | fair CRPS + n_cases; spread, RMSE, unbiased RMSE, spread / unbiased RMSE |
| `synop_crps.yaml`, `synop_spread_skill.yaml` | SYNOP stations (harp obstable) | 2t, 10si, msl | same |
| `radar_crps.yaml`, `radar_spread_skill.yaml` | KNMI radar (MFBS), 6 h precipitation on the grid | tp | same |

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
- `select_points`: only the cells of the radar mask are scored, on both datasets (see Data). The mask is a fixed list of
  cells, chosen from the radar data alone.
- `drop_where`: a cell's window is dropped if any of its radar pixels has a 5-minute value above 50 mm (`tp_max5m > 0.05` m).
- `mask_ranges`: a 6 h total above 200 mm (`tp > 0.2` m) is dropped.
- Windows with missing 5-minute files keep their partial total; no date is dropped.

## Data

- **Forecasts**: anemoi-inference netcdf output, `ens_size` files per init time (members 1..M), init after init.
- **Analysis**: anemoi-datasets zarr of the UWC-West analysis member 0 on the forecast grid (also the orography source).
- **SYNOP**: harp obstable sqlite, table `SYNOP` with `SID, lat, lon, elev, validdate, 2t, 10si, msl` (K, m/s, Pa).
- **Radar**: one anemoi-datasets zarr per month on the forecast grid, with two variables in m. The file holds raw values;
  every filter is applied at score time.
  - `tp`: 6 h total of the KNMI MFBS 5-minute radar (`rad_nl25_rac_mfbs_5min`: Dutch radars, climatological gauge
    adjustment). It is remapped conservatively from the 1 km pixels to the 2 km cells and is NaN unless valid pixels cover
    the whole cell.
  - `tp_max5m`: the largest 5-minute value over the cell's pixels in the window (QC field, NaN where `tp` is NaN).
  - `dates` as `datetime64[s]` (end of the window), the grid's exact float64 latitudes / longitudes, and the dataset
    attributes anemoi-datasets needs (`frequency`, `start_date`, `end_date`, `variables`, `variables_metadata` with
    `tp: {process: accumulation, period: [0h, 6h]}`).
- **Radar mask** (`points_file` of `select_points`): a .npz with the float64 `latitudes` and `longitudes` of the scored
  cells, copied from the grid. The cells are UWC-West land (`lsm > 0.5`), within 175 km of a radar, outside England, with
  radar data in every month, minus the beam-blockage cells. The beam-blockage cells are lines of too little MFBS
  precipitation seen from a radar, found on the 2020-2023 MFBS mean. July 2026: 7,196 cells. Shipped here as
  `radar_masks/mfbs_mask_beam.npz` (also holds `grid_index`, the cell index on the UWC-West grid).
- **Other radar reference (RFCOR)**: to score against the KNMI RFCOR radar (`nl_rdr_data_rfcor_5m`, final reanalysis of
  the 8-radar NL/BE/DE composite) instead, change only two paths in the radar configs: `radar` to the RFCOR zarr (same
  layout, same `tp` and `tp_max5m`) and `points_file` to `radar_masks/rfcor_nl_land.npz`, the same cells without the
  beam-blockage cut (7,878 cells, containing the 7,196). `clip`, `drop_where` and `mask_ranges` stay as they are.
