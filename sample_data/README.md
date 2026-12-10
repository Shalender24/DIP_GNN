# Sample data

This is a small extract of the real input data, so the pipeline can run end to end with no
download and no GPU (`python scripts/smoke_test.py`, `pytest tests/test_smoke.py`). It is
**not** enough to train a model. The full data is described in [`docs/DATA.md`](../docs/DATA.md).

| File | Content | Shape / format |
|---|---|---|
| `era5_sample.zarr` | ERA5 reanalysis, 4 consecutive 6-hourly states, **2017-01-01 00/06/12/18 UTC** (validation period) | Zarr v2. Variables `temperature`, `geopotential`, `specific_humidity`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity`, each `(time=4, level=13, longitude=240, latitude=121)`, float32, SI units (K, m²/s², kg/kg, m/s, Pa/s) |
| `climatology_sample.zarr` | ERA5 1990–2019 climatology for Z500, T850 and Q700 at the same 4 times (hour and day of year) | Zarr v2. Variables `geopotential_500`, `temperature_850`, `specific_humidity_700`, each `(time=4, longitude=240, latitude=121)` |
| `state_stats.npz` | Normalization statistics **from the 2010–2016 training split**: `mean`, `std`, `residual_std`, `high_std` (78,), `lat_weights`, `latitudes`, `longitudes`, `channel_names`, `k_c` | NumPy archive (14 KB). Copy of `data/stats/state_stats.npz` |
| `c2_mix.pt` | Fixed QR-orthogonal 1×1 mixing matrix used by the C2 capacity control | Torch tensor (312, 156) |

The grid is 1.5° equiangular with poles (latitude −90…90 south to north, longitude 0…358.5).
It has the same schema as the full local store `data/raw/era5_1p5.zarr`, so this sample can
stand in for it in any code that reads the raw store.

## Provenance and licence

- **Source:** WeatherBench 2 (Rasp et al., 2024), public Google Cloud bucket, read anonymously:
  - `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr`
  - `gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr`
- **ERA5:** Hersbach et al. (2020), produced by ECMWF for the Copernicus Climate Change Service (C3S).
  Redistributed under the Copernicus licence with attribution:
  *Contains modified Copernicus Climate Change Service information [2026]. Neither the European
  Commission nor ECMWF is responsible for any use that may be made of the Copernicus information
  or data it contains.*
- The data contains no personal or confidential information.

## Regenerate

```bash
python scripts/make_sample_data.py                                   # default window
python scripts/make_sample_data.py --start 2018-07-01T00 --end 2018-07-01T18   # another window
```

The script also copies `state_stats.npz` and `c2_mix.pt` from `data/stats/` if a full
preprocessing run has created them. Otherwise the committed copies are kept.
