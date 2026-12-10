"""Create the small ERA5 sample in sample_data/ from the public WeatherBench 2 stores.

The sample is what `scripts/smoke_test.py` and `tests/test_smoke.py` run on. It is a short,
consecutive run of 6-hourly ERA5 states in the same schema as the full local store
(`data/raw/era5_1p5.zarr`): 6 variables x 13 levels, 1.5-degree grid, float32, SI units.
It adds a matching climatology for the three evaluation fields, so that P1/P2 can filter
anomalies exactly as in the full pipeline.

Default window: 2017-01-01 00 UTC to 18 UTC (4 states, validation split). The test year 2020 is
not used on purpose. A smoke test needs x(t-6h), x(t) and 2 targets for a 12-hour rollout.

Run from the repository root (needs internet; no credentials):
    python scripts/make_sample_data.py
    python scripts/make_sample_data.py --start 2017-01-01T00 --end 2017-01-01T18

Outputs:
    sample_data/era5_sample.zarr         ERA5 states (time, level, longitude, latitude)
    sample_data/climatology_sample.zarr  Z500/T850/Q700 climatology at the same times
    sample_data/state_stats.npz          copied from data/stats/ if present (training statistics)
    sample_data/c2_mix.pt                copied from data/stats/ if present
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import load_config  # noqa: E402
from src.data.download import clean_encoding_for_zarr, inspect_remote_dataset  # noqa: E402

OUT_DIR = Path("sample_data")
# (variable, level) of the three evaluation fields, same as configs/eval.yaml.
EVAL_FIELDS = [("geopotential", 500), ("temperature", 850), ("specific_humidity", 700)]


def make_era5_sample(cfg: dict, start: str, end: str) -> xr.Dataset:
    """Subset the remote ERA5 store to the configured variables/levels and a short time window."""
    data_cfg = cfg["data"]
    ds = inspect_remote_dataset(data_cfg["remote"]["era5_path"])
    sub = ds[data_cfg["variables"]].sel(level=data_cfg["pressure_levels"], time=slice(start, end))
    if sub.sizes["time"] < 4:
        raise ValueError(f"Need at least 4 time steps for the smoke test, got {sub.sizes['time']}")
    # Same dimension order as the raw store written by src/data/download.py.
    return sub.transpose("time", "level", "longitude", "latitude").astype("float32").load()


def make_climatology_sample(cfg: dict, times: np.ndarray) -> xr.Dataset:
    """Pick the climatology for each sample time (indexed by hour and day of year)."""
    clim = inspect_remote_dataset(cfg["data"]["remote"]["climatology_path"])
    t = xr.DataArray(times, dims="time")
    picked = {}
    for var, level in EVAL_FIELDS:
        da = clim[var].sel(level=level).sel(hour=t.dt.hour, dayofyear=t.dt.dayofyear)
        picked[f"{var}_{level}"] = da.drop_vars(["hour", "dayofyear", "level"], errors="ignore")
    out = xr.Dataset(picked).assign_coords(time=times)
    return out.transpose("time", "longitude", "latitude").astype("float32").load()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--start", default="2017-01-01T00")
    parser.add_argument("--end", default="2017-01-01T18")
    args = parser.parse_args()

    cfg = load_config(args.config)
    OUT_DIR.mkdir(exist_ok=True)

    era5 = make_era5_sample(cfg, args.start, args.end)
    era5.attrs.update(
        source=cfg["data"]["remote"]["era5_path"],
        license="Contains modified Copernicus Climate Change Service information [2026].",
        note="Subset for the smoke test, written by scripts/make_sample_data.py",
    )
    # One chunk per variable: a handful of files in git instead of hundreds of tiny ones.
    era5 = era5.chunk({d: -1 for d in era5.dims})
    clean_encoding_for_zarr(era5).to_zarr(OUT_DIR / "era5_sample.zarr", mode="w", zarr_format=2)

    clim = make_climatology_sample(cfg, era5.time.values)
    clim.attrs.update(source=cfg["data"]["remote"]["climatology_path"])
    clim = clim.chunk({d: -1 for d in clim.dims})
    clean_encoding_for_zarr(clim).to_zarr(OUT_DIR / "climatology_sample.zarr", mode="w", zarr_format=2)

    # Training normalization statistics: the smoke test must normalize exactly like training.
    # If they are not available locally (no full preprocess run), the committed copies are kept.
    stats_dir = Path(cfg["data"].get("stats_dir", "data/stats"))
    for name in ("state_stats.npz", "c2_mix.pt"):
        if (stats_dir / name).exists():
            shutil.copy2(stats_dir / name, OUT_DIR / name)

    print(f"Wrote {OUT_DIR}/: {dict(era5.sizes)}; times {era5.time.values[0]} .. {era5.time.values[-1]}",
          flush=True)
    os._exit(0)  # gcsfs can hang at interpreter exit on Windows (all files are written by now)


if __name__ == "__main__":
    main()
