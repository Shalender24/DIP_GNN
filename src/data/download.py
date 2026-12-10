"""Download and subset ERA5, climatology, and IFS HRES data from WeatherBench 2.

Features:
- Anonymous streaming from Google Cloud Storage (gcsfs).
- Resumable download: writes per-year staged Zarr stores so failed or interrupted
  downloads resume seamlessly without re-downloading existing years.
- Merges/consolidates staged stores into the unified target Zarr store.
- Supports dry-run inspection to verify schemas and connectivity without downloading.
- CLI flags for fine-grained control: dataset selection, custom year ranges, and combine-only.
"""

import argparse
import sys
import shutil
import gc
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import xarray as xr

from src.common.logging import setup_logger
from src.common.config import load_config

logger = setup_logger("download")


def inspect_remote_dataset(gcs_path: str) -> xr.Dataset:
    """Lazily open and return a remote WeatherBench 2 Zarr store."""
    logger.info(f"Opening remote store lazily: {gcs_path}")
    ds = xr.open_zarr(gcs_path, storage_options={"token": "anon"})
    return ds


def clean_encoding_for_zarr(ds: xr.Dataset) -> xr.Dataset:
    """Clear all stale backend encodings that cause codec mismatches and chunk overlap conflicts."""
    for var in ds.variables.values():
        var.encoding.clear()
    return ds


def download_era5_range(
    remote_path: str,
    target_path: Path,
    start_date: str,
    end_date: str,
    variables: List[str],
    pressure_levels: List[int],
) -> Path:
    """Download and subset an explicit date range of ERA5 reanalysis data.

    Args:
        remote_path: Remote GCS Zarr path.
        target_path: Output directory for the Zarr store.
        start_date: Start timestamp (e.g. '2020-01-01' or '2020-01-01T00:00:00').
        end_date: End timestamp (e.g. '2020-01-31T18:00:00').
        variables: List of variable names.
        pressure_levels: List of pressure levels in hPa.

    Returns:
        Path to the completed Zarr store.
    """
    marker_file = target_path / ".complete"
    if target_path.exists() and marker_file.exists():
        try:
            ds_test = xr.open_zarr(target_path)
            if "time" in ds_test and len(ds_test.time) > 0:
                logger.info(f"Range [{start_date} to {end_date}] already downloaded at {target_path}. Skipping.")
                return target_path
        except Exception:
            pass
        logger.warning(f"Incomplete or unverified cache found at {target_path}; removing and re-downloading.")
        shutil.rmtree(target_path, ignore_errors=True)

    logger.info(f"Connecting to remote store: {remote_path}...")
    ds = xr.open_zarr(remote_path, storage_options={"token": "anon"})
    logger.info(f"Subsetting ERA5: time [{start_date} to {end_date}], {len(variables)} vars, {len(pressure_levels)} levels")

    available_vars = [v for v in variables if v in ds.data_vars]
    subset = ds[available_vars]

    if "level" in subset.dims:
        subset = subset.sel(level=pressure_levels)

    subset = subset.sel(time=slice(start_date, end_date))
    hours = subset.time.dt.hour
    subset = subset.isel(time=hours.isin([0, 6, 12, 18]))

    chunk_dims = {"time": 32, "latitude": -1, "longitude": -1}
    if "level" in subset.dims:
        chunk_dims["level"] = -1
    subset = subset.chunk(chunk_dims)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    subset = clean_encoding_for_zarr(subset)
    logger.info(f"Writing dataset ({len(subset.time)} timesteps) to store: {target_path}...")
    subset.to_zarr(target_path, mode="w", zarr_format=2, safe_chunks=False)

    marker_file.touch()
    gc.collect()
    logger.info(f"Completed download to {target_path} ({len(subset.time)} timesteps)")
    return target_path


def download_era5_year(
    remote_path: str,
    target_year_path: Path,
    year: int,
    variables: List[str],
    pressure_levels: List[int],
    include_dec31_prev: bool = False,
) -> Path:
    """Download and subset a single year of ERA5 reanalysis data to a staged Zarr store.

    Args:
        remote_path: Remote GCS Zarr path.
        target_year_path: Output directory for this year's Zarr store.
        year: Year to download.
        variables: List of variable names.
        pressure_levels: List of pressure levels in hPa.
        include_dec31_prev: If True, includes 2009-12-31 (used for initial step t-6h).

    Returns:
        Path to the completed staged Zarr store.
    """
    marker_file = target_year_path / ".complete"
    if target_year_path.exists():
        if marker_file.exists():
            try:
                ds_test = xr.open_zarr(target_year_path)
                if "time" in ds_test and len(ds_test.time) > 0:
                    logger.info(f"Year {year} already downloaded at {target_year_path}. Skipping.")
                    return target_year_path
            except Exception:
                pass
        logger.warning(f"Incomplete or unverified cache found at {target_year_path}; removing and re-downloading.")
        shutil.rmtree(target_year_path, ignore_errors=True)

    logger.info(f"Connecting to remote store for year {year}...")
    ds = xr.open_zarr(remote_path, storage_options={"token": "anon"})

    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31T18:00:00"
    if include_dec31_prev and year == 2010:
        start_date = f"{year - 1}-12-31T18:00:00"
    elif year == 2009:
        start_date = "2009-12-31T00:00:00"
        end_date = "2009-12-31T18:00:00"

    logger.info(f"Subsetting year {year}: time [{start_date} to {end_date}], {len(variables)} vars, {len(pressure_levels)} levels")

    # Select variables
    available_vars = [v for v in variables if v in ds.data_vars]
    missing_vars = set(variables) - set(available_vars)
    if missing_vars:
        logger.warning(f"Missing variables in remote store: {missing_vars}")

    subset = ds[available_vars]

    # Select levels if present
    if "level" in subset.dims:
        subset = subset.sel(level=pressure_levels)

    # Select time slice
    subset = subset.sel(time=slice(start_date, end_date))

    # Keep only 6-hourly timestamps (00, 06, 12, 18)
    hours = subset.time.dt.hour
    subset = subset.isel(time=hours.isin([0, 6, 12, 18]))

    # Chunking optimized for training and sequential loading
    chunk_dims = {"time": 32, "latitude": -1, "longitude": -1}
    if "level" in subset.dims:
        chunk_dims["level"] = -1
    subset = subset.chunk(chunk_dims)

    target_year_path.parent.mkdir(parents=True, exist_ok=True)
    subset = clean_encoding_for_zarr(subset)
    logger.info(f"Writing year {year} directly to store: {target_year_path}...")
    subset.to_zarr(target_year_path, mode="w", zarr_format=2, safe_chunks=False)

    marker_file.touch()
    gc.collect()
    logger.info(f"Completed download for year {year} -> {target_year_path}")
    return target_year_path


def combine_staged_era5(staging_dir: Path, target_path: Path) -> None:
    """Combine staged yearly Zarr stores into a unified continuous Zarr store."""
    year_stores = sorted(list(staging_dir.glob("era5_*.zarr")))
    if not year_stores:
        logger.warning(f"No staged yearly stores found in {staging_dir}.")
        return

    logger.info(f"Combining {len(year_stores)} yearly stores into {target_path}...")
    datasets = []
    for store in year_stores:
        logger.info(f"Loading staged chunk: {store.name}")
        ds = xr.open_zarr(store)
        datasets.append(ds)

    combined = xr.concat(datasets, dim="time")
    # Ensure sorted by time
    combined = combined.sortby("time")
    # Remove duplicate timestamps if boundary overlapped
    _, index = np.unique(combined.time, return_index=True)
    combined = combined.isel(time=index)

    logger.info(f"Total timesteps: {len(combined.time)}, spanning {str(combined.time.values[0])} to {str(combined.time.values[-1])}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dims = {"time": 32, "latitude": -1, "longitude": -1}
    if "level" in combined.dims:
        chunk_dims["level"] = -1
    combined = combined.chunk(chunk_dims)

    combined = clean_encoding_for_zarr(combined)
    logger.info(f"Writing combined Zarr store to {target_path}...")
    combined.to_zarr(target_path, mode="w", zarr_format=2, safe_chunks=False)
    (target_path / ".complete").touch()
    gc.collect()
    logger.info(f"Successfully created unified ERA5 dataset at {target_path}")


def download_climatology(
    remote_path: str,
    target_path: Path,
    variables: List[str],
    pressure_levels: List[int],
    dayofyear_range: Optional[Tuple[int, int]] = None,
) -> None:
    """Download and subset the WeatherBench 2 climatology dataset."""
    marker_file = target_path / ".complete"
    if target_path.exists() and marker_file.exists():
        logger.info(f"Climatology store already exists at {target_path}. Skipping.")
        return

    logger.info(f"Downloading climatology from {remote_path} to {target_path}...")
    ds = xr.open_zarr(remote_path, storage_options={"token": "anon"})

    available_vars = [v for v in variables if v in ds.data_vars]
    subset = ds[available_vars]

    if "level" in subset.dims:
        subset = subset.sel(level=pressure_levels)

    if dayofyear_range is not None and "dayofyear" in subset.dims:
        subset = subset.sel(dayofyear=slice(dayofyear_range[0], dayofyear_range[1]))

    target_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dims = {"latitude": -1, "longitude": -1}
    if "level" in subset.dims:
        chunk_dims["level"] = -1
    if "dayofyear" in subset.dims:
        chunk_dims["dayofyear"] = 30
    if "hour" in subset.dims:
        chunk_dims["hour"] = -1
    if "time" in subset.dims:
        chunk_dims["time"] = 32

    subset = subset.chunk(chunk_dims)
    subset = clean_encoding_for_zarr(subset)
    subset.to_zarr(target_path, mode="w", zarr_format=2, safe_chunks=False)
    marker_file.touch()
    gc.collect()
    logger.info(f"Climatology saved to {target_path}")


def download_ifs_hres(
    remote_path: str,
    target_path: Path,
    year: int = 2020,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    variables: Optional[List[str]] = None,
    pressure_levels: Optional[List[int]] = None,
) -> None:
    """Download and subset 2020 IFS HRES operational forecasts for evaluation baselines."""
    marker_file = target_path / ".complete"
    if target_path.exists() and marker_file.exists():
        logger.info(f"IFS HRES store already exists at {target_path}. Skipping.")
        return

    logger.info(f"Downloading IFS HRES from {remote_path} to {target_path}...")
    ds = xr.open_zarr(remote_path, storage_options={"token": "anon"})

    # Filter by time range
    if "time" in ds.dims:
        if start_date and end_date:
            ds = ds.sel(time=slice(start_date, end_date))
        else:
            ds = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))

    # Subset primary evaluation variables to keep storage minimal (Z500, T850, Q700)
    target_vars = variables or ["geopotential", "temperature", "specific_humidity"]
    available_vars = [v for v in target_vars if v in ds.data_vars]
    subset = ds[available_vars]

    target_levels = pressure_levels or [500, 700, 850]
    if "level" in subset.dims:
        available_levels = [lvl for lvl in target_levels if lvl in subset.level.values]
        if available_levels:
            subset = subset.sel(level=available_levels)

    # Subset prediction lead time up to 10 days (240 hours) if prediction_timedelta exists
    for lead_dim in ["prediction_timedelta", "lead_time", "step"]:
        if lead_dim in subset.dims:
            # slice up to 10 days
            subset = subset.sel({lead_dim: slice(None, np.timedelta64(10, "D"))})
            break

    target_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dims = {"latitude": -1, "longitude": -1}
    if "time" in subset.dims:
        chunk_dims["time"] = 16
    subset = subset.chunk(chunk_dims)
    subset = clean_encoding_for_zarr(subset)
    subset.to_zarr(target_path, mode="w", zarr_format=2, safe_chunks=False)
    marker_file.touch()
    gc.collect()
    logger.info(f"IFS HRES baseline saved to {target_path}")


def dry_run_check(cfg: Dict[str, Any]) -> None:
    """Perform connectivity and metadata inspection on all remote stores."""
    remote_cfg = cfg["data"].get("remote", {})
    era5_remote = remote_cfg.get(
        "era5_path",
        "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
    )
    clim_remote = remote_cfg.get(
        "climatology_path",
        "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
    )
    ifs_remote = remote_cfg.get(
        "ifs_hres_path",
        "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
    )

    print("\n" + "=" * 60)
    print(" DRY-RUN: WEATHERBENCH 2 DATASTORE INSPECTION")
    print("=" * 60)

    print(f"\n[1] Checking ERA5 Reanalysis ({era5_remote})...")
    try:
        ds_era5 = inspect_remote_dataset(era5_remote)
        print("    -> ERA5 connection SUCCESS!")
        print(f"    Dimensions: {dict(ds_era5.dims)}")
        print(f"    Variables ({len(ds_era5.data_vars)}): {list(ds_era5.data_vars.keys())[:8]}...")
        if "latitude" in ds_era5:
            print(f"    Latitude: min={float(ds_era5.latitude.min()):.2f}, max={float(ds_era5.latitude.max()):.2f}, count={len(ds_era5.latitude)}")
        if "longitude" in ds_era5:
            print(f"    Longitude: min={float(ds_era5.longitude.min()):.2f}, max={float(ds_era5.longitude.max()):.2f}, count={len(ds_era5.longitude)}")
        if "level" in ds_era5:
            print(f"    Levels ({len(ds_era5.level)}): {list(ds_era5.level.values)}")
    except Exception as e:
        print(f"    -> ERA5 check FAILED: {e}")

    print(f"\n[2] Checking Climatology ({clim_remote})...")
    try:
        ds_clim = inspect_remote_dataset(clim_remote)
        print("    -> Climatology connection SUCCESS!")
        print(f"    Dimensions: {dict(ds_clim.dims)}")
        print(f"    Variables ({len(ds_clim.data_vars)}): {list(ds_clim.data_vars.keys())[:8]}...")
    except Exception as e:
        print(f"    -> Climatology check FAILED: {e}")

    print(f"\n[3] Checking IFS HRES Forecasts ({ifs_remote})...")
    try:
        ds_ifs = inspect_remote_dataset(ifs_remote)
        print("    -> IFS HRES connection SUCCESS!")
        print(f"    Dimensions: {dict(ds_ifs.dims)}")
        print(f"    Variables ({len(ds_ifs.data_vars)}): {list(ds_ifs.data_vars.keys())[:8]}...")
    except Exception as e:
        print(f"    -> IFS HRES check FAILED: {e}")

    print("\n" + "=" * 60)
    print(" DRY RUN COMPLETED")
    print("=" * 60 + "\n")


def download_weatherbench_data(
    cfg: Dict[str, Any],
    dataset: str = "all",
    years: Optional[List[int]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    dry_run: bool = False,
    combine_only: bool = False,
) -> None:
    """Download WeatherBench 2 datasets based on configuration and flags."""
    if dry_run:
        dry_run_check(cfg)
        return

    data_cfg = cfg["data"]
    raw_path = Path(data_cfg["raw_path"])
    raw_dir = raw_path.parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / "staging_era5"
    staging_dir.mkdir(parents=True, exist_ok=True)

    remote_cfg = data_cfg.get("remote", {})
    era5_remote = remote_cfg.get(
        "era5_path",
        "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
    )
    clim_remote = remote_cfg.get(
        "climatology_path",
        "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
    )
    ifs_remote = remote_cfg.get(
        "ifs_hres_path",
        "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
    )

    target_vars = data_cfg.get("variables", [
        "geopotential", "temperature", "specific_humidity",
        "u_component_of_wind", "v_component_of_wind", "vertical_velocity"
    ])
    pressure_levels = data_cfg.get("pressure_levels", [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])

    if combine_only:
        combine_staged_era5(staging_dir, raw_path)
        return

    # 1. Download ERA5
    if dataset in ["all", "era5"]:
        if start_date and end_date:
            logger.info(f"Target ERA5 date range: [{start_date} to {end_date}]")
            download_era5_range(
                remote_path=era5_remote,
                target_path=raw_path,
                start_date=start_date,
                end_date=end_date,
                variables=target_vars,
                pressure_levels=pressure_levels,
            )
        else:
            download_years = years
            if not download_years:
                download_years = [2009] + list(range(2010, 2021))

            logger.info(f"Target ERA5 years: {download_years}")
            for yr in download_years:
                target_year_zarr = staging_dir / f"era5_{yr}.zarr"
                download_era5_year(
                    remote_path=era5_remote,
                    target_year_path=target_year_zarr,
                    year=yr,
                    variables=target_vars,
                    pressure_levels=pressure_levels,
                    include_dec31_prev=(yr == 2010),
                )
            combine_staged_era5(staging_dir, raw_path)

    # 2. Download Climatology
    if dataset in ["all", "climatology"]:
        clim_target = Path(data_cfg.get("climatology_path", "data/raw/climatology.zarr"))
        doy_range = None
        if start_date and end_date:
            try:
                dt_start = pd.to_datetime(start_date)
                dt_end = pd.to_datetime(end_date)
                doy_range = (int(dt_start.dayofyear), int(dt_end.dayofyear))
            except Exception:
                doy_range = None
        download_climatology(
            remote_path=clim_remote,
            target_path=clim_target,
            variables=target_vars,
            pressure_levels=pressure_levels,
            dayofyear_range=doy_range,
        )

    # 3. Download IFS HRES
    if dataset in ["all", "ifs_hres"]:
        ifs_target = Path(data_cfg.get("ifs_hres_path", "data/raw/ifs_hres.zarr"))
        download_ifs_hres(
            remote_path=ifs_remote,
            target_path=ifs_target,
            year=2020,
            start_date=start_date,
            end_date=end_date,
            variables=["geopotential", "temperature", "specific_humidity"],
            pressure_levels=[500, 700, 850],
        )

    logger.info("Phase 1 download procedure finished successfully.")


def parse_args():
    parser = argparse.ArgumentParser(description="WeatherBench 2 Data Downloader for ERA5, Climatology, and IFS HRES.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to config YAML file")
    parser.add_argument("--dataset", type=str, choices=["all", "era5", "climatology", "ifs_hres"], default="all", help="Dataset to download")
    parser.add_argument("--years", type=int, nargs="+", default=None, help="Explicit list of years to download (e.g. 2010 2011 2020)")
    parser.add_argument("--start-year", type=int, default=None, help="Start year of range")
    parser.add_argument("--end-year", type=int, default=None, help="End year of range (inclusive)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date/time (e.g. 2020-01-01 or 2020-01-01T00:00:00)")
    parser.add_argument("--end-date", type=str, default=None, help="End date/time (e.g. 2020-01-31T18:00:00)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect remote stores and print metadata without downloading")
    parser.add_argument("--combine-only", action="store_true", help="Combine already downloaded staging chunks into unified zarr")
    return parser.parse_args()


if __name__ == "__main__":
    import pandas as pd
    args = parse_args()
    config = load_config(args.config)

    selected_years = args.years
    if selected_years is None and args.start_year is not None:
        end_yr = args.end_year if args.end_year is not None else args.start_year
        selected_years = list(range(args.start_year, end_yr + 1))

    download_weatherbench_data(
        cfg=config,
        dataset=args.dataset,
        years=selected_years,
        start_date=args.start_date,
        end_date=args.end_date,
        dry_run=args.dry_run,
        combine_only=args.combine_only,
    )
