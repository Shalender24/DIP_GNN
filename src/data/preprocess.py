"""Preprocessing raw weather fields into normalized, memory-mapped format."""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import xarray as xr

from src.common.logging import setup_logger
from src.common.config import load_config
from src.data.stats import (
    VARIABLES,
    PRESSURE_LEVELS,
    CHANNEL_NAMES,
    compute_latitude_weights,
    compute_training_mean_std,
    compute_residuals_and_high_std,
    save_stats,
    load_stats,
)
from src.data.inputs import generate_c2b_matrix

logger = setup_logger("preprocess")


def get_split_indices(
    times: np.ndarray,
    split: str,
    train_end_year: int = 2016,
    val_years: List[int] = [2017, 2018],
    test_years: List[int] = [2020],
) -> np.ndarray:
    """Return array indices corresponding to each split."""
    # Convert numpy datetime64 to years
    time_series = xr.DataArray(times, dims=["time"])
    years = time_series.dt.year.values

    split_lower = split.lower()
    if split_lower == "train":
        # 2009-12-31 through 2016-12-31
        mask = (years <= train_end_year)
    elif split_lower == "val":
        mask = np.isin(years, val_years)
    elif split_lower == "test":
        mask = np.isin(years, test_years)
    else:
        raise ValueError(f"Unknown split: {split}. Choose 'train', 'val', or 'test'.")

    indices = np.where(mask)[0]
    if len(indices) == 0:
        # Graceful fallback for single-month or test-subset datasets
        N = len(times)
        if split_lower == "train":
            indices = np.arange(0, int(0.6 * N))
        elif split_lower == "val":
            indices = np.arange(int(0.6 * N), int(0.8 * N))
        elif split_lower == "test":
            indices = np.arange(int(0.8 * N), N)

    return indices


def process_split(
    ds: xr.Dataset,
    split_indices: np.ndarray,
    split_name: str,
    means: np.ndarray,
    stds: np.ndarray,
    output_dir: Path,
    chunk_size: int = 128,
    clip_zscore: float = 10.0,
) -> Tuple[Path, Path, Dict[str, int]]:
    """Process and write memory-mapped z-scored state array for a split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / f"{split_name}_state.npy"
    times_path = output_dir / f"{split_name}_times.npy"

    n_times = len(split_indices)
    n_channels = len(CHANNEL_NAMES)
    n_lat = len(ds.latitude)
    n_lon = len(ds.longitude)

    logger.info(
        f"Processing split '{split_name}': {n_times} timesteps, shape ({n_times}, {n_channels}, {n_lat}, {n_lon})"
    )

    # Save timestamps array
    split_times = ds.time.values[split_indices]
    np.save(times_path, split_times)

    # Allocate memory-mapped array
    state_mmap = np.lib.format.open_memmap(
        state_path,
        mode="w+",
        dtype=np.float16,
        shape=(n_times, n_channels, n_lat, n_lon),
    )

    total_clipped = 0
    channel_clipped: Dict[str, int] = {ch: 0 for ch in CHANNEL_NAMES}

    # Pre-select split time slice
    ds_split = ds.isel(time=split_indices)

    # Process in time chunks
    for t_start in range(0, n_times, chunk_size):
        t_end = min(t_start + chunk_size, n_times)
        chunk_len = t_end - t_start

        # Buffer for current time chunk across all channels: (chunk_len, C, lat, lon)
        chunk_buffer = np.empty((chunk_len, n_channels, n_lat, n_lon), dtype=np.float32)

        ch_start = 0
        n_levels = len(PRESSURE_LEVELS)
        for var_name in VARIABLES:
            # da_var shape: (chunk_len, 13, lon, lat)
            da_var = ds_split[var_name].isel(time=slice(t_start, t_end)).values
            # Transpose to (chunk_len, 13, lat, lon)
            chunk_var = np.swapaxes(da_var, 2, 3)

            m = means[ch_start : ch_start + n_levels].reshape(1, n_levels, 1, 1)
            s = stds[ch_start : ch_start + n_levels].reshape(1, n_levels, 1, 1)
            z = (chunk_var - m) / s

            # Check clipping
            is_clipped = np.abs(z) > clip_zscore
            clip_counts = np.sum(is_clipped, axis=(0, 2, 3))
            n_clip = int(np.sum(clip_counts))
            if n_clip > 0:
                total_clipped += n_clip
                for lvl_i, count in enumerate(clip_counts):
                    channel_clipped[CHANNEL_NAMES[ch_start + lvl_i]] += int(count)
                z = np.clip(z, -clip_zscore, clip_zscore)

            chunk_buffer[:, ch_start : ch_start + n_levels, :, :] = z
            ch_start += n_levels

        # Write chunk buffer to memmap as float16
        state_mmap[t_start:t_end] = chunk_buffer.astype(np.float16)
        if (t_end % 512 == 0) or (t_end == n_times):
            logger.info(f"Split '{split_name}': wrote {t_end}/{n_times} timesteps to {state_path.name}")

    state_mmap.flush()
    logger.info(f"Split '{split_name}' completed. Total values clipped at +/-{clip_zscore} sigma: {total_clipped}")
    # Log top clipped channels
    sorted_clipped = sorted(channel_clipped.items(), key=lambda kv: kv[1], reverse=True)
    for ch, count in sorted_clipped[:5]:
        if count > 0:
            logger.info(f"  Channel {ch}: {count} clipped values")

    return state_path, times_path, channel_clipped


def preprocess_data(cfg: Dict[str, Any]) -> None:
    """Run full Phase 2 preprocessing: statistics, memmaps, and C2 matrix."""
    raw_path = Path(cfg["data"].get("raw_path", "data/raw/era5_2p8125.zarr"))
    processed_dir = Path(cfg["data"].get("processed_dir", "data/processed"))
    stats_dir = Path(cfg["data"].get("stats_dir", "data/stats"))
    stats_path = stats_dir / "state_stats.npz"
    k_c = int(cfg["data"].get("k_c", 8))
    clip_zscore = float(cfg["data"].get("clip_zscore", 10.0))

    processed_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(" STARTING PHASE 2 PREPROCESSING PIPELINE")
    logger.info("=" * 60)

    # 1. Compute training mean & std
    ds = xr.open_zarr(raw_path)
    train_end_year = cfg["data"]["splits"]["train"][-1]
    means, stds, lats, lons, train_times = compute_training_mean_std(
        dataset_path=raw_path,
        train_end_year=train_end_year,
    )
    lat_weights = compute_latitude_weights(lats)

    # 2. Process all splits to memory-mapped npy
    splits_to_process = ["train", "val", "test"]
    for split in splits_to_process:
        state_file = processed_dir / f"{split}_state.npy"
        if state_file.exists():
            logger.info(f"Split '{split}' array already exists at {state_file.name}. Skipping regeneration.")
            continue
        indices = get_split_indices(
            times=ds.time.values,
            split=split,
            train_end_year=train_end_year,
            val_years=cfg["data"]["splits"]["val"],
            test_years=cfg["data"]["splits"]["test"],
        )
        process_split(
            ds=ds,
            split_indices=indices,
            split_name=split,
            means=means,
            stds=stds,
            output_dir=processed_dir,
            clip_zscore=clip_zscore,
        )

    # 3. Compute residual_std and high_std on train_state.npy
    train_state_path = processed_dir / "train_state.npy"
    train_mmap = np.load(train_state_path, mmap_mode="r")
    residual_std, raw_residual_std, high_std = compute_residuals_and_high_std(
        train_state_mmap=train_mmap,
        k_c=k_c,
    )

    # 4. Save full statistics archive
    save_stats(
        stats_path=stats_path,
        mean=means,
        std=stds,
        residual_std=residual_std,
        high_std=high_std,
        lat_weights=lat_weights,
        latitudes=lats,
        longitudes=lons,
        channel_names=CHANNEL_NAMES,
        variables=VARIABLES,
        pressure_levels=PRESSURE_LEVELS,
        k_c=k_c,
    )

    # 5. Generate and save C2b mixing matrix
    c2_path = stats_dir / "c2_mix.pt"
    generate_c2b_matrix(
        in_channels=156,
        out_extra=312,
        seed=cfg.get("seed", 42),
        save_path=c2_path,
    )
    logger.info(f"Generated C2b orthogonal mixing matrix at {c2_path}")
    logger.info("=" * 60)
    logger.info(" PHASE 2 PREPROCESSING COMPLETED SUCCESSFULLY")
    logger.info("=" * 60)


if __name__ == "__main__":
    config = load_config("configs/base.yaml")
    preprocess_data(config)
