"""Mean, standard deviation, and residual statistic computation for normalization."""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import xarray as xr
import torch

from src.common.logging import setup_logger
from src.dsp.fft_bands import split_bands_zonal

logger = setup_logger("stats")

# Canonical variable and pressure level definitions for Phase 2
# Fixed variable-major order: T levels..., Z levels..., Q..., U..., V..., W...
VARIABLES = [
    "temperature",          # T
    "geopotential",          # Z
    "specific_humidity",     # Q
    "u_component_of_wind",   # U
    "v_component_of_wind",   # V
    "vertical_velocity",     # W
]

PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

CHANNEL_NAMES: List[str] = [
    f"{var}_{lvl}" for var in VARIABLES for lvl in PRESSURE_LEVELS
]
assert len(CHANNEL_NAMES) == 78, f"Expected 78 channels, got {len(CHANNEL_NAMES)}"


def compute_latitude_weights(latitudes: np.ndarray) -> np.ndarray:
    """Compute cosine-latitude area weights normalized so mean is 1.0.

    Args:
        latitudes: Array of latitude values in degrees [-90, 90].

    Returns:
        Array of shape (len(latitudes),) with mean == 1.0.
    """
    rad = np.deg2rad(latitudes)
    weights = np.cos(rad)
    # Avoid zero or negative weights at exact poles
    weights = np.maximum(weights, 1e-4)
    weights = weights / np.mean(weights)
    return weights.astype(np.float32)


def compute_training_mean_std(
    dataset_path: Union[str, Path] = "data/raw/era5_2p8125.zarr",
    train_end_year: int = 2016,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean and std per channel streaming training data only (2010-2016 + 2009 context).

    Returns:
        (means, stds, lats, lons, train_times)
    """
    logger.info(f"Opening ERA5 zarr at {dataset_path} for training stats computation...")
    ds = xr.open_zarr(dataset_path)

    # Filter strictly to training timestamps (<= train_end_year)
    times = ds.time.values
    time_dt = ds.time.dt
    train_mask = (time_dt.year <= train_end_year).values
    train_indices = np.where(train_mask)[0]
    if len(train_indices) == 0:
        # Fallback for single-month or test subsets
        train_indices = np.arange(max(1, int(0.6 * len(times))))
    n_train_times = len(train_indices)
    logger.info(
        f"Strict training time range: {str(times[train_indices[0]])[:19]} "
        f"to {str(times[train_indices[-1]])[:19]} ({n_train_times} timesteps)"
    )

    lats = ds.latitude.values
    lons = ds.longitude.values
    n_lat = len(lats)
    n_lon = len(lons)

    total_channels = len(CHANNEL_NAMES)
    means = np.zeros(total_channels, dtype=np.float64)
    stds = np.zeros(total_channels, dtype=np.float64)

    channel_idx = 0
    total_elements = n_train_times * n_lat * n_lon

    n_levels = len(PRESSURE_LEVELS)
    total_elements_per_level = n_train_times * n_lat * n_lon

    ch_start = 0
    for var_name in VARIABLES:
        da = ds[var_name]
        logger.info(f"Computing mean & std for variable '{var_name}' across all {n_levels} levels...")

        da_train = da.isel(time=train_indices)

        sum_x = np.zeros(n_levels, dtype=np.float64)
        sum_x2 = np.zeros(n_levels, dtype=np.float64)

        for start_i in range(0, n_train_times, chunk_size):
            end_i = min(start_i + chunk_size, n_train_times)
            # chunk_vals: (chunk_time, 13, lon, lat)
            chunk_vals = da_train.isel(time=slice(start_i, end_i)).values.astype(np.float64)
            sum_x += np.sum(chunk_vals, axis=(0, 2, 3))
            sum_x2 += np.sum(chunk_vals ** 2, axis=(0, 2, 3))

        ch_means = sum_x / total_elements_per_level
        ch_vars = (sum_x2 / total_elements_per_level) - (ch_means ** 2)
        ch_stds = np.sqrt(np.maximum(ch_vars, 1e-12))
        ch_stds = np.where(ch_stds < 1e-6, 1.0, ch_stds)

        means[ch_start : ch_start + n_levels] = ch_means
        stds[ch_start : ch_start + n_levels] = ch_stds
        ch_start += n_levels

    return (
        means.astype(np.float32),
        stds.astype(np.float32),
        lats.astype(np.float32),
        lons.astype(np.float32),
        times[train_indices],
    )


def compute_residuals_and_high_std(
    train_state_mmap: np.ndarray,
    k_c: int = 8,
    chunk_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 6-hour residual std and high-frequency band std on z-scored training data.

    Args:
        train_state_mmap: Memory-mapped z-scored array of shape (T, 78, 121, 240).
        k_c: Cutoff wavenumber along longitude.
        chunk_size: Number of timesteps per processing batch.

    Returns:
        (residual_std, raw_residual_std_dummy, high_std)
    """
    T, C, H, W = train_state_mmap.shape
    assert C == 78, f"Expected 78 channels, got {C}"

    # Residuals are defined between consecutive 6h timesteps: t and t+1
    n_res_pairs = T - 1
    total_res_elements = n_res_pairs * H * W
    total_state_elements = T * H * W

    sum_res2 = np.zeros(C, dtype=np.float64)
    sum_high2 = np.zeros(C, dtype=np.float64)

    logger.info(f"Computing residual std and high-frequency band std across {T} training timesteps...")

    for start_t in range(0, T, chunk_size):
        end_t = min(start_t + chunk_size, T)
        # Load chunk into memory as float32: shape (chunk_T, C, H, W)
        chunk = train_state_mmap[start_t:end_t].astype(np.float32)

        # 1. High frequency band decomposition
        # split_bands_zonal works along last axis W
        _, high = split_bands_zonal(chunk, k_c=k_c, mask_type="sharp")
        sum_high2 += np.sum(high ** 2, axis=(0, 2, 3), dtype=np.float64)

        # 2. Residual differences (if chunk has valid adjacent pairs)
        if start_t < n_res_pairs:
            res_end = min(end_t, n_res_pairs)
            # Need t and t+1
            chunk_curr = train_state_mmap[start_t:res_end].astype(np.float32)
            chunk_next = train_state_mmap[start_t + 1 : res_end + 1].astype(np.float32)
            diff = chunk_next - chunk_curr
            sum_res2 += np.sum(diff ** 2, axis=(0, 2, 3), dtype=np.float64)

    residual_std = np.sqrt(sum_res2 / total_res_elements).astype(np.float32)
    residual_std = np.where(residual_std < 1e-6, 1.0, residual_std)

    high_std = np.sqrt(sum_high2 / total_state_elements).astype(np.float32)
    high_std = np.where(high_std < 1e-6, 1.0, high_std)

    return residual_std, residual_std, high_std


def save_stats(
    stats_path: Union[str, Path],
    mean: np.ndarray,
    std: np.ndarray,
    residual_std: np.ndarray,
    high_std: np.ndarray,
    lat_weights: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    channel_names: List[str],
    variables: List[str],
    pressure_levels: List[int],
    k_c: int = 8,
) -> None:
    """Save all normalization statistics to an .npz archive."""
    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        stats_path,
        mean=mean,
        std=std,
        residual_std=residual_std,
        high_std=high_std,
        lat_weights=lat_weights,
        latitudes=latitudes,
        longitudes=longitudes,
        channel_names=np.array(channel_names, dtype=str),
        variables=np.array(variables, dtype=str),
        pressure_levels=np.array(pressure_levels, dtype=np.int32),
        k_c=np.int32(k_c),
    )
    logger.info(f"Successfully saved normalization statistics to {stats_path}")


def load_stats(stats_path: Union[str, Path] = "data/stats/state_stats.npz") -> Dict[str, Any]:
    """Load statistics archive into a dictionary of numpy arrays."""
    stats_path = Path(stats_path)
    if not stats_path.exists():
        raise FileNotFoundError(f"Statistics file not found at: {stats_path}")
    data = np.load(stats_path)
    return {k: data[k] for k in data.files}


if __name__ == "__main__":
    from src.data.preprocess import preprocess_data
    from src.common.config import load_config
    cfg = load_config("configs/base.yaml")
    preprocess_data(cfg)
