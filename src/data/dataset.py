"""PyTorch Dataset definitions for ERA5 weather fields with test-split security guard."""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.inputs import build_input, load_c2_matrix
from src.data.stats import load_stats


class WeatherDataset(Dataset):
    """Memory-mapped ERA5 Dataset supporting C0, C1, and C2 representations.

    Security Rule: Access to split='test' (2020) is strictly guarded to prevent
    data leakage. It raises PermissionError unless ALLOW_TEST=1 is set in the environment.
    """

    def __init__(
        self,
        split: str = "train",
        condition: str = "C0",
        n_steps: int = 1,
        processed_dir: Union[str, Path] = "data/processed",
        stats_path: Union[str, Path] = "data/stats/state_stats.npz",
        c2_path: Union[str, Path] = "data/stats/c2_mix.pt",
        k_c: int = 8,
        c2_variant: str = "C2b",
        mask_type: str = "sharp",
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            split: 'train' | 'val' | 'test'. Selects `{split}_state.npy` in `processed_dir`.
            condition: Input representation 'C0', 'C1' or 'C2' (see README, Method).
            n_steps: Number of future 6-hourly targets returned per sample
                (1 for Stage A, 2/4/8 for the Stage B BPTT curriculum).
            processed_dir: Folder written by `python -m src.data.preprocess`
                (z-score normalized float16 memmaps of shape (T, 78, 121, 240)).
            stats_path: Normalization statistics (`residual_std`, `high_std`, `lat_weights`).
            c2_path: Fixed QR-orthogonal mixing matrix for C2; regenerated if missing.
            k_c: Zonal wavenumber cutoff for the C1 low/high band split.
            c2_variant: 'C2a' (3x channel duplication) or 'C2b' (fixed orthogonal mixing, default).
            mask_type: 'sharp' (boxcar) or 'smooth' (Butterworth) zonal mask for the C1 split.
            dtype: Tensor dtype returned to the model.
        """
        self.split = split.lower()
        self.condition = condition.upper()
        self.n_steps = n_steps
        self.processed_dir = Path(processed_dir)
        self.stats_path = Path(stats_path)
        self.c2_path = Path(c2_path)
        self.k_c = k_c
        self.c2_variant = c2_variant
        self.mask_type = mask_type
        self.dtype = dtype

        # Security check: guarded test split
        if self.split == "test":
            if os.environ.get("ALLOW_TEST") != "1":
                raise PermissionError(
                    "Attempted to access test split without permission! "
                    "Evaluation on 2020 test data is guarded to prevent data leakage. "
                    "Set environment variable ALLOW_TEST=1 only during final Phase 7 evaluation."
                )

        # Load processed state array (memory-mapped)
        state_file = self.processed_dir / f"{self.split}_state.npy"
        times_file = self.processed_dir / f"{self.split}_times.npy"

        if state_file.exists():
            self.state = np.load(state_file, mmap_mode="r")
            self.times = np.load(times_file) if times_file.exists() else None
            self.num_timesteps = self.state.shape[0]
        else:
            self.state = None
            self.times = None
            self.num_timesteps = 0

        # Load stats if available
        if self.stats_path.exists():
            stats = load_stats(self.stats_path)
            # residual_std in z-score units: shape (78,)
            self.residual_std = torch.from_numpy(stats["residual_std"]).to(self.dtype)
            self.high_std = torch.from_numpy(stats["high_std"]).to(self.dtype)
            self.lat_weights = torch.from_numpy(stats["lat_weights"]).to(self.dtype)
        else:
            self.residual_std = None
            self.high_std = None
            self.lat_weights = None

        # Load C2 matrix if condition requires C2
        if "C2" in self.condition:
            if self.c2_path.exists():
                self.c2_matrix = torch.load(self.c2_path, map_location="cpu", weights_only=True)
            else:
                self.c2_matrix = load_c2_matrix(self.c2_path)
        else:
            self.c2_matrix = None

    def __len__(self) -> int:
        """Number of valid samples: each needs one previous state (t-6h) and n_steps targets."""
        if self.state is None:
            return 0
        # Valid item index i needs i-1 >= 0 and i+n_steps < T
        # idx ranges from 0 to T - 1 - n_steps - 1
        valid_len = self.num_timesteps - 1 - self.n_steps
        return max(0, valid_len)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Fetch sample for index `idx`.

        Returns:
            Dictionary containing:
                - 'input': Multi-channel input tensor (C_in, 121, 240);
                  C_in = 156 for C0 and 468 for C1/C2
                - 'target_residual': Normalized 6-hour difference tensor (78, 121, 240)
                - 'x_prev': State at t - 6h (78, 121, 240)
                - 'x_curr': State at t (78, 121, 240)
                - 'targets': Future states (n_steps, 78, 121, 240)
                - 'time': Timestamp string or datetime
        """
        if self.state is None:
            raise RuntimeError(f"Processed state data not found for split '{self.split}'.")

        # Map idx (0..len-1) to timestep t (1 .. T - 1 - n_steps)
        t = idx + 1

        # Load slices from memory-mapped array and cast to requested dtype
        raw_prev = self.state[t - 1].astype(np.float32)  # t - 6h
        raw_curr = self.state[t].astype(np.float32)      # t
        raw_targets = self.state[t + 1 : t + 1 + self.n_steps].astype(np.float32)  # future rollout

        x_prev = torch.from_numpy(raw_prev).to(self.dtype)
        x_curr = torch.from_numpy(raw_curr).to(self.dtype)
        targets = torch.from_numpy(raw_targets).to(self.dtype)

        # Build multi-channel input (C0, C1, or C2)
        inp = build_input(
            x_prev=x_prev,
            x_curr=x_curr,
            condition=self.condition,
            k_c=self.k_c,
            high_std=self.high_std,
            c2_matrix=self.c2_matrix,
            c2_variant=self.c2_variant,
            mask_type=self.mask_type,
        )

        # Compute normalized target residual for the first rollout step: (x(t+6h) - x(t)) / residual_std
        x_next = targets[0]
        raw_diff = x_next - x_curr
        if self.residual_std is not None:
            # Reshape residual_std to broadcast against (..., C, H, W)
            rs = self.residual_std.to(dtype=x_curr.dtype, device=x_curr.device)
            target_shape = [1] * (raw_diff.dim() - 3) + [raw_diff.shape[-3], 1, 1]
            rs = rs.view(*target_shape)
            rs = torch.clamp(rs, min=1e-6)
            target_residual = raw_diff / rs
        else:
            target_residual = raw_diff

        time_val = str(self.times[t]) if self.times is not None else ""

        return {
            "input": inp,
            "target_residual": target_residual,
            "x_prev": x_prev,
            "x_curr": x_curr,
            "targets": targets,
            "time": time_val,
        }


class WeatherBenchDataset(WeatherDataset):
    """Backwards-compatible wrapper matching WeatherBenchDataset interface."""

    def __init__(
        self,
        split: str = "train",
        input_condition: str = "C0",
        data_dir: str = "data/processed",
        transform: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(
            split=split,
            condition=input_condition,
            processed_dir=data_dir,
            **kwargs,
        )
        self.input_condition = self.condition
        self.data_dir = self.processed_dir
        self.transform = transform

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (input_tensor, target_residual_tensor)."""
        sample = super().__getitem__(idx)
        return sample["input"], sample["target_residual"]
