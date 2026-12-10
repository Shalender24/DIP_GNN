"""Input representation builders for C0, C1, and C2 conditions."""

from pathlib import Path
from typing import Optional, Union, Tuple
import torch
import torch.nn.functional as F
import numpy as np

from src.dsp.fft_bands import split_bands_zonal


def generate_c2b_matrix(
    in_channels: int = 156,
    out_extra: int = 312,
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Generate and optionally save a fixed, deterministic orthogonal 1x1 mixing matrix for C2b.

    Args:
        in_channels: Base channel count (156 for C0).
        out_extra: Additional channels to synthesize (312 to achieve 468 total).
        seed: Random seed for exact reproducibility.
        save_path: Path to save the matrix tensor.

    Returns:
        Weight tensor of shape (out_extra, in_channels).
    """
    gen = torch.Generator().manual_seed(seed)
    # Generate random matrix and perform QR decomposition for orthogonality
    total_rows = max(in_channels, out_extra)
    # Use float32
    rand_mat = torch.randn(total_rows, in_channels, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(rand_mat)
    # Slice to out_extra rows
    if total_rows < out_extra:
        # Stack multiple orthogonal projections if out_extra > in_channels
        blocks = []
        rem = out_extra
        while rem > 0:
            rand_b = torch.randn(in_channels, in_channels, generator=gen, dtype=torch.float32)
            qb, _ = torch.linalg.qr(rand_b)
            take = min(rem, in_channels)
            blocks.append(qb[:take])
            rem -= take
        mix_mat = torch.cat(blocks, dim=0)
    else:
        mix_mat = q[:out_extra]

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mix_mat, save_path)

    return mix_mat


def load_c2_matrix(
    matrix_path: Union[str, Path] = "data/stats/c2_mix.pt",
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Load or generate the fixed C2b mixing matrix."""
    p = Path(matrix_path)
    if p.exists():
        mat = torch.load(p, map_location="cpu", weights_only=True)
    else:
        mat = generate_c2b_matrix(save_path=p)
    if device is not None:
        mat = mat.to(device)
    return mat


def build_input(
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    condition: str = "C0",
    k_c: int = 8,
    high_std: Optional[Union[torch.Tensor, np.ndarray]] = None,
    c2_matrix: Optional[torch.Tensor] = None,
    c2_variant: str = "C2b",
    mask_type: str = "sharp",
) -> torch.Tensor:
    """Construct multi-channel input representation for C0, C1, or C2.

    Unified function used identically during training and autoregressive rollout.

    Args:
        x_prev: State tensor at t - 6h. Shape (..., C, H, W) where C=78, H=64, W=128.
        x_curr: State tensor at t. Shape (..., C, H, W).
        condition: 'C0', 'C1', or 'C2'.
        k_c: Cutoff wavenumber for C1 zonal band splitting.
        high_std: Standard deviation of high band per channel, shape (78,).
        c2_matrix: Fixed orthogonal mixing weight for C2b, shape (312, 156).
        c2_variant: 'C2a' (3x duplicate) or 'C2b' (orthogonal mixing).
        mask_type: 'sharp' or 'smooth' for zonal Fourier filter.

    Returns:
        Tensor of shape (..., C_in, H, W):
            - C0: 156 channels
            - C1: 468 channels
            - C2: 468 channels
    """
    cond = condition.upper()

    # Base concatenated input [x_prev, x_curr]: (..., 156, H, W)
    base_input = torch.cat([x_prev, x_curr], dim=-3)

    if cond == "C0":
        return base_input

    elif cond == "C1":
        # Compute zonal bands for x_prev and x_curr
        low_prev, high_prev = split_bands_zonal(x_prev, k_c=k_c, mask_type=mask_type)
        low_curr, high_curr = split_bands_zonal(x_curr, k_c=k_c, mask_type=mask_type)

        # Normalize high frequencies by high_std so their magnitude is comparable
        if high_std is not None:
            if isinstance(high_std, np.ndarray):
                high_std = torch.from_numpy(high_std)
            # Reshape high_std to broadcast against (..., C, H, W)
            hs = high_std.to(dtype=high_prev.dtype, device=high_prev.device)
            target_shape = [1] * (high_prev.dim() - 3) + [high_prev.shape[-3], 1, 1]
            hs = hs.view(*target_shape)
            # Safeguard division by tiny std
            hs = torch.clamp(hs, min=1e-6)
            high_prev = high_prev / hs
            high_curr = high_curr / hs

        # Input: [x_prev, x_curr, low_prev, low_curr, high_prev, high_curr] -> 78*6 = 468 channels
        out = torch.cat([base_input, low_prev, low_curr, high_prev, high_curr], dim=-3)
        return out

    elif cond in ("C2", "C2A", "C2B"):
        variant = c2_variant.upper() if cond == "C2" else cond
        if variant == "C2A":
            # Simple 3x repetition of the 156-channel input
            return torch.cat([base_input, base_input, base_input], dim=-3)
        else:
            # C2b: Fixed random orthogonal 1x1 mixing producing 312 extra channels
            if c2_matrix is None:
                c2_matrix = load_c2_matrix()
            mat = c2_matrix.to(dtype=base_input.dtype, device=base_input.device)

            # Conv2d / 1x1 linear mixing along channel dimension
            # mat shape: (312, 156)
            # base_input shape: (..., 156, H, W)
            orig_shape = base_input.shape
            H, W = orig_shape[-2], orig_shape[-1]
            flat_input = base_input.view(-1, 156, H * W)  # (B_flat, 156, H*W)
            # extra: (B_flat, 312, H*W)
            extra = torch.bmm(mat.unsqueeze(0).expand(flat_input.shape[0], -1, -1), flat_input)
            extra_shape = list(orig_shape[:-3]) + [312, H, W]
            extra = extra.view(*extra_shape)

            return torch.cat([base_input, extra], dim=-3)

    else:
        raise ValueError(f"Unknown condition '{condition}'. Expected 'C0', 'C1', or 'C2'.")
