"""End-to-end smoke test of the whole pipeline on the bundled sample data (CPU, no download).

What it does, using the project's own modules:
    1. Loads sample_data/era5_sample.zarr (4 consecutive 6-hourly ERA5 states) and normalizes it
       with the training statistics (src/data/stats.py), exactly as src/data/preprocess.py does.
    2. Builds the icosahedral multi-mesh (src/graph/build_mesh.py) and a WeatherGNN for each
       input representation C0 / C1 / C2 (src/models/gnn.py). The C1 band split and C2 mixing are
       recomputed at every step by src/rollout.py.
    3. Runs a 2-step (12 h) autoregressive rollout from (t-6h, t).
    4. Applies the output post-processors P1 (unsharp masking, src/dsp/unsharp.py) and P2
       (Wiener restoration, src/dsp/wiener.py) with the parameters fitted on validation data
       (example_outputs/post_params/).
    5. Scores everything with the evaluation code (lat-weighted RMSE from src/evaluate.py,
       high-k spectral retention from src/spectra.py) against the ERA5 truth and persistence.

IMPORTANT: by default the networks are **untrained** (trained checkpoints are not distributed).
WeatherGNN zero-initializes its output head (src/models/gnn.py), so an untrained model predicts
a zero 6-hour change and its rollout equals persistence exactly. The smoke test checks that:
  - every stage runs and returns finite, correctly shaped output;
  - C*_P0 equals persistence, which confirms that normalization, rollout and de-normalization
    are consistent;
  - P1/P2 change the forecast, so the DIP post-processing is actually applied.
It does **not** reproduce the reported skill, which is in example_outputs/. If you have a trained
model, pass --checkpoint results/checkpoints/C1/seed0/best.pt to score a real forecast.

Run from the repository root:
    python scripts/smoke_test.py                 # small model, about 1-3 minutes on a laptop CPU
    python scripts/smoke_test.py --full-size     # real architecture (mesh L5, 256 hidden, 6 layers)

Outputs (smoke_outputs/, gitignored):
    smoke_metrics.csv  one row per model x post-processor x variable x lead
    smoke_z500.png     Z500 at +12 h: truth, persistence and C1 with P0 / P1 / P2
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import load_config  # noqa: E402
from src.common.seed import set_seed  # noqa: E402
from src.data.inputs import load_c2_matrix  # noqa: E402
from src.data.stats import PRESSURE_LEVELS, VARIABLES, load_stats  # noqa: E402
from src.dsp.unsharp import unsharp_mask  # noqa: E402
from src.dsp.wiener import DEFAULT_LAT_EDGES, apply_wiener_filter, get_latitude_band_indices  # noqa: E402
from src.evaluate import compute_lat_weighted_rmse_per_init  # noqa: E402
from src.forecast import denormalize_to_eval_vars, load_model_from_checkpoint  # noqa: E402
from src.graph.build_mesh import build_and_cache_mesh  # noqa: E402
from src.models.gnn import WeatherGNN  # noqa: E402
from src.rollout import autoregressive_rollout  # noqa: E402
from src.spectra import compute_high_k_retention, compute_spectral_ratio, compute_zonal_power_spectrum  # noqa: E402

EVAL_VARS = ["Z500", "T850", "Q700"]
G_ACCEL = 9.80665
LEAD_STEPS = 2  # 2 x 6 h; the sample holds t-6h, t and two targets
# Climatology variables in sample_data/climatology_sample.zarr, in EVAL_VARS order, with the
# factor that converts them to evaluation units (gpm, K, g/kg).
CLIM_VARS = [("geopotential_500", 1 / G_ACCEL), ("temperature_850", 1.0), ("specific_humidity_700", 1000.0)]


def load_sample(sample_dir: Path, stats: Dict, clip_zscore: float):
    """Return (z-scored states (T, 78, lat, lon) float32, latitudes, climatology (T, 3, lat, lon))."""
    era5 = xr.open_zarr(sample_dir / "era5_sample.zarr")
    # Channel order must match training: variable-major, 13 levels each (src/data/stats.py).
    blocks = [era5[v].sel(level=PRESSURE_LEVELS).transpose("time", "level", "latitude", "longitude").values
              for v in VARIABLES]
    state = np.concatenate(blocks, axis=1).astype(np.float32)
    mean, std = stats["mean"].reshape(1, -1, 1, 1), stats["std"].reshape(1, -1, 1, 1)
    z = np.clip((state - mean) / std, -clip_zscore, clip_zscore).astype(np.float32)

    clim_ds = xr.open_zarr(sample_dir / "climatology_sample.zarr")
    clim = np.stack([clim_ds[name].transpose("time", "latitude", "longitude").values * factor
                     for name, factor in CLIM_VARS], axis=1).astype(np.float32)
    return z, era5.latitude.values, clim


def build_model(condition: str, cfg: Dict, graph_path: Path, hidden_dim: int, layers: int) -> WeatherGNN:
    """WeatherGNN with the input width of each condition (C0: 2 x 78, C1/C2: 6 x 78 channels)."""
    in_channels = 156 if condition == "C0" else 468
    return WeatherGNN(in_channels=in_channels, out_channels=78, hidden_dim=hidden_dim,
                      processor_layers=layers, graph=graph_path, use_checkpointing=False).eval()


def apply_post(fc: np.ndarray, clim: np.ndarray, lats: np.ndarray, p1: Dict, p2_gains: np.ndarray):
    """Apply P1 and P2 to a forecast (leads, 3, lat, lon), using the same calls as scripts/apply_post.py."""
    out_p1, out_p2 = np.empty_like(fc), np.empty_like(fc)
    bands = get_latitude_band_indices(lats, DEFAULT_LAT_EDGES)
    for l in range(fc.shape[0]):
        for v, var in enumerate(EVAL_VARS):
            prm = p1["best_per_var_lead"][var][l]
            out_p1[l, v], _ = unsharp_mask(fc[l, v][None], sigma=prm["sigma"], amount=prm["lambda"],
                                           climatology=clim[l, v][None], clip_q=(var == "Q700"), q_var_idx=None)
            out_p2[l, v], _ = apply_wiener_filter(fc[l, v][None], gains=p2_gains[l, v], band_indices=bands,
                                                  climatology=clim[l, v][None], clip_q=(var == "Q700"),
                                                  q_var_idx=None)
    return out_p1, out_p2


def score(name: str, fc: np.ndarray, truth: np.ndarray, lats: np.ndarray, k_c: int) -> List[Dict]:
    """Lat-weighted RMSE and mid-latitude high-k retention for every variable and lead."""
    rows = []
    for l in range(fc.shape[0]):
        for v, var in enumerate(EVAL_VARS):
            rmse = float(compute_lat_weighted_rmse_per_init(fc[l, v][None], truth[l, v][None], lats).mean())
            _, s_fc = compute_zonal_power_spectrum(fc[l, v], latitudes=lats)
            _, s_tr = compute_zonal_power_spectrum(truth[l, v], latitudes=lats)
            ret = compute_high_k_retention(compute_spectral_ratio(s_fc, s_tr), k_c=k_c)
            rows.append(dict(model=name, var=var, lead_hours=6 * (l + 1), rmse=rmse, high_k_retention=ret))
    return rows


def plot_z500(panels: Dict[str, np.ndarray], lats: np.ndarray, path: Path) -> None:
    """Z500 maps at the last lead (top) and each forecast's error vs ERA5 (bottom).

    Plain matplotlib, so cartopy is not required. The first panel must be the truth.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(panels)
    truth = panels[names[0]]
    origin = "lower" if lats[0] < lats[-1] else "upper"
    kw = dict(origin=origin, extent=[0, 360, -90, 90], aspect="auto")
    vmin, vmax = min(p.min() for p in panels.values()), max(p.max() for p in panels.values())
    err_lim = max(np.abs(panels[n] - truth).max() for n in names[1:])

    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 4.6), constrained_layout=True)
    for j, name in enumerate(names):
        im = axes[0, j].imshow(panels[name], cmap="viridis", vmin=vmin, vmax=vmax, **kw)
        axes[0, j].set_title(name, fontsize=10)
        if j == 0:
            axes[1, j].axis("off")
            continue
        im_err = axes[1, j].imshow(panels[name] - truth, cmap="RdBu_r", vmin=-err_lim, vmax=err_lim, **kw)
        axes[1, j].set_title(f"{name} - truth", fontsize=9)
    fig.colorbar(im, ax=axes[0, :], shrink=0.8, label="Z500 [gpm]")
    fig.colorbar(im_err, ax=axes[1, 1:], shrink=0.8, label="error [gpm]")
    fig.suptitle(f"Smoke test: Z500 at +{6 * LEAD_STEPS} h (untrained model = persistence unless --checkpoint)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_smoke(
    sample_dir: Path = Path("sample_data"),
    out_dir: Path = Path("smoke_outputs"),
    post_dir: Path = Path("example_outputs/post_params"),
    conditions: tuple = ("C0", "C1", "C2"),
    mesh_level: int = 3,
    hidden_dim: int = 64,
    processor_layers: int = 2,
    checkpoint: Optional[str] = None,
    make_plot: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """Run the whole smoke pipeline and return the metrics table. Also used by tests/test_smoke.py."""
    t0 = time.time()
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/base.yaml")
    data_cfg = cfg["data"]
    k_c = int(data_cfg["k_c"])

    stats = load_stats(sample_dir / "state_stats.npz")
    z, lats, clim = load_sample(sample_dir, stats, float(data_cfg.get("clip_zscore", 10.0)))
    print(f"[1/5] sample loaded: states {z.shape}, latitudes {lats[0]:.1f}..{lats[-1]:.1f}")

    # Physical truth for the two target times and persistence (= the state at t) as a baseline.
    truth = denormalize_to_eval_vars(z[2:2 + LEAD_STEPS], stats["mean"], stats["std"])
    persistence = np.repeat(denormalize_to_eval_vars(z[1:2], stats["mean"], stats["std"]), LEAD_STEPS, axis=0)
    clim_leads = clim[2:2 + LEAD_STEPS]

    residual_std = torch.from_numpy(stats["residual_std"]).float()
    high_std = torch.from_numpy(stats["high_std"]).float()
    c2_matrix = load_c2_matrix(sample_dir / "c2_mix.pt")
    x_prev, x_curr = torch.from_numpy(z[0:1]), torch.from_numpy(z[1:2])

    p1_by_cond = {c: json.loads((post_dir / f"p1_{c.lower()}_seed0.json").read_text()) for c in ("C0", "C1", "C2")}
    p2_by_cond = {c: np.load(post_dir / f"p2_{c.lower()}_seed0.npz")["gains_spec"] for c in ("C0", "C1", "C2")}

    if checkpoint:
        models = {}
        model, ckpt = load_model_from_checkpoint(checkpoint, torch.device("cpu"))
        models[ckpt.get("config", {}).get("input_condition", "C0").upper()] = model
        print(f"[2/5] loaded trained checkpoint {checkpoint}")
    else:
        graph_path = build_and_cache_mesh(mesh_level=mesh_level, n_lat=len(lats), n_lon=z.shape[-1],
                                          cache_dir=str(out_dir / "graphs"))
        models = {c: build_model(c, cfg, graph_path, hidden_dim, processor_layers) for c in conditions}
        n_par = sum(p.numel() for p in models[conditions[0]].parameters())
        print(f"[2/5] mesh level {mesh_level} built; {len(models)} untrained models "
              f"({n_par:,} parameters for {conditions[0]})")

    rows = score("persistence", persistence, truth, lats, k_c)
    forecasts = {}
    for cond, model in models.items():
        with torch.no_grad():
            traj = autoregressive_rollout(model, x_prev, x_curr, lead_steps=LEAD_STEPS, condition=cond, k_c=k_c,
                                          residual_scale=residual_std, high_std=high_std, c2_matrix=c2_matrix,
                                          mask_type=data_cfg.get("mask_type", "sharp"),
                                          c2_variant=data_cfg.get("c2_variant", "C2b"), device=torch.device("cpu"))
        fc = denormalize_to_eval_vars(traj[0], stats["mean"], stats["std"])  # (leads, 3, lat, lon)
        fc_p1, fc_p2 = apply_post(fc, clim_leads, lats, p1_by_cond[cond], p2_by_cond[cond])
        for p_name, arr in (("P0", fc), ("P1", fc_p1), ("P2", fc_p2)):
            assert arr.shape == truth.shape and np.isfinite(arr).all(), f"bad output for {cond}_{p_name}"
            forecasts[f"{cond}_{p_name}"] = arr
            rows += score(f"{cond}_{p_name}", arr, truth, lats, k_c)
        if not checkpoint:
            # Zero-initialized output head => an untrained rollout must reproduce persistence.
            assert np.allclose(fc, persistence, rtol=1e-4, atol=1e-3), f"{cond}_P0 differs from persistence"
        assert not np.allclose(fc_p2, fc), f"P2 left {cond} unchanged"
    print(f"[3/5] rollouts done: {LEAD_STEPS} steps for {', '.join(models)}")
    print(f"[4/5] P1/P2 applied with validation-fitted parameters from {post_dir}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "smoke_metrics.csv", index=False)
    if make_plot:
        cond = "C1" if "C1" in models else next(iter(models))
        last = LEAD_STEPS - 1
        panels = {"ERA5 truth": truth[last, 0], "persistence": persistence[last, 0]}
        panels.update({f"{cond}_{p}": forecasts[f"{cond}_{p}"][last, 0] for p in ("P0", "P1", "P2")})
        plot_z500(panels, lats, out_dir / "smoke_z500.png")
    print(f"[5/5] wrote {out_dir / 'smoke_metrics.csv'}" + (f" and {out_dir / 'smoke_z500.png'}" if make_plot else "")
          + f" in {time.time() - t0:.0f} s")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU smoke test of the full pipeline on sample_data/.")
    parser.add_argument("--full-size", action="store_true",
                        help="Use the real architecture (mesh level 5, hidden 256, 6 processor layers). Slower.")
    parser.add_argument("--mesh-level", type=int, default=3, help="Icosahedral refinement level (default 3)")
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint (e.g. .../C1/seed0/best.pt)")
    parser.add_argument("--out-dir", default="smoke_outputs")
    args = parser.parse_args()

    size = dict(mesh_level=5, hidden_dim=256, processor_layers=6) if args.full_size else \
        dict(mesh_level=args.mesh_level, hidden_dim=64, processor_layers=2)
    df = run_smoke(out_dir=Path(args.out_dir), checkpoint=args.checkpoint, **size)
    lead = df.lead_hours.max()
    print(f"\nRMSE at +{lead} h (untrained models reproduce persistence; P1/P2 then modify it):")
    print(df[df.lead_hours == lead].pivot(index="model", columns="var", values="rmse").round(3).to_string())
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
