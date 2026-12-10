# Enhancing Spatial Detail in GNN Weather Forecasts with Digital Image Processing

**Author:** Shalender Bhandari  
**Institution:** Department of Applied Computer Science, University of Winnipeg

**Course:** Digital Image Processing

**Professor:** Dr. Qian Liu

---

## 1. Project Overview

Autoregressive Graph Neural Network (GNN) weather forecasters trained with deterministic MSE losses produce accurate synoptic-scale predictions, yet tend to attenuate high-wavenumber spatial detail (visual blur) across multi-day rollouts. This repository investigates whether classical **Digital Image Processing (DIP)** operators applied at the **input** (frequency-band decomposition) or **output** (unsharp masking and Wiener spectral restoration) improve spatial fidelity on global atmospheric fields while strictly controlling for model parameter capacity.

### Experimental Design ($3 \times 3$ Factorial)

All conditions share the same 6-layer Encoder–Processor–Decoder `WeatherGNN` backbone (`hidden_dim=256`, Level-5 icosahedral spherical multi-mesh with 10,242 mesh nodes) operating on a **$1.5^\circ$ equiangular latitude–longitude grid ($121 \times 240$, 29,040 grid points)** with **78 atmospheric channels** (6 variables $\times$ 13 pressure levels, 6-hourly steps):

- **Input Representations ($C$):**
  - `C0` (`configs/c0.yaml`): Baseline concatenated consecutive states $[x(t-6\text{h}),\, x(t)]$ (**156 channels**).
  - `C1` (`configs/c1.yaml`): Zonal real-FFT band decomposition $[x,\, x_{\text{low}},\, x_{\text{high}}]$ at cutoff wavenumber $k_c = 16$ with variance-normalized high-frequency channels, recomputed dynamically at every autoregressive rollout step (**468 channels**).
  - `C2` (`configs/c2.yaml`): Capacity control (`c2_variant: C2b`) appending 312 fixed QR-orthogonal $1 \times 1$ channel-mixed features (**468 channels**; identical parameter count to `C1` with zero spatial filtering).
- **Output Post-Processing ($P$, fitted strictly on validation and frozen prior to testing):**
  - `P0`: Identity (raw autoregressive GNN rollout).
  - `P1`: Spherical anomaly unsharp masking (periodic circular padding along longitude, replicate padding across poles, and non-negativity clipping on specific humidity).
  - `P2`: Five-band latitude-stratified anomaly Wiener spectral restoration (`W_spec`, preserving planetary scales $k \le 2$ at unity gain and clipping gains to $[0.5, 3.0]$).

### Dataset, Splits & Target Fields

- **Source:** WeatherBench 2 ERA5 reanalysis, hourly climatology (`1990–2019`), and operational ECMWF IFS HRES forecasts (`1.5^\circ` conservative equiangular grid; remote GCS URIs configured in `configs/base.yaml`).
- **Variables (6 $\times$ 13 pressure levels = 78 channels):** `temperature`, `geopotential`, `specific_humidity`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity` at `[50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]` hPa.
- **Temporal Splits (`configs/base.yaml`):**
  - **Train:** `2010–2016` (plus `2009-12-31` boundary context for $t-6\text{h}$)
  - **Validation:** `2017–2018`
  - **Buffer Gap:** `2019` (excluded)
  - **Test:** `2020` (access guarded in code; requires `ALLOW_TEST=1`)
- **Primary Evaluation Fields (`configs/eval.yaml`):** `Z500` (gpm), `T850` (K), `Q700` (g/kg) across 6h–120h (20-step / 5-day) rollouts.

---

## 2. Repository Structure

```text
DIP_Project/
├── configs/
│   ├── base.yaml                  # Core data, mesh, and training hyperparameters
│   ├── c0.yaml, c1.yaml, c2.yaml  # Condition overrides (C0, C1, C2)
│   ├── eval.yaml                  # Evaluation lead times, variables, bootstrap settings
│   ├── post/                      # Post-processing configurations (p1.yaml, p2.yaml)
│   └── ablations/                 # Ablation configurations (k_c sweep, Stage A, etc.)
├── src/
│   ├── common/                    # Config loader, geometry, I/O, logging, seeding
│   ├── data/                      # WeatherBench 2 download, preprocessing, stats, Dataset
│   ├── dsp/                       # Zonal rFFT band splitting, spherical unsharp, Wiener filter
│   ├── graph/                     # Level-5 icosahedral multi-mesh & bipartite graph builder
│   ├── models/                    # WeatherGNN and InteractionLayer message-passing blocks
│   ├── train.py                   # Stage A (1-step) & Stage B (multi-step BPTT) training
│   ├── rollout.py                 # Autoregressive step & BPTT rollout engine
│   ├── forecast.py                # Phase 5 forecast Zarr generator
│   ├── baselines.py               # Truth, Persistence, Climatology, and IFS HRES builders
│   ├── evaluate.py                # Phase 7 evaluation metrics, spectra, and hypothesis tests
│   ├── spectra.py                 # Mid-latitude zonal power spectra & high-k retention
│   └── bootstrap.py               # Moving-block bootstrap CIs and H1/H2/RQ3 decision rules
├── scripts/                       # Training, Slurm, rollout, post-proc, eval & figure scripts
├── tests/                         # Automated pytest unit & integration tests
├── Makefile                       # Convenience targets for setup, data, train, and test
├── pyproject.toml                 # Package metadata, Ruff & pytest configuration
└── requirements.txt               # Python dependencies
```

*(Runtime directories `data/` and `results/` are created locally during execution and ignored by git.)*

---

## 3. Environment Setup

- **Python:** `>= 3.10`
- **Hardware:** NVIDIA GPU with `bf16` support recommended (tested with CUDA; Slurm scripts target Alliance Canada GPUs).

```bash
# 1. Clone the repository
git clone https://github.com/Shalender24/DIP_Project.git
cd DIP_Project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note for NVIDIA RTX 50-series (Blackwell / sm_120):** Install PyTorch with CUDA 13.0 wheels as noted in `requirements.txt`:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --force-reinstall
> ```

Verify the installation with the unit test suite:

```bash
pytest tests/ -v
# or: make test
```

---

## 4. Data Preparation & Mesh Setup

1. **Inspect remote WeatherBench 2 stores (dry run):**
   ```bash
   python -m src.data.download --dry-run
   ```

2. **Download ERA5, climatology, and IFS HRES stores:**
   ```bash
   python -m src.data.download
   # or: make data
   ```
   *(Optional flags: `--dataset {all,era5,climatology,ifs_hres}`, `--years ...`, `--start-year`, `--end-year`, `--start-date`, `--end-date`, `--combine-only`.)*

3. **Validate downloaded data:**
   ```bash
   python scripts/check_data.py
   # or: make check_data
   ```

4. **Compute normalization statistics (`data/stats/state_stats.npz`), `c2_mix.pt`, and memory-mapped `float16` splits (`data/processed/`):**
   ```bash
   python -m src.data.preprocess
   python scripts/check_phase2.py
   ```

5. **Build and cache the Level-5 icosahedral multi-mesh (`data/graphs/mesh_L5.pt`):**
   ```bash
   python -m src.graph.build_mesh
   ```

---

## 5. Training the Models

### Quick Sanity Dry Run
Verify model construction, forward/backward passes, and autoregressive step shapes on synthetic tensors before full training:

```bash
python -m src.train --config configs/c0.yaml --seed 0 --dry_run
# or: make dry_run COND=c0 SEED=0
```

### Full Two-Stage Training (Stage A + Stage B)

Training executes in two stages per `(condition, seed)`:
1. **Stage A (`--stage A`, default):** 40 epochs of single-step (6h) normalized residual prediction using AdamW (`lr=1e-3`, linear warmup + cosine decay, latitude-weighted MSE, `bf16` AMP).
2. **Stage B (`--stage B`):** Multi-step autoregressive Backpropagation Through Time (BPTT) curriculum over `[2, 4, 8]` rollout steps (12h, 24h, 48h) with activation checkpointing (`lr_stage_b=1e-4`).

Run both stages automatically (`--stage all`) for each experimental condition:

```bash
# Train C0 (Baseline), C1 (Zonal rFFT), and C2 (Capacity Control) for seed 0
python -m src.train --config configs/c0.yaml --seed 0 --stage all
python -m src.train --config configs/c1.yaml --seed 0 --stage all
python -m src.train --config configs/c2.yaml --seed 0 --stage all
```

Checkpoints (`best_stageA.pt`, `best.pt`, `last.pt`) and per-epoch metrics (`train_log.csv`) are saved under `results/checkpoints/{C0,C1,C2}/seed{seed}/`.

**Useful Training Flags (`src/train.py`):**
- `--stage {A,B,all}`: Run Stage A only, Stage B only (can pass `--resume path/to/best_stageA.pt`), or both sequentially.
- `--epochs <int>` / `--batch_size <int>`: Override config epoch count or batch size.
- `--device {cuda,cpu}`: Override execution device.
- `--max_steps <int>` / `--val_batches <int>`: Limit steps/batches for fast smoke tests.

### Batch & HPC Slurm Training Scripts

```bash
# Train a single condition + seed with logging to results/logs/
bash scripts/run_stages_all.sh c0 0

# Train all conditions (c0, c1, c2) across seeds 0, 1, 2 sequentially
bash scripts/run_stages_all.sh all

# Slurm submission (update --account in the .slurm files before submitting)
sbatch scripts/submit_stages.slurm c0 0      # Single condition & seed
sbatch scripts/submit_array.slurm             # Parallel array job for c0, c1, c2 (seed 0)
sbatch scripts/submit_all_conditions.slurm    # Sequential job for c0, c1, c2 (seed 0)
```

---

## 6. Forecast Generation & DIP Post-Processing

### Step 1: Generate 5-Day Autoregressive Rollouts & Baselines

> **Test-Split Guard:** Accessing the 2020 test split raises `PermissionError` unless `ALLOW_TEST=1` (PowerShell: `$env:ALLOW_TEST="1"`).

Run the complete forecast + baseline generation pipeline (builds `truth`, `persistence`, `climatology`, `ifs` baselines and generates `best.pt` / `best_stageA.pt` rollouts for `C0`, `C1`, `C2`):

```bash
# Linux / macOS / Git Bash
bash scripts/gen_forecasts.sh all cuda        # splits: val | test | all

# Slurm HPC
sbatch scripts/submit_forecasts.slurm
```

```powershell
# Windows PowerShell
.\scripts\gen_forecasts.ps1 -Split all -Device cuda
```

Or run individual modules directly:

```bash
# Build baselines (set ALLOW_TEST=1 when --split test)
python -m src.baselines --split val --baseline all --output_dir results/forecasts
ALLOW_TEST=1 python -m src.baselines --split test --baseline all --output_dir results/forecasts

# Generate 20-step (5-day) rollout from a checkpoint
python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split val --device cuda
ALLOW_TEST=1 python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split test --device cuda
```

### Step 2: Fit & Apply DIP Post-Processing (`P1` and `P2`)

`P1` (unsharp masking) and `P2` (Wiener gains) are fitted strictly on **validation** forecasts (`results/post_params/`) and then applied frozen to **test** forecasts (`results/forecasts/*_test_P1.zarr`, `*_test_P2.zarr`):

```bash
# Automated Phase 6 pipeline (tests -> validation fit -> test application -> diagnostic plots)
bash scripts/run_phase6.sh
# Windows PowerShell: .\scripts\run_phase6.ps1
```

Or run per condition manually:

```bash
# 1. Fit P1 & P2 on validation split only
python scripts/fit_post.py --cond C0 --seed 0 --k-cutoff 16
python scripts/fit_post.py --cond C1 --seed 0 --k-cutoff 16
python scripts/fit_post.py --cond C2 --seed 0 --k-cutoff 16

# 2. Apply frozen parameters to test split
ALLOW_TEST=1 python scripts/apply_post.py --cond C0 --seed 0 --split test
ALLOW_TEST=1 python scripts/apply_post.py --cond C1 --seed 0 --split test
ALLOW_TEST=1 python scripts/apply_post.py --cond C2 --seed 0 --split test
```

---

## 7. Evaluation, Benchmarks & Ablations

### Full Test-Set Evaluation & Hypothesis Testing

Computes latitude-weighted RMSE, ACC, 1,000-resample moving-block bootstrap 95% confidence intervals, bias, mid-latitude zonal spectral retention ($k > k_c$), Gibbs ringing fraction, SSIM, gradient-magnitude correlation, humidity clipping fraction, pre-registered hypothesis verdicts (`H1`, `H2`, `RQ3`), and 7 diagnostic figures:

```bash
# Automated Phase 7 pipeline (unit tests -> IFS check -> metrics -> 7 figures)
bash scripts/run_phase7.sh
# Windows PowerShell: .\scripts\run_phase7.ps1
```

Or run the evaluation module directly:

```bash
ALLOW_TEST=1 python -m src.evaluate \
    --split test \
    --seed 0 \
    --k_c 16 \
    --forecast_dir results/forecasts \
    --output_dir results/metrics
```

Outputs are written to `results/metrics/` (`metrics_long.csv`, `headline_metrics.csv`, `delta_metrics.csv`, `hypotheses.md`).

### Keisler (2022) / IFS HRES Comparison & Ablations

```bash
# Comparative evaluation vs digitized Keisler (2022) curves and IFS HRES
python scripts/compare_keisler.py

# Ablations: Stage A vs Stage B, zonal latitude bands, in-loop vs post-hoc stability, k_c sweep
python scripts/run_ablations.py

# Regenerate all evaluation, comparison, and ablation figures (results/figures/)
bash scripts/make_all_figures.sh
# Windows PowerShell: .\scripts\make_all_figures.ps1
```
