# Enhancing Spatial Detail in GNN Weather Forecasts with Digital Image Processing

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)
![Tests: pytest](https://img.shields.io/badge/tests-59%20passing-brightgreen.svg)

**Author:** Shalender Bhandari, Department of Applied Computer Science, University of Winnipeg
**Course:** Digital Image Processing, course project

This project treats global weather fields as multi-channel images and tests whether classical
**digital image processing (DIP)** can restore the small-scale detail that graph neural network
(GNN) weather forecasters lose over multi-day forecasts. Three input representations (C0–C2)
and three output post-processors (P0–P2) are compared in a controlled 3 × 3 design on
ERA5 reanalysis data from WeatherBench 2.

> **Try it in 2 minutes, without a GPU or a download:**
> `pip install -r requirements.txt`, then `python scripts/smoke_test.py`
> (see [Quick start](#6-quick-start-cpu-no-download)).

**Course:** Digital Image Processing

**Professor:** Dr. Qian Liu

---

## Contents

1. [Research objective](#1-research-objective)
2. [Method](#2-method)
3. [Repository structure](#3-repository-structure)
4. [Requirements](#4-requirements)
5. [Installation](#5-installation)
6. [Quick start (CPU, no download)](#6-quick-start-cpu-no-download)
7. [Data](#7-data)
8. [Full workflow, step by step](#8-full-workflow-step-by-step)
9. [Key parameters](#9-key-parameters)
10. [Outputs](#10-outputs)
11. [Results](#11-results)
12. [Known limitations and special considerations](#12-known-limitations-and-special-considerations)
13. [Author, acknowledgments and citation](#13-author-acknowledgments-and-citation)

---

## 1. Research objective

GNN forecasters such as Keisler (2022) are trained with a mean-squared-error loss and run
autoregressively, each 6-hour forecast feeding the next. MSE training rewards smooth "average"
forecasts, so fine spatial structure (high zonal wavenumbers) degrades over a 5-day forecast.
In image-processing terms the output gets blurred.

**Image-processing problem:** can classical DIP operators reduce this loss of detail without
hurting accuracy?

- On the **input**: give the network an explicit low/high frequency decomposition of each field
  (Fourier band splitting).
- On the **output**: sharpen the forecast (unsharp masking) or restore its spectrum (Wiener
  filtering).

**Pre-registered hypotheses** (fixed before any test result was seen; see `docs/planning/`):

- **H1:** Input band decomposition (C1) keeps more high-wavenumber power than the baseline (C0)
  **and** than a capacity-matched control (C2) at 3–5 day leads, for at most about 2% more RMSE.
- **H2:** Wiener restoration (P2) brings the spectrum closer to the truth than unsharp masking
  (P1), at equal or lower RMSE cost.
- **RQ3:** Are input-side (C) and output-side (P) interventions complementary (gains add up) or
  redundant?

## 2. Method

Every condition uses the same Encoder–Processor–Decoder **WeatherGNN** (Keisler-style, hidden
size 256, 6 message-passing layers, level-5 icosahedral multi-mesh with 10,242 nodes). It runs
on a **1.5° grid (121 × 240 points)** with **78 channels** (6 variables × 13 pressure levels)
and predicts the 6-hour change of the state.

| Input representation (C) | What the network sees | Channels |
|---|---|---|
| **C0**, baseline (`configs/c0.yaml`) | Two consecutive states `[x(t−6h), x(t)]` | 156 |
| **C1**, band split (`configs/c1.yaml`) | `[x, x_low, x_high]` from a zonal real FFT with cutoff wavenumber k_c = 16; high band variance-normalized; recomputed at every forecast step | 468 |
| **C2**, capacity control (`configs/c2.yaml`) | `x` plus 312 fixed random-orthogonal 1×1 channel mixtures: same parameter count as C1, **no** frequency information | 468 |

| Output post-processing (P) | Operation (fitted on **validation** data, frozen for test) |
|---|---|
| **P0** | None (raw forecast) |
| **P1** | Unsharp masking of the anomaly (forecast − climatology) with spherical padding: circular in longitude, replicate at the poles; humidity clipped at ≥ 0. Best (σ, λ) chosen per variable and lead |
| **P2** | Zonal Wiener spectral restoration of the anomaly, in 5 latitude bands; planetary scales k ≤ 2 kept at gain 1; gains clipped to [0.5, 3.0] |

Training runs in two stages: **Stage A**, 40 epochs of single-step training, then **Stage B**,
fine-tuning by backpropagation through 2-, 4- and 8-step forecasts. Evaluation covers 5-day
(20-step) forecasts on the held-out year 2020: latitude-weighted RMSE and ACC with
moving-block bootstrap 95% CIs, mid-latitude zonal power spectra, Gibbs-ringing detection, SSIM
and gradient correlation.

## 3. Repository structure

```text
DIP_Project/
├── README.md               ← you are here
├── LICENSE                 MIT
├── CITATION.cff            how to cite this code and the upstream data
├── requirements.txt        dependencies (minimum versions)
├── requirements-lock.txt   exact versions of the verified environment
├── environment.yml         conda alternative (easiest for cartopy on Windows)
├── pyproject.toml          package metadata, ruff and pytest settings
├── Makefile                shortcuts for every step (`make help`)
├── configs/                YAML settings: base.yaml, c0/c1/c2.yaml, eval.yaml, post/, ablations/
├── src/                    the pipeline as an importable package
│   ├── common/             config loading (with inheritance), geometry, I/O, logging, seeding
│   ├── data/               download (WeatherBench 2), preprocessing, normalization stats, Dataset
│   ├── dsp/                DIP operators: FFT band split, spherical unsharp mask, Wiener filter
│   ├── graph/              icosahedral multi-mesh and grid↔mesh graph construction
│   ├── models/             WeatherGNN and the message-passing layer
│   ├── train.py            Stage A / Stage B training
│   ├── rollout.py          shared single step and autoregressive forecast
│   ├── forecast.py         writes 5-day forecasts to Zarr
│   ├── baselines.py        truth, persistence, climatology and IFS HRES stores
│   ├── evaluate.py         metrics, bootstrap CIs, hypothesis verdicts
│   ├── spectra.py          zonal power spectra and high-k retention
│   └── bootstrap.py        moving-block bootstrap
├── scripts/                runnable steps: checks, post-processing fit/apply, figures, Slurm jobs,
│                           smoke test (smoke_test.py) and sample-data generator
├── tests/                  pytest suite (unit tests + end-to-end smoke test)
├── sample_data/            29 MB ERA5 extract used by the smoke test (see its README)
├── example_outputs/        final metrics, figures, fitted P1/P2 parameters, training curves
└── docs/
    ├── DATA.md             data sources, access, formats of every intermediate file, disk sizes
    ├── DECISIONS.md        dated development log
    └── planning/           original pre-registered plan, plus a table of deviations from it
```

`data/` and `results/` are created when the pipeline runs. They are gitignored because they hold
about 150 GB.

## 4. Requirements

| | Quick start / tests | Full pipeline |
|---|---|---|
| OS | Windows, Linux or macOS | Linux (Slurm scripts) or Windows (PowerShell scripts) |
| Python | 3.10–3.13 (verified on 3.13) | 3.10+ (training was run on 3.11) |
| Hardware | Any CPU, 8 GB RAM | NVIDIA GPU with bf16 support; training was run on **1 × H100 80 GB** |
| Disk | < 1 GB | **at least 150 GB** (see [`docs/DATA.md`](docs/DATA.md#4-disk-space-and-download-time)) |
| Time | about 2 min (smoke test), about 2 min (`pytest`) | about 3.5 days of training per condition on one H100 (3 conditions in parallel), plus a few hours for download, forecasts and evaluation |
| Internet | not needed | needed for the download (anonymous, no account) |

Main libraries: PyTorch, NumPy, SciPy, xarray, Zarr, Dask, gcsfs, pandas, matplotlib and
cartopy. See `requirements.txt` for minimum versions and `requirements-lock.txt` for exact ones.

## 5. Installation

```bash
git clone https://github.com/Shalender24/DIP_Project.git
cd DIP_Project

python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1

# CPU-only PyTorch is enough for the quick start; for a GPU pick a CUDA wheel from pytorch.org
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt        # or, for the exact verified versions: -r requirements-lock.txt
```

Alternative with conda (installs cartopy's GEOS/PROJ binaries for you):

```bash
conda env create -f environment.yml
conda activate dip-weather-gnn
```

> **NVIDIA RTX 50-series (Blackwell, sm_120):** CUDA 12.x wheels lack these kernels. Use
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --force-reinstall`.

Check the installation (about 2 minutes on a CPU; all tests should pass):

```bash
pytest -q          # or: make test
```

## 6. Quick start (CPU, no download)

```bash
python scripts/smoke_test.py           # or: make smoke
```

This runs **every stage of the pipeline** on the bundled ERA5 sample (`sample_data/`, 4 time
steps): normalization → mesh → C0/C1/C2 forecasts (2 steps, 12 h) → P1/P2 post-processing with
the parameters fitted on validation data → RMSE and spectral retention. Expected output:

```text
[1/5] sample loaded: states (4, 78, 121, 240), latitudes -90.0..90.0
[2/5] mesh level 3 built; 3 untrained models (122,254 parameters for C0)
[3/5] rollouts done: 2 steps for C0, C1, C2
[4/5] P1/P2 applied with validation-fitted parameters from example_outputs/post_params
[5/5] wrote smoke_outputs/smoke_metrics.csv and smoke_outputs/smoke_z500.png in 4 s
...
SMOKE TEST PASSED
```

`smoke_outputs/smoke_z500.png` shows Z500 at +12 h (truth, persistence, C1 with P0/P1/P2) and
each forecast's error against ERA5.

Trained checkpoints are not distributed, so the networks here are **untrained**. The output
layer is zero-initialized, so an untrained model predicts "no change": its forecast equals
persistence exactly. The script asserts this as a consistency check. The **reported results**
are in [`example_outputs/`](example_outputs/README.md) and [Results](#11-results). Options:
`--full-size` builds the real architecture (mesh level 5, 256 hidden, 6 layers), and
`--checkpoint results/checkpoints/C1/seed0/best.pt` scores a model you trained.

## 7. Data

| | |
|---|---|
| **Source** | [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) (Rasp et al., 2024): ERA5 reanalysis (Hersbach et al., 2020), ERA5 1990–2019 climatology, ECMWF IFS HRES forecasts, Keisler (2022) forecasts |
| **Access** | Public Google Cloud bucket `gs://weatherbench2/`, read **anonymously**: no account, key or token. Exact store paths are in `configs/base.yaml` and [`docs/DATA.md`](docs/DATA.md) |
| **Licence** | ERA5 / Copernicus licence: free to use and redistribute with attribution ("Contains modified Copernicus Climate Change Service information") |
| **Grid / variables** | 1.5° equiangular with poles (121 × 240); temperature, geopotential, specific humidity, u/v wind and vertical velocity at 13 pressure levels (50–1000 hPa) = 78 channels; 6-hourly |
| **Splits** | train 2010–2016 · validation 2017–2018 · buffer 2019 (unused) · **test 2020** (code refuses to read it unless `ALLOW_TEST=1`) |
| **Evaluation fields** | Z500 (gpm), T850 (K), Q700 (g/kg) |
| **In this repo** | `sample_data/`: 4 ERA5 states (2017-01-01) plus the training normalization statistics. See [`sample_data/README.md`](sample_data/README.md) |
| **Not in this repo** | Full ERA5/IFS copies, processed arrays, forecasts (about 150 GB in total) and checkpoints. All can be regenerated with the steps below |

The format of every intermediate file (raw Zarr, float16 memory maps, stats `.npz`, mesh `.pt`,
forecast Zarr with dims `(init_time, lead_hours, var, latitude, longitude)`) is documented in
[`docs/DATA.md`](docs/DATA.md#3-files-at-each-pipeline-stage).

## 8. Full workflow, step by step

Run every command **from the repository root**. Paths are relative and the scripts add the root
to `sys.path`. Each step reads the previous step's outputs.

| # | Step | Command | Main inputs → outputs | Approx. time |
|---|---|---|---|---|
| 1 | Inspect remote data (optional) | `python -m src.data.download --dry-run` | GCS metadata → console | 1 min |
| 2 | Download | `python -m src.data.download` | WeatherBench 2 → `data/raw/*.zarr` | hours (bandwidth) |
| 3 | Check data | `python scripts/check_data.py` | `data/raw/` → console + `results/figures/phase1_check.png` | minutes |
| 4 | Preprocess | `python -m src.data.preprocess` then `python scripts/check_phase2.py` | `data/raw/` → `data/stats/state_stats.npz`, `c2_mix.pt`, `data/processed/{split}_state.npy` | about 1 h |
| 5 | Build mesh | `python -m src.graph.build_mesh` | config → `data/graphs/mesh_L5.pt` | minutes |
| 6 | Dry run | `python -m src.train --config configs/c0.yaml --seed 0 --dry_run` | synthetic tensors → console | 1 min |
| 7 | Train | `python -m src.train --config configs/{c0,c1,c2}.yaml --seed 0 --stage all` | `data/processed/` → `results/checkpoints/{C0,C1,C2}/seed0/` | about 3.5 days each (H100) |
| 8 | Forecasts + baselines | `bash scripts/gen_forecasts.sh all cuda` | checkpoints → `results/forecasts/*.zarr` | hours |
| 9 | Fit P1/P2 (val), apply (test) | `bash scripts/run_phase6.sh` | val/test forecasts → `results/post_params/`, `*_P1.zarr`, `*_P2.zarr` | about 1 h |
| 10 | Evaluate | `bash scripts/run_phase7.sh` | forecasts → `results/metrics/*.csv`, `hypotheses.md`, figures 1–7 | about 1 h |
| 11 | Compare and ablate | `bash scripts/make_all_figures.sh` | metrics + forecasts → `results/figures/` | about 30 min |

Windows PowerShell equivalents: `.\scripts\gen_forecasts.ps1 -Split all -Device cuda`,
`.\scripts\run_phase6.ps1`, `.\scripts\run_phase7.ps1`, `.\scripts\make_all_figures.ps1`.
With `make`: `make data`, `make preprocess`, `make mesh`, `make train COND=c1`, `make forecast`,
`make post`, `make eval`, `make figs`.

<details>
<summary><b>Details and individual commands for steps 2, 7–11</b></summary>

**Download options:** `--dataset {all,era5,climatology,ifs_hres}`, `--years 2010 2011 …`,
`--start-year/--end-year`, `--start-date/--end-date`, `--combine-only` (merge already downloaded
yearly chunks). Downloads can be resumed.

**Training stages.** `--stage A` runs 40 epochs of single-step training: AdamW, lr 1e-3, linear
warmup + cosine decay, latitude-weighted MSE, bf16. `--stage B` fine-tunes with backpropagation
through 2/4/8-step forecasts at lr 1e-4 (pass `--resume .../best_stageA.pt`). `--stage all`
runs both. Other flags: `--epochs`, `--batch_size`, `--device {cuda,cpu}`, and `--max_steps` /
`--val_batches` (short smoke runs). Checkpoints: `best_stageA.pt` is chosen on validation
1-step Z500 RMSE, `best.pt` on validation 5-day Z500 RMSE (used for all results), and `last.pt`
is the latest epoch. Training curves go to `train_log.csv`.

**HPC (Slurm).** First set `#SBATCH --account=` and the `module load` / `source …/activate`
lines in `scripts/*.slurm` for your cluster:

```bash
bash scripts/run_stages_all.sh c0 0           # one condition and seed, logs to results/logs/
sbatch scripts/submit_array.slurm             # C0, C1, C2 in parallel (seed 0)
sbatch scripts/submit_forecasts.slurm
```

**Test-split guard.** The 2020 test split raises `PermissionError` unless `ALLOW_TEST=1`
(bash: `export ALLOW_TEST=1`; PowerShell: `$env:ALLOW_TEST="1"`). `src.evaluate` and
`scripts/run_ablations.py` set it themselves, because they only score finished forecasts.

**Individual commands:**

```bash
python -m src.baselines --split val --baseline all --output_dir results/forecasts
ALLOW_TEST=1 python -m src.baselines --split test --baseline all --output_dir results/forecasts
python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split val --device cuda
ALLOW_TEST=1 python -m src.forecast --checkpoint results/checkpoints/C0/seed0/best.pt --split test --device cuda

python scripts/fit_post.py --cond C0 --seed 0 --k-cutoff 16                   # validation only
ALLOW_TEST=1 python scripts/apply_post.py --cond C0 --seed 0 --split test      # frozen parameters

python -m src.evaluate --split test --seed 0 --k_c 16 --forecast_dir results/forecasts --output_dir results/metrics
python scripts/compare_keisler.py        # IFS HRES / digitized Keisler (2022) curves
python scripts/score_keisler_wb2.py      # Keisler 2020 forecasts scored with our own metrics
python scripts/run_ablations.py          # Stage A vs B, latitude bands, in-loop P1, k_c sweep
```

</details>

## 9. Key parameters

| Parameter | Value | Where |
|---|---|---|
| Grid, channels | 121 × 240, 78 | `configs/base.yaml` → `data.resolution`, `variables`, `pressure_levels` |
| Band-split cutoff `k_c` | 16 | `data.k_c` (also `--k_c` in `src.evaluate`, `--k-cutoff` in `fit_post.py`) |
| Band mask | `sharp` (boxcar); `smooth` = Butterworth | `data.mask_type` |
| C2 variant | `C2b` (orthogonal mixing); `C2a` = channel duplication | `data.c2_variant` |
| z-score clipping | ±10σ | `data.clip_zscore` |
| Model | hidden 256, 6 processor layers, mesh level 5 | `model.*` |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, grad clip 1.0, bf16 | `train.*` |
| Batch size / epochs (Stage A) | 2 / 40 | `train.batch_size`, `train.epochs` |
| Stage B curriculum | 2 → 4 → 8 steps, 2 epochs each, lr 1e-4 | `src/train.py::train_stage_b`, `train.lr_stage_b` |
| P1 search | σ ∈ {0.5, 1.0, 1.5, 2.0} grid cells × λ ∈ {0, 0.25, …, 2.0}, at most +2% RMSE on validation | `scripts/fit_post.py` (`--max-rmse-inflation 1.02`) |
| P2 | 5 latitude bands, SNR prior 10, gains in [0.5, 3.0] | `configs/post/p2.yaml`, `src/dsp/wiener.py` |
| Bootstrap | 1,000 resamples, 7-day blocks, 95% CI | `configs/eval.yaml` |
| Seed | 0 | `--seed` |

Condition configs (`c0/c1/c2.yaml`) and ablation configs inherit from `base.yaml` through a
`base_config:` key and override only what differs. See `configs/ablations/README.md`.

## 10. Outputs

| Location | Content |
|---|---|
| `results/checkpoints/<C>/seed0/` | `best_stageA.pt`, `best.pt`, `last.pt`, `train_log.csv` |
| `results/forecasts/` | Forecast Zarr stores for every C × P combination and the baselines (val and test) |
| `results/post_params/` | Fitted P1 (`.json`) and P2 (`.npz`) parameters |
| `results/metrics/` | `metrics_long.csv` (all metrics), `headline_metrics.csv`, `delta_metrics.csv`, `hypotheses.md`, comparison and ablation tables |
| `results/figures/` | Figures 1–7, comparison and ablation figures, diagnostic checks |
| `results/logs/` | Training and Slurm logs |

A copy of the final metrics, figures, P1/P2 parameters and training curves is committed in
[`example_outputs/`](example_outputs/README.md), with SHA-256 checksums for comparing a re-run.

## 11. Results

Test year 2020, seed 0, latitude-weighted RMSE (lower is better; full table with 95% bootstrap
CIs in `example_outputs/metrics/headline_metrics.csv`):

| Model | Z500 3 d [gpm] | Z500 5 d [gpm] | T850 3 d [K] | T850 5 d [K] | Q700 3 d [g/kg] | Q700 5 d [g/kg] |
|---|---|---|---|---|---|---|
| Persistence | 97.09 | 106.86 | 4.31 | 4.58 | 2.07 | 2.15 |
| Climatology | 83.34 | 83.37 | 3.43 | 3.43 | 1.60 | 1.60 |
| C0 + P0 (baseline GNN) | 31.96 | 55.09 | 1.80 | 2.69 | 1.23 | 1.64 |
| C0 + P2 | 31.20 | **52.40** | 1.75 | 2.53 | 1.20 | 1.53 |
| C1 + P0 (band split) | 31.89 | 55.95 | 1.75 | 2.60 | 1.15 | 1.46 |
| C1 + P2 | 31.48 | 53.91 | **1.72** | **2.48** | **1.13** | **1.39** |
| C2 + P0 (capacity control) | 33.90 | 56.23 | 1.80 | 2.65 | 1.17 | 1.48 |
| C2 + P2 | 33.57 | 54.85 | 1.77 | 2.52 | 1.14 | 1.40 |

Pre-registered hypothesis verdicts (`example_outputs/metrics/hypotheses.md`):

- **H1, not supported.** C1 matches C0's RMSE (within 2%), but its mid-latitude high-k
  retention does not exceed both C0 and C2. "Retention" is the ratio of forecast to ERA5 power
  at k > k_c; 1 means a perfect match, and persistence scores 1 by construction.
- **H2, supported.** P2 moves the spectrum closer to ERA5 than P1, and it also *lowers* RMSE at
  every lead, for every variable and condition. P1 never helps: validation selects λ = 0
  (no sharpening) for Z500, and it slightly raises T850/Q700 RMSE. No Gibbs ringing was
  detected for either filter.
- **RQ3, interfering.** Combining C1 and P2 gives less than the sum of their separate effects.

| RMSE vs lead time (Fig. 1) | C × P heat maps at +72 h (Fig. 4) |
|---|---|
| ![RMSE vs lead](example_outputs/figures/fig1_rmse_vs_lead.png) | ![3x3 heat maps](example_outputs/figures/fig4_heatmaps_3x3.png) |

More figures (spectra, cyclone case study, Pareto front, ringing, Keisler/IFS comparison,
ablations) are in [`example_outputs/figures/`](example_outputs/README.md#figures-figures).

## 12. Known limitations and special considerations

- **Single seed.** Only seed 0 was trained (the plan targeted 3 seeds), so differences between
  conditions do not include seed-to-seed variance. The bootstrap CIs cover sampling over
  forecast start times only.
- **Resolution and training length.** 1.5° and 7 training years, versus 1° and 40 years in
  Keisler (2022). Absolute RMSE values are not directly comparable with published models.
  The Keisler comparison is therefore made relative to the internal C0 + P0 baseline, plus
  `score_keisler_wb2.py`.
- **Checkpoints are not distributed.** Reproducing the numbers above needs retraining
  (about 3.5 GPU-days per condition on an H100).
- **Stale narrative summaries.** The Markdown summaries written by `scripts/compare_keisler.py`
  and `scripts/run_ablations.py` (`comparison_summary.md`, `ablations_summary.md`) contain prose
  and some numbers hardcoded from an early 2.8125° prototype. Use the computed CSVs instead.
  `docs/planning/` also describes that prototype; see its deviations table.
- **Ablations re-score existing forecasts.** The k_c sensitivity ablation re-evaluates the
  k_c = 16 C1 model at different evaluation cutoffs. The `configs/ablations/abl1_kc*.yaml`
  retraining configs were not trained, and training them overwrites `results/checkpoints/C1/`
  (see `configs/ablations/README.md`).
- **Run from the repository root**, otherwise relative paths (`configs/`, `data/`, `results/`)
  do not resolve.
- **Test-split guard:** set `ALLOW_TEST=1` only for the final test steps (8–10).
- **Slurm scripts** contain a placeholder account (`def-yourpi`) and cluster-specific
  `module load` lines. Edit them before use.
- **cartopy** (used only by a few plotting scripts) can be hard to pip-install on Windows; use
  `environment.yml`. The smoke test and the tests do not need it.
- **Windows + gcsfs:** Python can hang on exit after reading from Google Cloud. The download
  scripts that are affected call `os._exit(0)` once all files are written.
- **Disk:** the full pipeline needs at least 150 GB. The training split alone is a 46 GB
  memory-mapped array.

## 13. Author, acknowledgments and citation

**Author:** Shalender Bhandari, Department of Applied Computer Science, University of Winnipeg.

**Acknowledgments**

- Digital Image Processing course, University of Winnipeg, for the project framework and feedback.
- **WeatherBench 2** (Google Research) for the analysis-ready ERA5, climatology, IFS HRES and
  Keisler forecast stores.
- **ECMWF / Copernicus Climate Change Service** for ERA5. *Contains modified Copernicus Climate
  Change Service information [2026].*
- **Keisler (2022)** and **GraphCast (Lam et al., 2023)**, whose architectures this model follows.
- Training used GPU resources on a Slurm cluster (Alliance Canada).

**References**

- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *QJRMS*, 146(730), 1999–2049. https://doi.org/10.1002/qj.3803
- Rasp, S., et al. (2024). WeatherBench 2: A benchmark for the next generation of data-driven global weather models. *JAMES*, 16(6). https://doi.org/10.1029/2023MS004019
- Keisler, R. (2022). Forecasting Global Weather with Graph Neural Networks. arXiv:2202.07575.
- Lam, R., et al. (2023). Learning skillful medium-range global weather forecasting. *Science*, 382(6677), 1416–1421.

**License:** code under the [MIT License](LICENSE). Data keep their original licences (see
[Data](#7-data)).

**Citation:** see [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).
