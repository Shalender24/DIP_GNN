# Ablation configurations

Each file inherits from `configs/c1.yaml` through `base_config` and overrides a few keys
(merge logic: `src/common/config.py::load_config`).

| File | Overrides | Purpose |
|---|---|---|
| `abl1_kc18.yaml`, `abl1_kc28.yaml`, `abl1_kc45.yaml` | `data.k_c` = 18 / 28 / 45 | Optional: **retrain** C1 with a different band-split cutoff |
| `abl2_stageA.yaml` | none (notes only) | Stage A (1-step) vs Stage B (BPTT) checkpoints |
| `abl3_inloop.yaml` | `postprocessing.mode: in_loop_recursive`, `p1_alpha` | Unsharp masking applied inside the rollout vs post hoc |
| `abl4_zonal.yaml` | `eval.bands` | Error split by latitude band (tropics / mid-latitudes / polar) |

**What the reported results use.** The ablation numbers in `example_outputs/metrics/ablations_*`
come from `python scripts/run_ablations.py`. That script re-scores the **existing** seed-0
forecasts and does not retrain anything:

- Ablation 1 re-evaluates high-k retention of the k_c = 16 C1 model at evaluation cutoffs
  k_c ∈ {6, 8, 10, 16}.
- Ablations 2–4 use the Stage A checkpoints, an in-loop P1 rollout, and latitude bands.

The `abl1_kc*` retraining configs are included for anyone with enough GPU time to test training
sensitivity to k_c. They were **not** trained for this project. Train one with:

```bash
python -m src.train --config configs/ablations/abl1_kc28.yaml --seed 0 --stage all
```

> **Warning:** `src/train.py` writes checkpoints to `results/checkpoints/<condition>/seed<seed>/`
> and does not use `ablation_id`. A k_c retrain therefore **overwrites** the main C1 checkpoints.
> Back up `results/checkpoints/C1/` first, or use a different `--seed`.
