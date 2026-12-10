# Example outputs (final seed-0 results)

These are the **actual outputs** of the full pipeline: test year 2020, seed 0, all nine C × P
combinations. They let you check results, and compare them with your own re-run, without the
~100 GB of data, checkpoints and forecast stores. Everything here is small (about 10 MB).

To check your re-run against these files, compare the CSVs, or run
`sha256sum -c example_outputs/SHA256SUMS` on a fresh copy.

## Metrics: `metrics/`

| File | Content | Produced by |
|---|---|---|
| `metrics_long.csv` | Every combo × variable × lead: lat-weighted RMSE, ACC (with 95% bootstrap CIs), bias, high-k retention, ringing, SSIM, gradient correlation, Q clipping | `python -m src.evaluate` |
| `headline_metrics.csv` | The same metrics at the headline leads 24 / 72 / 120 h | `python -m src.evaluate` |
| `delta_metrics.csv` | Change of every combo relative to C0_P0: RMSE (%), ACC and retention | `python -m src.evaluate` |
| `hypotheses.md` | Verdicts for the pre-registered hypotheses H1, H2 and RQ3 | `python -m src.evaluate` |
| `comparison_table.csv`, `verdicts.csv`, `keisler_approx.csv` | Comparison with IFS HRES, persistence, climatology and digitized Keisler (2022) curves | `python scripts/compare_keisler.py` |
| `keisler_wb2.csv` | Keisler 2020 forecasts scored with our own metric code on matching start times | `python scripts/score_keisler_wb2.py` |
| `ablations_long.csv` | Ablations: Stage A vs B, latitude bands, in-loop vs post-hoc P1, k_c sensitivity | `python scripts/run_ablations.py` |

The scripts also write narrative summaries (`comparison_summary.md`, `ablations_summary.md`).
They are **not included** here, because parts of their text are hardcoded from the early
2.8125° prototype and do not match the final results. The CSVs above are computed from the
forecasts and are authoritative.

Units: Z500 in gpm, T850 in K, Q700 in g/kg. `combo` is `C{0,1,2}_P{0,1,2}`.

## Figures: `figures/`

| File | Shows | Produced by |
|---|---|---|
| `fig1_rmse_vs_lead.png`, `fig2_acc_vs_lead.png` | RMSE / ACC against lead time for all combos and baselines | `scripts/plot_phase7_figures.py` |
| `fig3_spectra_ratios.png` | Mid-latitude zonal power-spectrum ratio (forecast / truth) | same |
| `fig4_heatmaps_3x3.png` | 3 × 3 (C × P) heat maps at +72 h: Z500 RMSE change vs C0_P0 and high-k retention | same |
| `fig5_case_study_cyclone.png` | Case study: one mid-latitude cyclone, truth vs each combo | same |
| `fig6_pareto_front.png` | RMSE vs spectral-retention trade-off | same |
| `fig7_ringing_bar_plot.png` | Gibbs-ringing fraction by post-processor | same |
| `phase8_keisler_comparison.png`, `phase8_normalized_skill.png` | Comparison with Keisler (2022) and IFS HRES | `scripts/compare_keisler.py` |
| `ablation_*.png` | Ablation results | `scripts/run_ablations.py` |
| `phase6_post_check_c1_test.png` | P1 / P2 visual check on a C1 forecast | `scripts/plot_post_check.py` |
| `forecast_spot_check_test.png` | Forecast vs truth spot check | `scripts/plot_forecast_check.py` |

## Fitted post-processing parameters: `post_params/`

`p1_c{0,1,2}_seed0.json` holds the unsharp-mask (σ, λ) chosen per variable and lead, and
`p2_c{0,1,2}_seed0.npz` holds the Wiener gains per latitude band, wavenumber and lead. Both were
fitted on the **validation** split by `scripts/fit_post.py` and then applied frozen to test.
`scripts/smoke_test.py` reuses them.

## Training curves: `training/`

`C{0,1,2}_seed0_train_log.csv`: one row per epoch (Stage A, then Stage B), with train/val loss,
1-step and 5-day validation RMSE for Z500/T850/Q700, high-k retention and learning rate.
Written by `python -m src.train` as `results/checkpoints/<C>/seed0/train_log.csv`.
