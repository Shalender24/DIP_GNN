# Phase 7 Pre-Registered Hypothesis Testing Report

Generated automatically from test set evaluation on 2020 ERA5 data.

## H1: NOT SUPPORTED

- Lead 72h Z500 High-k Retention: C1=1.7124, C0=8.1148, C2=6.3198 (C1 > C0, C2: False)
- Lead 72h Z500 RMSE: C1=31.89 gpm, C0=31.96 gpm (Diff: -0.23%, <= +2%: True)
- Lead 120h Z500 High-k Retention: C1=1.6695, C0=9.0749, C2=6.8545 (C1 > C0, C2: False)
- Lead 120h Z500 RMSE: C1=55.95 gpm, C0=55.09 gpm (Diff: +1.56%, <= +2%: True)

## H2: SUPPORTED

- Lead 72h Retention Distance |1 - S_ratio|: P2=1.0488 (ret=2.0488), P1=7.1148 (ret=8.1148) (P2 closer: True)
- Lead 72h RMSE: P0=31.96, P1=31.96, P2=31.20 gpm (P2 <= P1 penalty: True)
- Ringing Fraction at 72h: P1=0.0000%, P2=0.0000% (P1 ringing >= P2: True)

## RQ3: INTERFERING (Sub-maximal)

- Retention Gain d(C1, P0): -6.4024
- Retention Gain d(C0, P2): -6.0660
- Combined Gain d(C1, P2): -7.6729 vs Additive Sum: -12.4684 (Ratio: 0.62)
- Verdict: INTERFERING (Sub-maximal)

