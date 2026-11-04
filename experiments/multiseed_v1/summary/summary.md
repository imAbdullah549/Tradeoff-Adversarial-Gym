# Multi-seed summary

Results folder: `multiseed_v1`. Mean ± SD over seeds; BA and accuracies in %. Robust = per-image worst case over all evaluation attacks.

## compact_cnn

| Arm | n | Accepted sessions | Accepted optimizer steps | Clean test BA | Robust test BA (mean) | Worst-class robust acc. at 2/255 | Normal robust acc. at 2/255 | Pneumonia robust acc. at 2/255 | Run time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| apgd80 | 5 | 1.00 ± 0.00 | 20.00 ± 0.00 | 86.54 ± 1.17 | 42.40 ± 2.41 | 14.96 ± 6.35 | 14.96 ± 6.35 | 48.15 ± 6.76 | 4.36 ± 0.44 |
| apgd80_guard | 5 | 3.20 ± 1.10 | 37.00 ± 10.95 | 85.62 ± 1.48 | 44.30 ± 2.60 | 16.67 ± 6.33 | 16.67 ± 6.33 | 56.51 ± 5.69 | 12.99 ± 2.94 |
| classaware | 5 | 1.00 ± 0.00 | 20.00 ± 0.00 | 86.21 ± 1.17 | 42.37 ± 2.45 | 14.02 ± 6.05 | 14.02 ± 6.05 | 49.28 ± 6.89 | 4.09 ± 0.73 |
| classaware_guard | 5 | 3.20 ± 1.10 | 37.00 ± 10.95 | 85.41 ± 1.47 | 44.35 ± 2.65 | 16.50 ± 5.96 | 16.50 ± 5.96 | 57.44 ± 6.60 | 11.97 ± 3.17 |
| classaware_guard_clean | 5 | 5.00 ± 0.00 | 200.00 ± 0.00 | 84.05 ± 0.98 | 34.57 ± 2.28 | 4.10 ± 2.92 | 4.10 ± 2.92 | 26.67 ± 9.27 | 7.85 ± 0.88 |
| classaware_small | 5 | 4.80 ± 0.45 | 48.00 ± 4.47 | 83.56 ± 0.81 | 43.90 ± 2.70 | 14.10 ± 5.85 | 14.10 ± 5.85 | 59.13 ± 7.44 | 11.40 ± 0.88 |
| original_gym | 5 | 1.00 ± 0.00 | 20.00 ± 0.00 | 86.44 ± 1.18 | 42.32 ± 2.27 | 14.53 ± 5.79 | 14.53 ± 5.79 | 48.56 ± 7.27 | 2.76 ± 0.94 |
| baseline_D0 | 5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 83.89 ± 2.29 | 33.25 ± 3.01 | 3.08 ± 3.55 | 3.08 ± 3.55 | 21.74 ± 11.02 | – |

## resnet18

| Arm | n | Accepted sessions | Accepted optimizer steps | Clean test BA | Robust test BA (mean) | Worst-class robust acc. at 2/255 | Normal robust acc. at 2/255 | Pneumonia robust acc. at 2/255 | Run time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| apgd80 | 5 | 0.60 ± 0.55 | 12.00 ± 10.95 | 85.89 ± 2.60 | 43.96 ± 10.19 | 18.21 ± 15.94 | 18.21 ± 15.94 | 47.28 ± 32.85 | 8.03 ± 2.03 |
| apgd80_guard | 5 | 4.20 ± 1.10 | 45.00 ± 7.07 | 82.32 ± 1.22 | 57.77 ± 2.11 | 27.78 ± 2.20 | 27.78 ± 2.20 | 87.74 ± 2.02 | 39.98 ± 7.37 |
| classaware | 5 | 0.60 ± 0.55 | 12.00 ± 10.95 | 85.99 ± 2.66 | 43.85 ± 10.10 | 18.12 ± 15.87 | 18.12 ± 15.87 | 46.72 ± 32.35 | 10.32 ± 2.66 |
| classaware_guard | 5 | 4.40 ± 0.89 | 45.00 ± 6.12 | 82.32 ± 2.01 | 57.61 ± 1.25 | 28.03 ± 2.43 | 28.03 ± 2.43 | 87.54 ± 1.59 | 45.85 ± 5.82 |
| classaware_guard_clean | 5 | 5.00 ± 0.00 | 200.00 ± 0.00 | 84.20 ± 2.45 | 33.28 ± 2.35 | 1.76 ± 1.26 | 2.82 ± 3.16 | 12.97 ± 11.40 | 13.95 ± 3.05 |
| classaware_small | 5 | 4.00 ± 0.71 | 40.00 ± 7.07 | 83.32 ± 1.30 | 55.44 ± 1.25 | 26.41 ± 1.77 | 26.41 ± 1.77 | 85.23 ± 2.18 | 23.41 ± 2.93 |
| original_gym | 5 | 0.40 ± 0.55 | 8.00 ± 10.95 | 84.82 ± 3.13 | 40.22 ± 10.40 | 13.25 ± 16.13 | 13.25 ± 16.13 | 34.31 ± 33.16 | 7.36 ± 1.00 |
| baseline_D0 | 5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 83.60 ± 2.78 | 32.22 ± 2.91 | 1.76 ± 1.06 | 2.82 ± 3.09 | 7.33 ± 9.01 | – |

## Paired comparisons (robust test BA and clean test BA)

| Model | Comparison | Arm − versus | Metric | Mean diff (pp) | 95% bootstrap | Seeds higher / equal / lower |
|---|---|---|---|---:|---|---|
| compact_cnn | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | clean_test_BA | +0.10 | [+0.04, +0.16] | 4 / 1 / 0 |
| compact_cnn | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | robust_test_BA | +0.08 | [-0.04, +0.23] | 3 / 0 / 2 |
| compact_cnn | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | worst_class_robust_2 | +0.43 | [+0.00, +1.28] | 1 / 4 / 0 |
| resnet18 | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | clean_test_BA | +1.07 | [-0.22, +3.17] | 2 / 2 / 1 |
| resnet18 | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | robust_test_BA | +3.74 | [-0.13, +11.28] | 2 / 2 / 1 |
| resnet18 | PGD -> APGD-CE attacks (plain 80% controller) | apgd80 − original_gym | worst_class_robust_2 | +4.96 | [-0.60, +15.56] | 1 / 2 / 2 |
| compact_cnn | class-aware controller rule | classaware − apgd80 | clean_test_BA | -0.33 | [-0.74, +0.00] | 0 / 3 / 2 |
| compact_cnn | class-aware controller rule | classaware − apgd80 | robust_test_BA | -0.03 | [-0.11, +0.04] | 1 / 2 / 2 |
| compact_cnn | class-aware controller rule | classaware − apgd80 | worst_class_robust_2 | -0.94 | [-1.62, -0.26] | 0 / 2 / 3 |
| resnet18 | class-aware controller rule | classaware − apgd80 | clean_test_BA | +0.10 | [+0.00, +0.31] | 1 / 4 / 0 |
| resnet18 | class-aware controller rule | classaware − apgd80 | robust_test_BA | -0.11 | [-0.32, +0.00] | 0 / 4 / 1 |
| resnet18 | class-aware controller rule | classaware − apgd80 | worst_class_robust_2 | -0.09 | [-0.26, +0.00] | 0 / 4 / 1 |
| compact_cnn | extra cautious retries | classaware_guard − classaware | clean_test_BA | -0.79 | [-1.44, -0.21] | 1 / 0 / 4 |
| compact_cnn | extra cautious retries | classaware_guard − classaware | robust_test_BA | +1.99 | [+1.06, +2.91] | 5 / 0 / 0 |
| compact_cnn | extra cautious retries | classaware_guard − classaware | worst_class_robust_2 | +2.48 | [+0.43, +4.53] | 3 / 2 / 0 |
| resnet18 | extra cautious retries | classaware_guard − classaware | clean_test_BA | -3.68 | [-6.32, -1.03] | 1 / 0 / 4 |
| resnet18 | extra cautious retries | classaware_guard − classaware | robust_test_BA | +13.76 | [+6.30, +21.54] | 5 / 0 / 0 |
| resnet18 | extra cautious retries | classaware_guard − classaware | worst_class_robust_2 | +9.91 | [-2.22, +22.91] | 3 / 1 / 1 |
| compact_cnn | retries vs fixed small steps | classaware_guard − classaware_small | clean_test_BA | +1.85 | [+0.84, +2.68] | 4 / 1 / 0 |
| compact_cnn | retries vs fixed small steps | classaware_guard − classaware_small | robust_test_BA | +0.46 | [-0.76, +1.67] | 3 / 0 / 2 |
| compact_cnn | retries vs fixed small steps | classaware_guard − classaware_small | worst_class_robust_2 | +2.39 | [+0.94, +3.68] | 4 / 1 / 0 |
| resnet18 | retries vs fixed small steps | classaware_guard − classaware_small | clean_test_BA | -1.00 | [-1.70, -0.34] | 1 / 0 / 4 |
| resnet18 | retries vs fixed small steps | classaware_guard − classaware_small | robust_test_BA | +2.17 | [+1.54, +2.74] | 5 / 0 / 0 |
| resnet18 | retries vs fixed small steps | classaware_guard − classaware_small | worst_class_robust_2 | +1.62 | [+0.51, +3.16] | 4 / 1 / 0 |
| compact_cnn | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | clean_test_BA | +1.36 | [-0.31, +3.30] | 3 / 0 / 2 |
| compact_cnn | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | robust_test_BA | +9.78 | [+8.89, +11.03] | 5 / 0 / 0 |
| compact_cnn | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | worst_class_robust_2 | +12.39 | [+9.83, +14.96] | 5 / 0 / 0 |
| resnet18 | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | clean_test_BA | -1.88 | [-4.75, +0.54] | 1 / 0 / 4 |
| resnet18 | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | robust_test_BA | +24.33 | [+23.38, +25.23] | 5 / 0 / 0 |
| resnet18 | adversarial vs clean feedback (same steps) | classaware_guard − classaware_guard_clean | worst_class_robust_2 | +26.27 | [+24.91, +27.69] | 5 / 0 / 0 |
| compact_cnn | extra retries with the plain controller | apgd80_guard − apgd80 | clean_test_BA | -0.91 | [-1.66, -0.29] | 0 / 0 / 5 |
| compact_cnn | extra retries with the plain controller | apgd80_guard − apgd80 | robust_test_BA | +1.90 | [+0.99, +2.81] | 5 / 0 / 0 |
| compact_cnn | extra retries with the plain controller | apgd80_guard − apgd80 | worst_class_robust_2 | +1.71 | [-0.17, +3.59] | 3 / 1 / 1 |
| resnet18 | extra retries with the plain controller | apgd80_guard − apgd80 | clean_test_BA | -3.57 | [-5.76, -1.30] | 0 / 0 / 5 |
| resnet18 | extra retries with the plain controller | apgd80_guard − apgd80 | robust_test_BA | +13.81 | [+5.99, +21.63] | 5 / 0 / 0 |
| resnet18 | extra retries with the plain controller | apgd80_guard − apgd80 | worst_class_robust_2 | +9.57 | [-2.48, +22.39] | 3 / 0 / 2 |
| compact_cnn | class-aware rule with retries | classaware_guard − apgd80_guard | clean_test_BA | -0.21 | [-0.38, -0.04] | 0 / 2 / 3 |
| compact_cnn | class-aware rule with retries | classaware_guard − apgd80_guard | robust_test_BA | +0.05 | [-0.01, +0.17] | 2 / 1 / 2 |
| compact_cnn | class-aware rule with retries | classaware_guard − apgd80_guard | worst_class_robust_2 | -0.17 | [-0.51, +0.17] | 1 / 2 / 2 |
| resnet18 | class-aware rule with retries | classaware_guard − apgd80_guard | clean_test_BA | +0.00 | [-0.57, +0.69] | 2 / 0 / 3 |
| resnet18 | class-aware rule with retries | classaware_guard − apgd80_guard | robust_test_BA | -0.16 | [-0.99, +0.47] | 3 / 0 / 2 |
| resnet18 | class-aware rule with retries | classaware_guard − apgd80_guard | worst_class_robust_2 | +0.26 | [-0.26, +0.77] | 3 / 0 / 2 |
| compact_cnn | fixed small steps | classaware_small − classaware | clean_test_BA | -2.64 | [-3.42, -1.86] | 0 / 0 / 5 |
| compact_cnn | fixed small steps | classaware_small − classaware | robust_test_BA | +1.53 | [+0.81, +2.13] | 5 / 0 / 0 |
| compact_cnn | fixed small steps | classaware_small − classaware | worst_class_robust_2 | +0.09 | [-0.85, +1.03] | 2 / 1 / 2 |
| resnet18 | fixed small steps | classaware_small − classaware | clean_test_BA | -2.68 | [-4.69, -0.62] | 2 / 0 / 3 |
| resnet18 | fixed small steps | classaware_small − classaware | robust_test_BA | +11.59 | [+4.23, +19.11] | 5 / 0 / 0 |
| resnet18 | fixed small steps | classaware_small − classaware | worst_class_robust_2 | +8.29 | [-4.10, +20.77] | 2 / 1 / 2 |
| compact_cnn | Gym training vs untrained D0 | apgd80 − baseline_D0 | clean_test_BA | +2.65 | [+0.51, +4.56] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | apgd80 − baseline_D0 | robust_test_BA | +9.15 | [+8.51, +9.87] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | apgd80 − baseline_D0 | worst_class_robust_2 | +11.88 | [+9.06, +15.21] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | apgd80 − baseline_D0 | clean_test_BA | +2.29 | [+0.05, +4.62] | 3 / 2 / 0 |
| resnet18 | Gym training vs untrained D0 | apgd80 − baseline_D0 | robust_test_BA | +11.74 | [+3.76, +19.72] | 3 / 2 / 0 |
| resnet18 | Gym training vs untrained D0 | apgd80 − baseline_D0 | worst_class_robust_2 | +16.44 | [+4.96, +27.93] | 3 / 2 / 0 |
| compact_cnn | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | clean_test_BA | +1.74 | [-0.91, +4.08] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | robust_test_BA | +11.05 | [+9.88, +12.12] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | worst_class_robust_2 | +13.59 | [+11.03, +16.15] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | clean_test_BA | -1.28 | [-4.06, +0.52] | 2 / 0 / 3 |
| resnet18 | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | robust_test_BA | +25.55 | [+24.48, +26.99] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | apgd80_guard − baseline_D0 | worst_class_robust_2 | +26.02 | [+24.82, +27.78] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware − baseline_D0 | clean_test_BA | +2.32 | [-0.01, +4.30] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | classaware − baseline_D0 | robust_test_BA | +9.12 | [+8.53, +9.84] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware − baseline_D0 | worst_class_robust_2 | +10.94 | [+8.38, +14.02] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware − baseline_D0 | clean_test_BA | +2.39 | [+0.05, +4.74] | 3 / 2 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware − baseline_D0 | robust_test_BA | +11.63 | [+3.65, +19.61] | 3 / 2 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware − baseline_D0 | worst_class_robust_2 | +16.36 | [+4.96, +27.76] | 3 / 2 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard − baseline_D0 | clean_test_BA | +1.52 | [-1.12, +3.99] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard − baseline_D0 | robust_test_BA | +11.10 | [+10.09, +12.11] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard − baseline_D0 | worst_class_robust_2 | +13.42 | [+11.11, +15.73] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware_guard − baseline_D0 | clean_test_BA | -1.28 | [-4.43, +0.56] | 3 / 0 / 2 |
| resnet18 | Gym training vs untrained D0 | classaware_guard − baseline_D0 | robust_test_BA | +25.39 | [+23.95, +26.98] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware_guard − baseline_D0 | worst_class_robust_2 | +26.27 | [+24.91, +28.21] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | clean_test_BA | +0.16 | [-1.49, +1.73] | 3 / 0 / 2 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | robust_test_BA | +1.32 | [+0.46, +2.18] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | worst_class_robust_2 | +1.03 | [+0.09, +1.97] | 3 / 1 / 1 |
| resnet18 | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | clean_test_BA | +0.60 | [-0.78, +2.31] | 2 / 1 / 2 |
| resnet18 | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | robust_test_BA | +1.06 | [+0.32, +2.01] | 4 / 1 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware_guard_clean − baseline_D0 | worst_class_robust_2 | +0.00 | [-1.28, +1.28] | 1 / 3 / 1 |
| compact_cnn | Gym training vs untrained D0 | classaware_small − baseline_D0 | clean_test_BA | -0.32 | [-2.03, +1.40] | 2 / 0 / 3 |
| compact_cnn | Gym training vs untrained D0 | classaware_small − baseline_D0 | robust_test_BA | +10.65 | [+9.51, +11.78] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | classaware_small − baseline_D0 | worst_class_robust_2 | +11.03 | [+8.55, +13.76] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware_small − baseline_D0 | clean_test_BA | -0.28 | [-2.76, +1.40] | 4 / 0 / 1 |
| resnet18 | Gym training vs untrained D0 | classaware_small − baseline_D0 | robust_test_BA | +23.22 | [+21.75, +24.98] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | classaware_small − baseline_D0 | worst_class_robust_2 | +24.65 | [+23.15, +26.41] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | original_gym − baseline_D0 | clean_test_BA | +2.55 | [+0.46, +4.44] | 4 / 0 / 1 |
| compact_cnn | Gym training vs untrained D0 | original_gym − baseline_D0 | robust_test_BA | +9.07 | [+8.36, +9.78] | 5 / 0 / 0 |
| compact_cnn | Gym training vs untrained D0 | original_gym − baseline_D0 | worst_class_robust_2 | +11.45 | [+9.06, +13.93] | 5 / 0 / 0 |
| resnet18 | Gym training vs untrained D0 | original_gym − baseline_D0 | clean_test_BA | +1.22 | [+0.00, +3.34] | 2 / 3 / 0 |
| resnet18 | Gym training vs untrained D0 | original_gym − baseline_D0 | robust_test_BA | +8.00 | [+0.00, +16.06] | 2 / 3 / 0 |
| resnet18 | Gym training vs untrained D0 | original_gym − baseline_D0 | worst_class_robust_2 | +11.49 | [+0.00, +24.38] | 2 / 3 / 0 |
