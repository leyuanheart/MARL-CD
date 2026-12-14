# Master Cross-Paradigm Summary: MARL-CD vs RL Baselines vs Foundation Models (CDFM & TabCausal)

| Benchmark | Paradigm | Method | Seeds | SHD ↓ (Med) | FDR ↓ | TPR ↑ | F1 ↑ | AUROC ↑ | Valid DAG ↑ | Time (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| exp4_sachs | Foundation (Zero-shot) | CDFM | 1 | 17.00 ± 0.00 (17.0) | 0.615 | 0.294 | 0.333 | 0.593 | 0% | 4.99 |
| exp4_sachs | Foundation + Prune | CDFM+Prune | 1 | 17.00 ± 0.00 (17.0) | 0.615 | 0.294 | 0.333 | - | 0% | 4.99 |
| exp4_sachs | Foundation (Zero-shot) | TabCausal | 1 | 14.00 ± 0.00 (14.0) | 0.500 | 0.235 | 0.320 | 0.618 | 100% | 0.28 |
| exp4_sachs | Foundation + Prune | TabCausal+Prune | 1 | 14.00 ± 0.00 (14.0) | 0.500 | 0.235 | 0.320 | - | 100% | 0.28 |
| exp4_sachs | Score-based RL | MARL-CD | 50 | 12.38 ± 0.94 (12.0) | 0.326 | 0.367 | 0.475 | - | 100% | 96.65 |
| exp4_sachs | Score-based RL | CORL-2 | 50 | 12.28 ± 0.90 (12.0) | 0.333 | 0.388 | 0.491 | - | 100% | 277.11 |
| exp4_sachs | Score-based RL | RL-BIC2 | 50 | 13.48 ± 1.24 (13.0) | 0.390 | 0.281 | 0.379 | - | - | 1166.58 |
| exp3_gp | Foundation (Zero-shot) | CDFM | 50 | 11.74 ± 4.11 (11.0) | 0.222 | 0.921 | 0.841 | 0.914 | 8% | 0.37 |
| exp3_gp | Foundation + Prune | CDFM+Prune | 50 | 24.60 ± 3.84 (24.0) | 0.176 | 0.465 | 0.592 | - | 10% | 0.37 |
| exp3_gp | Foundation (Zero-shot) | TabCausal | 50 | 17.18 ± 5.63 (17.0) | 0.107 | 0.611 | 0.717 | 0.907 | 84% | 0.06 |
| exp3_gp | Foundation + Prune | TabCausal+Prune | 50 | 23.76 ± 3.15 (23.0) | 0.052 | 0.413 | 0.572 | - | 92% | 0.06 |
| exp3_gp | Score-based RL | MARL-CD | 50 | 22.38 ± 2.95 (23.0) | 0.049 | 0.451 | 0.609 | - | 100% | 407.96 |
| exp3_gp | Score-based RL | CORL-2 | 50 | 21.68 ± 3.03 (22.0) | 0.061 | 0.471 | 0.625 | - | 100% | 241.32 |
| exp3_gp | Score-based RL | RL-BIC2 | 50 | 21.78 ± 3.06 (21.0) | 0.061 | 0.469 | 0.623 | - | - | 1173.17 |
| exp2_quad | Foundation (Zero-shot) | CDFM | 50 | 15.30 ± 4.96 (14.0) | 0.426 | 0.773 | 0.650 | 0.883 | 8% | 1.23 |
| exp2_quad | Foundation + Prune | CDFM+Prune | 50 | 6.46 ± 3.40 (6.0) | 0.087 | 0.748 | 0.819 | - | 64% | 1.23 |
| exp2_quad | Foundation (Zero-shot) | TabCausal | 50 | 8.18 ± 4.15 (8.0) | 0.236 | 0.740 | 0.747 | 0.906 | 54% | 0.14 |
| exp2_quad | Foundation + Prune | TabCausal+Prune | 50 | 6.18 ± 3.45 (5.5) | 0.056 | 0.721 | 0.811 | - | 98% | 0.14 |
| exp2_quad | Score-based RL | MARL-CD | 50 | 0.40 ± 0.80 (0.0) | 0.017 | 0.986 | 0.985 | - | 100% | 114.96 |
| exp2_quad | Score-based RL | CORL-2 | 50 | 0.40 ± 0.80 (0.0) | 0.017 | 0.986 | 0.985 | - | 100% | 184.46 |
| exp2_quad | Score-based RL | RL-BIC2 | 50 | 0.66 ± 1.27 (0.0) | 0.023 | 0.979 | 0.978 | - | - | 326.62 |
| exp1_12_eq_gauss | Foundation (Zero-shot) | CDFM | 50 | 37.60 ± 9.03 (39.0) | 0.583 | 0.797 | 0.543 | 0.773 | 2% | 3.83 |
| exp1_12_eq_gauss | Foundation + Prune | CDFM+Prune | 50 | 22.64 ± 7.35 (22.5) | 0.371 | 0.647 | 0.634 | - | 6% | 3.83 |
| exp1_12_eq_gauss | Foundation (Zero-shot) | TabCausal | 50 | 24.70 ± 8.70 (25.0) | 0.419 | 0.526 | 0.544 | 0.805 | 58% | 0.42 |
| exp1_12_eq_gauss | Foundation + Prune | TabCausal+Prune | 50 | 21.96 ± 8.77 (22.0) | 0.308 | 0.487 | 0.563 | - | 78% | 0.42 |
| exp1_12_eq_gauss | Score-based RL | MARL-CD | 50 | 0.62 ± 1.80 (0.0) | 0.013 | 0.992 | 0.989 | - | 100% | 145.66 |
| exp1_12_eq_gauss | Score-based RL | CORL-2 | 50 | 0.26 ± 1.07 (0.0) | 0.005 | 0.997 | 0.996 | - | 100% | 207.83 |
| exp1_12_eq_gauss | Score-based RL | RL-BIC2 | 50 | 8.66 ± 12.46 (0.0) | 0.150 | 0.838 | 0.840 | - | - | 346.83 |
| exp1_12_eq_lingam | Foundation (Zero-shot) | CDFM | 50 | 30.92 ± 8.61 (31.0) | 0.499 | 0.851 | 0.625 | 0.851 | 8% | 3.67 |
| exp1_12_eq_lingam | Foundation + Prune | CDFM+Prune | 50 | 18.18 ± 6.63 (16.5) | 0.301 | 0.724 | 0.708 | - | 10% | 3.67 |
| exp1_12_eq_lingam | Foundation (Zero-shot) | TabCausal | 50 | 20.36 ± 8.95 (20.5) | 0.356 | 0.702 | 0.666 | 0.877 | 52% | 0.38 |
| exp1_12_eq_lingam | Foundation + Prune | TabCausal+Prune | 50 | 16.34 ± 8.43 (15.5) | 0.235 | 0.663 | 0.707 | - | 68% | 0.38 |
| exp1_12_eq_lingam | Score-based RL | MARL-CD | 50 | 0.66 ± 1.80 (0.0) | 0.015 | 0.992 | 0.988 | - | 100% | 148.53 |
| exp1_12_eq_lingam | Score-based RL | CORL-2 | 50 | 0.28 ± 1.39 (0.0) | 0.005 | 0.997 | 0.996 | - | 100% | 212.79 |
| exp1_12_eq_lingam | Score-based RL | RL-BIC2 | 50 | 8.84 ± 11.80 (1.0) | 0.146 | 0.832 | 0.837 | - | - | 353.90 |
| exp1_12_uneq_gauss | Foundation (Zero-shot) | CDFM | 50 | 38.10 ± 8.95 (38.0) | 0.585 | 0.784 | 0.537 | 0.770 | 0% | 3.58 |
| exp1_12_uneq_gauss | Foundation + Prune | CDFM+Prune | 50 | 23.48 ± 6.96 (23.5) | 0.376 | 0.636 | 0.626 | - | 6% | 3.58 |
| exp1_12_uneq_gauss | Foundation (Zero-shot) | TabCausal | 50 | 24.84 ± 7.64 (27.0) | 0.427 | 0.508 | 0.532 | 0.804 | 56% | 0.32 |
| exp1_12_uneq_gauss | Foundation + Prune | TabCausal+Prune | 50 | 22.62 ± 7.65 (23.0) | 0.323 | 0.471 | 0.546 | - | 72% | 0.32 |
| exp1_12_uneq_gauss | Score-based RL | MARL-CD | 50 | 1.98 ± 3.05 (0.0) | 0.043 | 0.973 | 0.964 | - | 100% | 144.49 |
| exp1_12_uneq_gauss | Score-based RL | CORL-2 | 50 | 2.38 ± 2.78 (1.0) | 0.056 | 0.973 | 0.958 | - | 100% | 213.52 |
| exp1_12_uneq_gauss | Score-based RL | RL-BIC2 | 50 | 11.38 ± 11.37 (7.0) | 0.207 | 0.827 | 0.806 | - | - | 344.65 |
| exp1_12_uneq_lingam | Foundation (Zero-shot) | CDFM | 50 | 30.56 ± 8.95 (30.5) | 0.501 | 0.834 | 0.620 | 0.847 | 2% | 3.58 |
| exp1_12_uneq_lingam | Foundation + Prune | CDFM+Prune | 50 | 18.66 ± 7.82 (19.0) | 0.296 | 0.710 | 0.704 | - | 6% | 3.58 |
| exp1_12_uneq_lingam | Foundation (Zero-shot) | TabCausal | 50 | 17.80 ± 9.52 (16.0) | 0.313 | 0.724 | 0.701 | 0.883 | 64% | 0.32 |
| exp1_12_uneq_lingam | Foundation + Prune | TabCausal+Prune | 50 | 14.64 ± 8.21 (13.5) | 0.203 | 0.688 | 0.735 | - | 74% | 0.32 |
| exp1_12_uneq_lingam | Score-based RL | MARL-CD | 50 | 2.36 ± 2.98 (1.0) | 0.052 | 0.968 | 0.957 | - | 100% | 143.85 |
| exp1_12_uneq_lingam | Score-based RL | CORL-2 | 50 | 2.74 ± 3.14 (1.5) | 0.063 | 0.969 | 0.952 | - | 100% | 205.72 |
| exp1_12_uneq_lingam | Score-based RL | RL-BIC2 | 50 | 11.10 ± 11.86 (6.0) | 0.186 | 0.796 | 0.798 | - | - | 343.58 |
| exp1_30_gauss | Foundation (Zero-shot) | CDFM | 50 | 120.32 ± 29.58 (112.5) | 0.637 | 0.523 | 0.422 | 0.854 | 0% | 8.89 |
| exp1_30_gauss | Foundation + Prune | CDFM+Prune | 50 | 83.52 ± 14.67 (79.0) | 0.484 | 0.459 | 0.484 | - | 0% | 8.89 |
| exp1_30_gauss | Foundation (Zero-shot) | TabCausal | 50 | 49.00 ± 15.37 (49.0) | 0.242 | 0.615 | 0.677 | 0.946 | 42% | 0.77 |
| exp1_30_gauss | Foundation + Prune | TabCausal+Prune | 50 | 44.40 ± 15.14 (45.0) | 0.166 | 0.595 | 0.692 | - | 52% | 0.77 |
| exp1_30_gauss | Score-based RL | MARL-CD | 50 | 16.40 ± 15.60 (13.5) | 0.131 | 0.949 | 0.906 | - | 100% | 1011.90 |
| exp1_30_gauss | Score-based RL | CORL-2 | 50 | 8.50 ± 16.18 (0.0) | 0.070 | 0.978 | 0.952 | - | 100% | 1294.34 |
| exp1_30_gauss | Score-based RL | RL-BIC2 | 50 | 72.76 ± 40.12 (92.0) | 0.510 | 0.496 | 0.475 | - | - | 3027.81 |
| exp1_30_lingam | Foundation (Zero-shot) | CDFM | 50 | 109.82 ± 26.10 (103.5) | 0.591 | 0.570 | 0.471 | 0.882 | 2% | 8.97 |
| exp1_30_lingam | Foundation + Prune | CDFM+Prune | 50 | 76.20 ± 16.53 (73.0) | 0.432 | 0.515 | 0.537 | - | 4% | 8.97 |
| exp1_30_lingam | Foundation (Zero-shot) | TabCausal | 50 | 50.54 ± 18.33 (47.0) | 0.281 | 0.645 | 0.677 | 0.936 | 44% | 0.78 |
| exp1_30_lingam | Foundation + Prune | TabCausal+Prune | 50 | 44.04 ± 16.59 (41.0) | 0.187 | 0.622 | 0.703 | - | 58% | 0.78 |
| exp1_30_lingam | Score-based RL | MARL-CD | 50 | 16.94 ± 18.05 (14.0) | 0.133 | 0.948 | 0.904 | - | 100% | 1038.02 |
| exp1_30_lingam | Score-based RL | CORL-2 | 50 | 6.82 ± 12.12 (0.0) | 0.058 | 0.983 | 0.961 | - | 100% | 1350.71 |
| exp1_30_lingam | Score-based RL | RL-BIC2 | 50 | 74.98 ± 43.14 (85.5) | 0.511 | 0.527 | 0.491 | - | - | 3092.68 |
