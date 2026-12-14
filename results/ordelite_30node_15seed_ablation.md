# 30-Node Matched-Budget OrdElite Isolation Study (exp1_30_gauss, Seeds 0-14, ddof=1)

| Configuration | N | SHD (mean ± std) | Med | SHD=0 | FDR | TPR | Unique Evals | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MARL-CD (T30, U180, base) | 15 | 12.33 ± 11.85 | 12.0 | 3/15 | 0.098 ± 0.089 | 0.959 ± 0.036 | 87046 | 1018.1 |
| MARL-CD (T60, U250, w/o OrdElite) | 15 | 4.13 ± 5.97 | 0.0 | 8/15 | 0.039 ± 0.055 | 0.989 ± 0.017 | 240881 | 2409.2 |
| MARL-CD (T60, U250 + OrdElite) | 15 | 1.00 ± 2.39 | 0.0 | 11/15 | 0.008 ± 0.021 | 0.995 ± 0.010 | 240802 | 3126.4 |
| CORL-2 (5k ep, 320k) | 15 | 4.07 ± 9.97 | 0.0 | 11/15 | 0.035 ± 0.076 | 0.989 ± 0.027 | 320000 | 1180.0 |

## Paired Two-Sided Wilcoxon Tests (Seeds 0-14)
- **T60_U250 (w/o OrdElite) vs T30_U180 (base)** (N=15): SHD `4.13` vs `12.33` (delta=`-8.20`) | W/T/L = `11/4/0` | two-sided Wilcoxon p = `3.3145e-03`
- **T60_U250 + OrdElite vs T60_U250 (w/o OrdElite)** (N=15): SHD `1.00` vs `4.13` (delta=`-3.13`) | W/T/L = `5/8/2` | two-sided Wilcoxon p = `1.0769e-01`
- **T60_U250 + OrdElite vs T30_U180 (base)** (N=15): SHD `1.00` vs `12.33` (delta=`-11.33`) | W/T/L = `11/3/1` | two-sided Wilcoxon p = `3.2281e-03`
- **T60_U250 + OrdElite vs CORL-2 (320k)** (N=15): SHD `1.00` vs `4.07` (delta=`-3.07`) | W/T/L = `4/7/4` | two-sided Wilcoxon p = `4.0081e-01`

## Per-Seed SHD
| Seed | T30_U180 | T60_U250 (w/o OrdElite) | T60_U250 + OrdElite | CORL-2 |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 12 | 0 | 0 | 0 |
| 1 | 4 | 2 | 1 | 0 |
| 2 | 13 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 |
| 4 | 36 | 0 | 0 | 38 |
| 5 | 1 | 0 | 0 | 0 |
| 6 | 2 | 0 | 3 | 0 |
| 7 | 23 | 8 | 9 | 0 |
| 8 | 12 | 8 | 0 | 7 |
| 9 | 30 | 10 | 0 | 0 |
| 10 | 0 | 0 | 0 | 0 |
| 11 | 27 | 18 | 0 | 11 |
| 12 | 14 | 14 | 0 | 5 |
| 13 | 11 | 2 | 2 | 0 |
| 14 | 0 | 0 | 0 | 0 |
