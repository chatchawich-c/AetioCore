# AetioCore `v0.1.6` Benchmark Summary

- **Zenodo DOI:** [`10.5281/zenodo.24568459`](https://doi.org/10.5281/zenodo.24568459)
- **Comparative Harness Peak RSS:** `195.9 MiB` (includes co-loaded Python baselines: `pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`)
- **Standalone Pure-Rust Engine Footprint:** `28.86 – 30.13 MiB` (~5x below the `150.0 MiB` budget)

## 1. Breakdown by Dataset

### [Tier I: Synthetic] do(LX)-Intervention

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `aetiocore-sem` | `5.625` | `0.006` | `0.007` | `Intervention_RMSE=0.1470, ATE_Error=0.0000, conv=1e-6` |
| `aetiocore-sem-dl` | `17.482` | `0.006` | `0.006` | `Intervention_RMSE=0.1470, ATE_Error=0.0000` |
| `XGBoost` | `47.232` | `0.723` | `1.404` | `Intervention_RMSE=1.0990, ATE_Error=0.5208` |
| `NGBoost` | `528.434` | `18.719` | `21.983` | `Intervention_RMSE=4.4899, ATE_Error=3.4525` |

### [Tier I: Synthetic] Chatterjee-Rank-DAG

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `AetioCore (Chatterjee-xi)` | `0.000` | `0.422` | `0.475` | `xi=0.9851, Delta_xi=0.7004, MonotoneErr=0.0e+00` |

## 2. Breakdown by Model / Engine

### `aetiocore-sem`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] do(LX)-Intervention | `5.625` | `0.006` | `0.007` | `Intervention_RMSE=0.1470, ATE_Error=0.0000, conv=1e-6` |

### `aetiocore-sem-dl`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] do(LX)-Intervention | `17.482` | `0.006` | `0.006` | `Intervention_RMSE=0.1470, ATE_Error=0.0000` |

### `XGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] do(LX)-Intervention | `47.232` | `0.723` | `1.404` | `Intervention_RMSE=1.0990, ATE_Error=0.5208` |

### `NGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] do(LX)-Intervention | `528.434` | `18.719` | `21.983` | `Intervention_RMSE=4.4899, ATE_Error=3.4525` |

### `AetioCore (Chatterjee-xi)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Chatterjee-Rank-DAG | `0.000` | `0.422` | `0.475` | `xi=0.9851, Delta_xi=0.7004, MonotoneErr=0.0e+00` |

