# Label-Free Online Test-Time Adaptation (TTA) Benchmark

A reproducible, strictly prequential PyTorch benchmark evaluating **Test-Time Adaptation (TTA)** across distribution shifts, prediction calibration, small-batch stability, continual catastrophic forgetting, class-imbalanced label shift, and CPU computational overhead on **CIFAR-10** and **CIFAR-10-C** (`cifar10_resnet20`, `272,474` parameters).

All adaptation methods (**Source**, **BN-Adapt**, **Tent**, **EATA**, **SAR**, and **CoTTA**) operate strictly label-free during adaptation: ground-truth target labels `y_t` never enter forward/backward updates, thresholds, or model resets.

---

## Key Findings at a Glance

- **Clean Baseline (`EXP-0`, `n=10,000`):** Verified `chenyaofo/pytorch-cifar-models:cifar10_resnet20` reaches **`92.60%` Top-1 Accuracy** and **`0.0390` 15-bin ECE** (`0.2815` NLL) on clean CIFAR-10 test images.
- **All 15 Corruptions at Severity 5 (`EXP-1B`, `n=1,000`/corruption):** Every TTA method improves substantially over frozen `Source` (`49.97%` Acc, `0.3514` ECE), with **`EATA` leading at `70.89%` Acc (`+20.92 pp`) and `0.1651` ECE (`-0.1862`)**; error rate and calibration error correlate strongly (`Pearson r = 0.9895, p = 4.77e-63`).
- **Batch-Size Threshold (`EXP-2`, `3` seeds):** Below `BS=4`, gradient-based BN adaptation breaks down—at **`BS=1`**, `Tent` collapses to **`10.25%` Acc / `0.8957` ECE** (`99.5%` single-class predictions), whereas at `BS=64` `EATA` achieves **`69.75%` Acc / `0.1726` ECE** vs. `Source` **`24.44%` Acc / `0.5667` ECE**.
- **Continual Adaptation vs. Clean Retention (`EXP-3`, `8` sequential domains):** `CoTTA` preserves clean-domain accuracy best (**`92.60%`** final clean retention vs. `92.70%` initial), while `EATA` leads online OOD accuracy (**`69.57%`**) and `SAR` achieves lowest continual OOD ECE (**`0.1845`**).
- **Imbalanced Label-Shift Failure Mode (`EXP-4`):** Under online class-sorted streams, batch-norm statistics collapse below `Source` (`43.92%` Acc) across all methods (`14.83%–15.31%` at `BS=16`; `22.88%–23.13%` at `BS=64`).
- **Efficiency (`EXP-5`):** Active filtering in `EATA` reduces backward passes by **`30%`** (`700` vs. `1,000` in `Tent`) at `5.91 ms/img` CPU latency while achieving top accuracy (`58.10%`) and lowest ECE (`0.2590`) on Severity-5 Gaussian noise.

---

## Accuracy & ECE by Method and Batch Size (`EXP-2`)

Evaluated across `batch_size ∈ {1, 2, 4, 8, 16, 64}` on **CIFAR-10-C Severity 5** (`gaussian_noise` & `contrast`, `n=600`/stream, `3` random seeds `{42, 123, 456}`, `mean ± SD` over `6` runs per cell):

![Accuracy and ECE by Method and Batch Size](figures/fig_exp2_acc_ece_by_batch_size.png)

| Method | Metric | BS = 1 | BS = 2 | BS = 4 | BS = 8 | BS = 16 | BS = 64 |
|---|---|---|---|---|---|---|---|
| **Source** *(frozen)* | **Accuracy (%)** | `24.44 ± 3.05` | `24.44 ± 3.05` | `24.44 ± 3.05` | `24.44 ± 3.05` | `24.44 ± 3.05` | `24.44 ± 3.05` |
| | **ECE (15-bin ↓)** | `0.5667 ± 0.0573` | `0.5667 ± 0.0573` | `0.5667 ± 0.0573` | `0.5667 ± 0.0573` | `0.5667 ± 0.0573` | `0.5667 ± 0.0573` |
| **BN-Adapt** | **Accuracy (%)** | `24.44 ± 3.05` | **`47.53 ± 11.43`** | `56.06 ± 10.24` | `62.33 ± 9.37` | `65.92 ± 10.79` | `69.39 ± 11.55` |
| | **ECE (15-bin ↓)** | `0.5667 ± 0.0573` | **`0.1050 ± 0.0668`** | **`0.2204 ± 0.0673`** | `0.2101 ± 0.0677` | `0.1916 ± 0.0808` | `0.1741 ± 0.0839` |
| **Tent** *(ICLR 21)* | **Accuracy (%)** | `10.25 ± 0.33` | `38.06 ± 11.24` | `55.64 ± 10.61` | `61.97 ± 8.75` | `65.81 ± 9.88` | `69.33 ± 11.68` |
| | **ECE (15-bin ↓)** | `0.8957 ± 0.0046` | `0.2926 ± 0.1422` | `0.2415 ± 0.0664` | `0.2318 ± 0.0596` | `0.2152 ± 0.0593` | `0.1812 ± 0.0826` |
| **EATA** *(ICML 22)* | **Accuracy (%)** | `23.08 ± 4.80` | `47.06 ± 11.71` | **`56.94 ± 9.37`** | `62.50 ± 9.29` | `66.50 ± 10.10` | **`69.75 ± 11.57`** |
| | **ECE (15-bin ↓)** | `0.6965 ± 0.0584` | `0.1148 ± 0.0708` | `0.2233 ± 0.0557` | `0.2154 ± 0.0691` | `0.1939 ± 0.0745` | **`0.1726 ± 0.0853`** |
| **SAR** *(ICLR 23)* | **Accuracy (%)** | `13.06 ± 0.73` | `44.72 ± 11.32` | `56.67 ± 11.96` | **`64.08 ± 9.82`** | **`66.97 ± 10.37`** | `69.61 ± 11.53` |
| | **ECE (15-bin ↓)** | `0.8068 ± 0.0196` | `0.1308 ± 0.0707` | `0.2238 ± 0.0770` | **`0.2047 ± 0.0704`** | **`0.1856 ± 0.0765`** | `0.1731 ± 0.0859` |

*(At `BS=1`, `BN-Adapt` automatically falls back to stored source running BN statistics per protocol because per-batch variance is undefined for `n=1`; `Tent` collapses to predicting a single dominant class on `99.5%` of test images.)*

![Batch Size Collapse Diagnostic](figures/fig_exp2_batch_size_collapse.png)

---

## Full Benchmark Suite Results (`EXP-0` – `EXP-5`)

### `EXP-1A`: Corruption Severity Sweep (`4` Families × `Sev 1, 3, 5` × `3` Seeds, `n=800`)

![Multi-Severity Accuracy and ECE](figures/fig_exp1_severity_acc_ece.png)

| Method | Sev-1 Acc (%) / ECE | Sev-3 Acc (%) / ECE | Sev-5 Acc (%) / ECE |
|---|---|---|---|
| **Source** | **`85.28 ± 8.53`** / `0.0884` | `65.47 ± 22.13` / `0.2429` | `37.43 ± 15.54` / `0.4552` |
| **BN-Adapt** | `83.30 ± 4.39` / `0.0863` | `76.82 ± 9.18` / **`0.1265`** | `71.55 ± 10.06` / `0.1614` |
| **Tent** | `83.83 ± 4.19` / `0.0867` | `77.04 ± 9.01` / `0.1320` | **`71.98 ± 9.36`** / `0.1654` |
| **EATA** | `83.78 ± 4.28` / `0.0867` | **`77.11 ± 8.89`** / `0.1276` | **`71.98 ± 9.78`** / `0.1611` |
| **SAR** | `83.44 ± 4.29` / **`0.0859`** | `76.93 ± 9.00` / `0.1266` | `71.69 ± 9.97` / **`0.1606`** |

- **Welch's *t*-test (`EATA` vs. `Source` across all severities):** Accuracy `t = 3.300, p = 0.0019`; ECE `t = -3.892, p = 0.00035`.

---

### `EXP-1B`: All 15 CIFAR-10-C Corruptions (Severity 5, `n=1,000`/corruption)

![All 15 CIFAR-10-C Corruptions](figures/fig_exp1b_all15_overview.png)

| Method | Mean Acc (%) | Mean ECE (↓) | Mean NLL (↓) | Mean Brier (↓) | Overconfidence Gap (↓) |
|---|---|---|---|---|---|
| **Source** | `49.97` | `0.3514` | `2.7198` | `0.8170` | `0.3501` |
| **BN-Adapt** | `70.23` | `0.1683` | `1.2205` | `0.4563` | `0.1661` |
| **Tent** | `70.75` | `0.1703` | `1.2104` | `0.4511` | `0.1692` |
| **EATA** | **`70.89`** | **`0.1651`** | **`1.1988`** | **`0.4472`** | **`0.1642`** |
| **SAR** | `70.45` | `0.1663` | `1.2112` | `0.4536` | `0.1646` |

---

### `EXP-3`: Continual Non-Resetting Stream & Catastrophic Forgetting (`8` Domains × `640`, Clean Probe `n=1,000`)

![Continual OOD Adaptation and Clean Retention](figures/fig_exp3_continual_forgetting.png)

| Method | Mean OOD Acc (%) | Mean OOD ECE (↓) | Final Clean ID Acc (%) | Clean Delta vs. Init (`92.70%`) |
|---|---|---|---|---|
| **Source** | `45.80` | `0.3846` | `92.70` | `0.00 pp` |
| **Tent** | `68.89` | `0.1962` | `88.30` | `-4.40 pp` |
| **EATA** | **`69.57`** | `0.1850` | `89.10` | `-3.60 pp` |
| **SAR** | `68.75` | **`0.1845`** | `91.90` | `-0.80 pp` |
| **CoTTA** *(EMA teacher)* | `67.85` | `0.1889` | **`92.60`** | **`-0.10 pp`** |

---

### `EXP-4`: Online Class-Imbalanced Label Shift Stress Test (`3` Seeds, `n=800`)

![Imbalanced Label Shift Collapse](figures/fig_exp4_imbalanced_collapse.png)

| Method | IID Shuffled (`BS=16`) Acc / ECE | IID Shuffled (`BS=64`) Acc / ECE | Class-Sorted (`BS=16`) Acc / ECE | Class-Sorted (`BS=64`) Acc / ECE |
|---|---|---|---|---|
| **Source** | `43.92%` / `0.4222` | `43.92%` / `0.4222` | **`43.92%`** / **`0.4222`** | **`43.92%`** / **`0.4222`** |
| **Tent** | `61.13%` / `0.2420` | **`63.75%`** / `0.2228` | `14.83%` / `0.6061` | `23.13%` / `0.5423` |
| **EATA** | `61.19%` / `0.2411` | `63.44%` / `0.2236` | `15.31%` / `0.5982` | `22.88%` / `0.5420` |
| **SAR** | **`61.33%`** / **`0.2354`** | `63.60%` / **`0.2174`** | `15.17%` / `0.5951` | `22.90%` / `0.5406` |

---

### `EXP-5`: Computational Overhead Frontier (`gaussian_noise` Sev-5, `n=1,000`, `BS=64`)

![Compute Overhead Frontier](figures/fig_exp5_overhead_frontier.png)

| Method | Trainable Params | Acc (%) | ECE (↓) | CPU Latency (`ms/img`) | Forwards / Backwards |
|---|---|---|---|---|---|
| **Source** | `0` | `21.60` | `0.6182` | `2.58` | `1,000` / `0` |
| **BN-Adapt** | `0` | `56.60` | `0.2688` | `2.92` | `1,000` / `0` |
| **Tent** | `1,568` | `57.60` | `0.2682` | `5.72` | `1,000` / `1,000` |
| **EATA** | `1,568` | **`58.10`** | **`0.2590`** | `5.91` | `1,000` / `700` |
| **SAR** | `672` | `57.00` | `0.2646` | `11.84` | `1,800` / `1,502` |
| **CoTTA** | `272,474` | `56.60` | `0.2687` | `24.97` | `6,000` / `1,000` |

---

## Reproducing the Benchmark

```bash
# 1. Install package + test dependencies
pip install -e ".[test]"

# 2. Run unit tests (label isolation, BN modes, CoTTA EMA/branches, metrics)
PYTHONPATH=src pytest tests/ -v

# 3. Point to CIFAR-10 & CIFAR-10-C dataset root (if outside default ~/ResearchPilotData/datasets/tta_benchmarks)
export RESEARCHPILOT_TTA_DATA_ROOT=/path/to/tta_benchmarks

# 4. Run the full suite (EXP-0 through EXP-5) or individual experiments
PYTHONPATH=src python scripts/run_all_experiments.py
PYTHONPATH=src python scripts/run_all_experiments.py --only exp2
```

For full `10,000 × 15` CIFAR-10-C sweeps on GPU (Google Colab T4/L4/A100), see [`scripts/colab_tta_full_suite.py`](scripts/colab_tta_full_suite.py).

---

## Repository Structure

```text
TTA-Benchmark/
├── README.md                          # Benchmark report, Accuracy/ECE tables, plots & quickstart
├── EXPERIMENTAL_PROTOCOL.md           # Formal experimental protocol & target-label isolation rules
├── pyproject.toml                     # Package configuration & dependencies
├── src/tta_benchmark/
│   ├── core.py                        # Adapters (Source, BN-Adapt, Tent, EATA, SAR, CoTTA) + metrics
│   └── experiments.py                 # EXP-1A..EXP-5 runners & Matplotlib figure generators
├── scripts/
│   ├── run_all_experiments.py         # End-to-end CLI benchmark runner + statistical tests
│   └── colab_tta_full_suite.py        # GPU Colab full-10k companion runner
├── tests/
│   └── test_tta_methods_and_metrics.py # 8 unit & regression tests
├── results/                           # Freshly executed CSV/JSON outputs + benchmark_summary.json
├── figures/                           # Freshly generated PNG plots embedded above
└── archive_researchpilot_exports/     # Preserved prior ResearchPilot manuscript exports & figures
```
