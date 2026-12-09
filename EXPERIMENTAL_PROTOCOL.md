# Formal Experimental Protocol: Reliable Test-Time Adaptation for Image Classification

**Project ID:** `618ff3cf-9781-4c4c-ac21-d2e724a77489`  
**Status:** Active Execution Protocol  

## 1. Preserved Research Objective & Questions
- **Objective:** Evaluate whether and under what conditions test-time adaptation improves classification accuracy, probability calibration, stability, computational efficiency, and failure resilience under image distribution shifts.
- **Questions:**
  1. *RQ1:* How much can test-time adaptation improve classification accuracy under common image distribution shifts?
  2. *RQ2:* How stable are different adaptation methods when test batches are small or the test distribution changes over time?
  3. *RQ3:* Does test-time adaptation improve or degrade prediction calibration under distribution shifts?
  4. *RQ4:* Under what conditions does test-time adaptation fail or reduce performance compared with baseline inference?
  5. *RQ5:* What is the computational overhead of different adaptation methods compared with standard inference?

## 2. Datasets, Splits & Licensing
- **CIFAR-10 (Clean Source/ID Split):** Krizhevsky (2009), `50,000` train / `10,000` test RGB images (`32x32`, `10` classes), MIT License. Mean `(0.4914, 0.4822, 0.4465)`, Std `(0.2023, 0.1994, 0.2010)`.
- **CIFAR-10-C (Corrupted Target Benchmark):** Hendrycks & Dietterich (ICLR 2019), Zenodo record `2535967` (`MD5: 56bf5dcef84df0e2308c6dcbcbbd8499`), CC-BY-4.0, `15` core corruptions across 4 families (Noise, Blur, Weather, Digital) x `5` severities x `10,000` test images.
- **Compute-Bounded Scale & Reproducibility:** Measured CPU throughput on `Intel Core i5-7200U` (`3.8 GiB` RAM, AVX2, no GPU) is `12.37s/1k` forward and `19.82s/1k` BN-only backward on `cifar10_resnet20`. Accordingly:
  - Clean source validation runs on **all `10,000` CIFAR-10 clean test images**.
  - Multi-condition TTA suites use class-balanced stratified `1,000`-image corruption streams (`100` samples/class per condition) across `3` random seeds (`42, 123, 456`) with identical stream order across methods; a companion self-contained Colab GPU script (`colab_tta_full_suite.py`) reproduces full `10,000 x 15 x 5` sweeps if GPU execution is available.

## 3. Verified Source Model
- **Backbone:** `chenyaofo/pytorch-cifar-models` **`cifar10_resnet20`** (`272,474` total params; `1,568` BN affine `(gamma, beta)` params), empirically verified on all `10,000` clean CIFAR-10 test images prior to adaptation experiments (`>= 90%` clean baseline gate).
- **Rationale:** Full scratch ResNet-18 training (`~1.4 hours/epoch` on i5-7200U CPU) is infeasible locally; using an audited open-source CIFAR-10 checkpoint with full local clean verification guarantees high clean calibration and eliminates weak-source confounding.

## 4. Target-Label Isolation Policy
- Target ground-truth labels `y` are **strictly isolated** from all adaptation components (loss calculation, entropy/diversity thresholds, SAM steps, EMA teacher updates, and model reset logic).
- Evaluation follows strict **prequential online TTA protocol**: on arrival of batch `x_t`, logits `f_theta_t(x_t)` are recorded before/during parameter update strictly using `(x_t)` only; `y_t` is accessed strictly outside the adapter module solely to compute post-hoc test metrics (`Accuracy`, `ECE`, `NLL`, `Brier`, `Macro-F1`).
- No hyperparameters are tuned on target test labels; literature defaults are fixed prior to evaluation.

## 5. Methods Under Comparison
1. **`Source`**: Frozen source model & source BN running stats (`mu_s, sigma_s^2`).
2. **`BN-Adapt`**: Frozen weights; batch-level target BN moments `(mu_b, sigma_b^2)`.
3. **`Tent` (ICLR 2021)**: Online batch entropy minimization updating BN `(gamma, beta)` (`Adam lr=1e-3`).
4. **`EATA` (ICML 2022)**: Entropy threshold (`0.4*ln(10)`) + EMA diversity filtering + diagonal Fisher regularization (`N=1,000` clean train samples) updating BN `(gamma, beta)`.
5. **`SAR` (ICLR 2023)**: Reliable entropy filtering + deep-block freeze (`layer3`) + SAM (`rho=0.05`) + entropy-collapse recovery (`e_m < 0.2`) updating shallow/mid BN `(gamma, beta)`.
6. **`CoTTA` (CVPR 2022)**: EMA teacher (`alpha=0.999`) + confidence-gated `4`-view augmentation consistency + stochastic weight restoration (`p=0.01`).

## 6. Evaluation & Statistical Protocol
- **Classification:** Top-1 Accuracy (%), Classification Error (%), Macro-F1.
- **Calibration (RQ3):** `15`-bin Expected Calibration Error (`ECE`), Negative Log-Likelihood (`NLL`), Brier Score, Mean Max-Softmax Confidence, Overconfidence Gap (`Mean Conf - Acc`).
- **Stability & Failure Diagnostics (RQ2, RQ4):** Dominant-Class Prediction Ratio (`max_c count(pred==c) / N`), Mean Prediction Entropy, Clean ID Retention (Catastrophic Forgetting Delta `Acc_clean_after - Acc_clean_before`).
- **Overhead (RQ5):** Wall-clock latency (`ms/img`), Peak Process RSS (`MB`), `#Forwards`, `#Backwards`, Trainable parameter count.
- **Statistics:** `3` seeds (`42, 123, 456`) reported as `mean +/- SD`, `95%` Student-*t* confidence intervals, Welch's two-sample *t*-tests (`alpha = 0.05`), and Pearson correlation (`r`) in ResearchPilot Results & Statistics.
