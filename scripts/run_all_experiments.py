#!/usr/bin/env python3
"""Run the complete CIFAR-10 / CIFAR-10-C Test-Time Adaptation (TTA) benchmark suite.

Executes EXP-0 through EXP-5 using exact prequential label-free online adaptation,
generates all diagnostic plots (including Accuracy and ECE by method & batch size),
computes Welch's t-tests and Pearson correlation, and writes CSV/JSON artifacts.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tta_benchmark.core import _run_clean_verification_preset  # noqa: E402
from tta_benchmark.experiments import (  # noqa: E402
    _run_batch_size_preset,
    _run_continual_forgetting_preset,
    _run_corruption_matrix_preset,
    _run_imbalanced_wild_preset,
    _run_overhead_profile_preset,
)


def _stage_outputs(
    out: dict[str, Any],
    *,
    prefix: str | None,
    results_dir: Path,
    figures_dir: Path,
) -> None:
    for art in out.get("artifacts", []):
        src = Path(art["path"])
        if not src.exists():
            continue
        if art.get("kind") == "plot":
            dst = figures_dir / src.name
        else:
            fname = f"{prefix}_{src.name}" if prefix and not src.name.startswith(prefix) else src.name
            dst = results_dir / fname
        shutil.copy2(src, dst)


def _rename_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.move(str(src), str(dst))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full TTA benchmark suite (EXP-0 to EXP-5).")
    parser.add_argument("--out-results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--out-figures", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=["exp0", "exp1a", "exp1b", "exp2", "exp3", "exp4", "exp5"],
        help="Optional subset of experiments to run.",
    )
    args = parser.parse_args()

    results_dir: Path = args.out_results
    figures_dir: Path = args.out_figures
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    work_root = results_dir / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    wanted = set(args.only or ["exp0", "exp1a", "exp1b", "exp2", "exp3", "exp4", "exp5"])
    timings: dict[str, float] = {}

    if "exp0" in wanted:
        print("[EXP-0] Running clean CIFAR-10 verification (n=10,000)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp0"
        wd.mkdir(parents=True, exist_ok=True)
        out0 = _run_clean_verification_preset({"n_samples": 10000, "batch_size": 128, "seed": 42}, wd)
        _stage_outputs(out0, prefix="exp0", results_dir=results_dir, figures_dir=figures_dir)
        timings["exp0_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-0] Done in {timings['exp0_s']}s: {out0['notes']}", file=sys.stderr, flush=True)

    if "exp1a" in wanted:
        print("[EXP-1A] Running multi-severity matrix (4 corruptions x 3 severities x 3 seeds, n=800)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp1a"
        wd.mkdir(parents=True, exist_ok=True)
        out1a = _run_corruption_matrix_preset(
            {
                "methods": ["Source", "BN-Adapt", "Tent", "EATA", "SAR"],
                "corruptions": ["gaussian_noise", "defocus_blur", "frost", "contrast"],
                "severities": [1, 3, 5],
                "seeds": [42, 123, 456],
                "n_samples": 800,
                "batch_size": 64,
            },
            wd,
        )
        _rename_if_exists(wd / "exp1_corruption_matrix.csv", wd / "exp1a_corruption_matrix.csv")
        _rename_if_exists(wd / "exp1_corruption_matrix.json", wd / "exp1a_corruption_matrix.json")
        for art in out1a["artifacts"]:
            p = Path(art["path"])
            if p.name.startswith("exp1_"):
                art["path"] = str(wd / p.name.replace("exp1_", "exp1a_", 1))
        _stage_outputs(out1a, prefix=None, results_dir=results_dir, figures_dir=figures_dir)
        timings["exp1a_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-1A] Done in {timings['exp1a_s']}s", file=sys.stderr, flush=True)

    if "exp1b" in wanted:
        print("[EXP-1B] Running all 15 CIFAR-10-C corruptions (Sev-5, n=1,000/corr)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp1b"
        wd.mkdir(parents=True, exist_ok=True)
        out1b = _run_corruption_matrix_preset(
            {
                "methods": ["Source", "BN-Adapt", "Tent", "EATA", "SAR"],
                "corruptions": [
                    "gaussian_noise", "shot_noise", "impulse_noise",
                    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
                    "snow", "frost", "fog", "brightness",
                    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
                ],
                "severities": [5],
                "seeds": [42],
                "n_samples": 1000,
                "batch_size": 64,
            },
            wd,
        )
        _rename_if_exists(wd / "exp1_corruption_matrix.csv", wd / "exp1b_all15_corruptions.csv")
        _rename_if_exists(wd / "exp1_corruption_matrix.json", wd / "exp1b_all15_corruptions.json")
        for art in out1b["artifacts"]:
            p = Path(art["path"])
            if p.name == "exp1_corruption_matrix.csv":
                art["path"] = str(wd / "exp1b_all15_corruptions.csv")
            elif p.name == "exp1_corruption_matrix.json":
                art["path"] = str(wd / "exp1b_all15_corruptions.json")
            elif p.name == "fig_exp1_severity_acc_ece.png":
                art["path"] = str(wd / "fig_exp1b_unused.png")  # avoid overwriting EXP-1A plot
        _stage_outputs(out1b, prefix=None, results_dir=results_dir, figures_dir=figures_dir)

        # Render grouped 15-corruption Accuracy & ECE overview chart
        df1b = pd.read_csv(results_dir / "exp1b_all15_corruptions.csv")
        piv_acc = df1b.pivot(index="corruption", columns="method", values="accuracy") * 100.0
        piv_ece = df1b.pivot(index="corruption", columns="method", values="ece")
        order = piv_acc.sort_values("Source").index.tolist()
        methods_1b = ["Source", "BN-Adapt", "Tent", "EATA", "SAR"]
        fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.6), dpi=150, sharex=True)
        x = np.arange(len(order))
        w = 0.16
        for i, m in enumerate(methods_1b):
            axes[0].bar(x + (i - 2) * w, [piv_acc.loc[c, m] for c in order], width=w, label=m)
            axes[1].bar(x + (i - 2) * w, [piv_ece.loc[c, m] for c in order], width=w, label=m)
        axes[0].set_ylabel("Top-1 Accuracy (%)")
        axes[0].set_title("All 15 CIFAR-10-C Corruptions (Severity 5, n=1,000/corruption, ResNet-20)")
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend(ncol=5, fontsize=8, loc="upper left")
        axes[1].set_ylabel("15-Bin ECE (lower is better)")
        axes[1].set_title("Expected Calibration Error Across All 15 Corruptions (Severity 5)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([c.replace("_", "\n") for c in order], fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(figures_dir / "fig_exp1b_all15_overview.png")
        plt.close(fig)
        timings["exp1b_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-1B] Done in {timings['exp1b_s']}s", file=sys.stderr, flush=True)

    if "exp2" in wanted:
        print("[EXP-2] Running batch-size stability study (BS 1,2,4,8,16,64 x 2 corrs x 3 seeds, n=600)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp2"
        wd.mkdir(parents=True, exist_ok=True)
        out2 = _run_batch_size_preset(
            {
                "methods": ["Source", "BN-Adapt", "Tent", "EATA", "SAR"],
                "corruptions": ["gaussian_noise", "contrast"],
                "batch_sizes": [1, 2, 4, 8, 16, 64],
                "severity": 5,
                "seeds": [42, 123, 456],
                "n_samples": 600,
            },
            wd,
        )
        _stage_outputs(out2, prefix=None, results_dir=results_dir, figures_dir=figures_dir)
        timings["exp2_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-2] Done in {timings['exp2_s']}s", file=sys.stderr, flush=True)

    if "exp3" in wanted:
        print("[EXP-3] Running continual non-resetting stream & clean retention (8 domains, n=640, probe=1000)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp3"
        wd.mkdir(parents=True, exist_ok=True)
        out3 = _run_continual_forgetting_preset(
            {
                "methods": ["Source", "Tent", "EATA", "SAR", "CoTTA"],
                "corruptions": [
                    "gaussian_noise", "impulse_noise", "defocus_blur", "glass_blur",
                    "snow", "fog", "contrast", "jpeg_compression",
                ],
                "severity": 5,
                "n_samples": 640,
                "n_clean_probe": 1000,
                "batch_size": 64,
                "seed": 42,
            },
            wd,
        )
        _stage_outputs(out3, prefix=None, results_dir=results_dir, figures_dir=figures_dir)
        timings["exp3_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-3] Done in {timings['exp3_s']}s", file=sys.stderr, flush=True)

    if "exp4" in wanted:
        print("[EXP-4] Running imbalanced class-sorted label-shift stress test (n=800, 3 seeds)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp4"
        wd.mkdir(parents=True, exist_ok=True)
        out4 = _run_imbalanced_wild_preset(
            {
                "methods": ["Source", "Tent", "EATA", "SAR"],
                "corruptions": ["gaussian_noise", "snow"],
                "batch_sizes": [16, 64],
                "severity": 5,
                "seeds": [42, 123, 456],
                "n_samples": 800,
            },
            wd,
        )
        _stage_outputs(out4, prefix=None, results_dir=results_dir, figures_dir=figures_dir)
        timings["exp4_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-4] Done in {timings['exp4_s']}s", file=sys.stderr, flush=True)

    if "exp5" in wanted:
        print("[EXP-5] Running compute overhead profile across all 6 methods (n=1000)...", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        wd = work_root / "exp5"
        wd.mkdir(parents=True, exist_ok=True)
        out5 = _run_overhead_profile_preset(
            {
                "methods": ["Source", "BN-Adapt", "Tent", "EATA", "SAR", "CoTTA"],
                "corruption": "gaussian_noise",
                "severity": 5,
                "n_samples": 1000,
                "batch_size": 64,
                "seed": 42,
            },
            wd,
        )
        _stage_outputs(out5, prefix=None, results_dir=results_dir, figures_dir=figures_dir)
        timings["exp5_s"] = round(time.perf_counter() - t0, 2)
        print(f"[EXP-5] Done in {timings['exp5_s']}s", file=sys.stderr, flush=True)

    # Aggregate full summary + statistical tests if CSVs exist
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timings_seconds": timings,
    }
    if (results_dir / "exp0_clean_source_verification.json").exists():
        summary["exp0_clean_baseline"] = json.loads((results_dir / "exp0_clean_source_verification.json").read_text())

    if (results_dir / "exp1a_corruption_matrix.csv").exists():
        df1a = pd.read_csv(results_dir / "exp1a_corruption_matrix.csv")
        agg1a = (
            df1a.groupby(["severity", "method"])[["accuracy", "ece", "nll", "brier"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary["exp1a_by_severity_method"] = [
            {
                "severity": int(r[("severity", "")]),
                "method": r[("method", "")],
                "accuracy_mean": round(float(r[("accuracy", "mean")]), 5),
                "accuracy_std": round(float(r[("accuracy", "std")]), 5),
                "ece_mean": round(float(r[("ece", "mean")]), 5),
                "ece_std": round(float(r[("ece", "std")]), 5),
                "nll_mean": round(float(r[("nll", "mean")]), 5),
                "brier_mean": round(float(r[("brier", "mean")]), 5),
            }
            for _, r in agg1a.iterrows()
        ]
        s_eata = df1a[df1a["method"] == "EATA"]["accuracy"].values
        s_tent = df1a[df1a["method"] == "Tent"]["accuracy"].values
        s_src = df1a[df1a["method"] == "Source"]["accuracy"].values
        e_eata = df1a[df1a["method"] == "EATA"]["ece"].values
        e_src = df1a[df1a["method"] == "Source"]["ece"].values
        summary["statistical_tests"] = {
            "welch_exp1a_acc_eata_vs_source": {
                "t": float(sp_stats.ttest_ind(s_eata, s_src, equal_var=False).statistic),
                "p": float(sp_stats.ttest_ind(s_eata, s_src, equal_var=False).pvalue),
            },
            "welch_exp1a_acc_tent_vs_source": {
                "t": float(sp_stats.ttest_ind(s_tent, s_src, equal_var=False).statistic),
                "p": float(sp_stats.ttest_ind(s_tent, s_src, equal_var=False).pvalue),
            },
            "welch_exp1a_ece_eata_vs_source": {
                "t": float(sp_stats.ttest_ind(e_eata, e_src, equal_var=False).statistic),
                "p": float(sp_stats.ttest_ind(e_eata, e_src, equal_var=False).pvalue),
            },
        }

    if (results_dir / "exp1b_all15_corruptions.csv").exists():
        df1b = pd.read_csv(results_dir / "exp1b_all15_corruptions.csv")
        agg1b = df1b.groupby("method")[["accuracy", "ece", "nll", "brier", "overconf_gap"]].mean().round(5)
        summary["exp1b_by_method"] = agg1b.to_dict(orient="index")
        r_val, p_val = sp_stats.pearsonr(df1b["error_pct"].values, df1b["ece"].values)
        summary.setdefault("statistical_tests", {})["pearson_exp1b_error_vs_ece"] = {
            "r": float(r_val),
            "p": float(p_val),
        }

    if (results_dir / "exp2_batch_size_stability.csv").exists():
        df2 = pd.read_csv(results_dir / "exp2_batch_size_stability.csv")
        agg2 = (
            df2.groupby(["batch_size", "method"])[["accuracy", "ece", "dominant_pred_ratio", "nll"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary["exp2_by_batch_size_method"] = [
            {
                "batch_size": int(r[("batch_size", "")]),
                "method": r[("method", "")],
                "accuracy_mean": round(float(r[("accuracy", "mean")]), 5),
                "accuracy_std": round(float(r[("accuracy", "std")]), 5),
                "ece_mean": round(float(r[("ece", "mean")]), 5),
                "ece_std": round(float(r[("ece", "std")]), 5),
                "dominant_pred_ratio_mean": round(float(r[("dominant_pred_ratio", "mean")]), 5),
                "nll_mean": round(float(r[("nll", "mean")]), 5),
            }
            for _, r in agg2.iterrows()
        ]

    if (results_dir / "exp3_continual_forgetting.csv").exists():
        df3 = pd.read_csv(results_dir / "exp3_continual_forgetting.csv")
        summary["exp3_summary"] = [
            {
                "method": m,
                "mean_ood_acc": round(float(sub["ood_accuracy"].mean()), 5),
                "mean_ood_ece": round(float(sub["ood_ece"].mean()), 5),
                "final_clean_acc": round(float(sub.sort_values("domain_step").iloc[-1]["clean_id_accuracy"]), 5),
                "total_resets": int(sub["resets"].sum()),
            }
            for m, sub in df3.groupby("method")
        ]

    if (results_dir / "exp4_imbalanced_wild.csv").exists():
        df4 = pd.read_csv(results_dir / "exp4_imbalanced_wild.csv")
        agg4 = (
            df4.groupby(["stream_order", "batch_size", "method"])[["accuracy", "ece", "macro_f1", "dominant_pred_ratio"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary["exp4_summary"] = [
            {
                "stream_order": r[("stream_order", "")],
                "batch_size": int(r[("batch_size", "")]),
                "method": r[("method", "")],
                "accuracy_mean": round(float(r[("accuracy", "mean")]), 5),
                "accuracy_std": round(float(r[("accuracy", "std")]), 5),
                "ece_mean": round(float(r[("ece", "mean")]), 5),
                "macro_f1_mean": round(float(r[("macro_f1", "mean")]), 5),
                "dominant_pred_ratio_mean": round(float(r[("dominant_pred_ratio", "mean")]), 5),
            }
            for _, r in agg4.iterrows()
        ]

    if (results_dir / "exp5_computational_overhead.csv").exists():
        df5 = pd.read_csv(results_dir / "exp5_computational_overhead.csv")
        summary["exp5_rows"] = df5.to_dict(orient="records")

    shutil.rmtree(work_root, ignore_errors=True)
    summary_path = results_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved summary to {summary_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
