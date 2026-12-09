"""Executable TTA research suite experiments (EXP-1 through EXP-5)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tta_benchmark.core import (
    CORRUPTION_FAMILIES,
    DEFAULT_DATA_ROOT,
    build_clean_cifar10_dataset,
    compute_classification_and_calibration,
    compute_eata_fishers,
    evaluate_stream_online,
    load_cifar10c_arrays,
    load_source_cifar10_resnet20,
    make_adapter,
    seed_everything,
    stratified_indices,
)


def _get_or_compute_fishers(base_model: torch.nn.Module, seed: int = 42) -> dict[str, torch.Tensor]:
    cache_path = DEFAULT_DATA_ROOT / f"cifar10_resnet20_eata_fisher_n1000_seed{seed}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fishers = compute_eata_fishers(base_model, DEFAULT_DATA_ROOT, n_samples=1000, seed=seed)
    torch.save(fishers, cache_path)
    return fishers


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _run_corruption_matrix_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """EXP-1: Evaluate Source, BN-Adapt, Tent, EATA, SAR across CIFAR-10-C corruptions and severities."""
    methods = list(config.get("methods") or ["Source", "BN-Adapt", "Tent", "EATA", "SAR"])
    corruptions = list(
        config.get("corruptions")
        or ["gaussian_noise", "defocus_blur", "frost", "contrast"]
    )
    severities = [int(s) for s in (config.get("severities") or [1, 3, 5])]
    seeds = [int(s) for s in (config.get("seeds") or [42, 123, 456])]
    n_samples = int(config.get("n_samples", 400))
    batch_size = int(config.get("batch_size", 64))

    base_model = load_source_cifar10_resnet20()
    fishers = _get_or_compute_fishers(base_model, seed=42) if "EATA" in methods else None

    rows: list[dict[str, Any]] = []
    metric_pts: list[dict[str, Any]] = []
    step_idx = 0

    for seed in seeds:
        seed_everything(seed)
        for corr in corruptions:
            family = CORRUPTION_FAMILIES.get(corr, "Other")
            for sev in severities:
                x_s, y_s = load_cifar10c_arrays(corr, sev, n_samples=n_samples, seed=seed)
                for m_name in methods:
                    adapter = make_adapter(m_name, base_model, fishers=fishers)
                    res = evaluate_stream_online(adapter, x_s, y_s, batch_size=batch_size, reset_before=True)
                    step_idx += 1
                    row = {
                        "method": m_name,
                        "corruption": corr,
                        "family": family,
                        "severity": sev,
                        "seed": seed,
                        **res,
                    }
                    rows.append(row)

    # Aggregate per (method, severity) and overall
    summary_by_method: dict[str, dict[str, float]] = {}
    for idx_m, m_name in enumerate(methods, start=1):
        m_rows = [r for r in rows if r["method"] == m_name]
        mean_acc = float(np.mean([r["accuracy"] for r in m_rows]))
        mean_ece = float(np.mean([r["ece"] for r in m_rows]))
        mean_nll = float(np.mean([r["nll"] for r in m_rows]))
        mean_brier = float(np.mean([r["brier"] for r in m_rows]))
        summary_by_method[m_name] = {
            "mean_accuracy": round(mean_acc, 4),
            "mean_ece": round(mean_ece, 4),
            "mean_nll": round(mean_nll, 4),
            "mean_brier": round(mean_brier, 4),
        }
        for sev in severities:
            s_rows = [r for r in m_rows if r["severity"] == sev]
            metric_pts.append({"metric_name": f"{m_name}_accuracy", "metric_value": round(float(np.mean([r["accuracy"] for r in s_rows])), 5), "step": sev})
            metric_pts.append({"metric_name": f"{m_name}_ece", "metric_value": round(float(np.mean([r["ece"] for r in s_rows])), 5), "step": sev})
            metric_pts.append({"metric_name": f"{m_name}_nll", "metric_value": round(float(np.mean([r["nll"] for r in s_rows])), 5), "step": sev})

    csv_path = work_dir / "exp1_corruption_matrix.csv"
    json_path = work_dir / "exp1_corruption_matrix.json"
    fig_path = work_dir / "fig_exp1_severity_acc_ece.png"
    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps({"summary": summary_by_method, "rows": rows}, indent=2))

    # Plot Accuracy and ECE across severities
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for m_name in methods:
        accs = [np.mean([r["accuracy"] * 100 for r in rows if r["method"] == m_name and r["severity"] == s]) for s in severities]
        acc_sd = [np.std([r["accuracy"] * 100 for r in rows if r["method"] == m_name and r["severity"] == s], ddof=1) if len(seeds) > 1 else 0.0 for s in severities]
        eces = [np.mean([r["ece"] for r in rows if r["method"] == m_name and r["severity"] == s]) for s in severities]
        ece_sd = [np.std([r["ece"] for r in rows if r["method"] == m_name and r["severity"] == s], ddof=1) if len(seeds) > 1 else 0.0 for s in severities]
        axes[0].errorbar(severities, accs, yerr=acc_sd, marker="o", capsize=3, linewidth=2, label=m_name)
        axes[1].errorbar(severities, eces, yerr=ece_sd, marker="s", capsize=3, linewidth=2, label=m_name)
    axes[0].set_title("CIFAR-10-C Accuracy vs. Corruption Severity")
    axes[0].set_xlabel("Corruption Severity")
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_xticks(severities)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Expected Calibration Error (ECE, 15 bins) vs. Severity")
    axes[1].set_xlabel("Corruption Severity")
    axes[1].set_ylabel("ECE (lower is better)")
    axes[1].set_xticks(severities)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "status": "completed",
        "notes": f"Completed EXP-1 across {len(corruptions)} corruptions x {len(severities)} severities x {len(seeds)} seeds (n={n_samples}/stream). Summary: {json.dumps(summary_by_method)}",
        "metrics": metric_pts,
        "artifacts": [
            {"path": str(fig_path), "filename": fig_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(csv_path), "filename": csv_path.name, "mime_type": "text/csv", "kind": "predictions"},
            {"path": str(json_path), "filename": json_path.name, "mime_type": "application/json", "kind": "log"},
        ],
    }


def _run_batch_size_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """EXP-2: Small-batch stability across batch_size in {1, 2, 4, 8, 16, 64}."""
    methods = list(config.get("methods") or ["Source", "BN-Adapt", "Tent", "EATA", "SAR"])
    corruptions = list(config.get("corruptions") or ["gaussian_noise", "contrast"])
    batch_sizes = [int(b) for b in (config.get("batch_sizes") or [1, 2, 4, 8, 16, 64])]
    seeds = [int(s) for s in (config.get("seeds") or [42, 123, 456])]
    severity = int(config.get("severity", 5))
    n_samples = int(config.get("n_samples", 400))

    base_model = load_source_cifar10_resnet20()
    fishers = _get_or_compute_fishers(base_model, seed=42) if "EATA" in methods else None

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed_everything(seed)
        for corr in corruptions:
            x_s, y_s = load_cifar10c_arrays(corr, severity, n_samples=n_samples, seed=seed)
            for bs in batch_sizes:
                for m_name in methods:
                    adapter = make_adapter(m_name, base_model, fishers=fishers)
                    res = evaluate_stream_online(adapter, x_s, y_s, batch_size=bs, reset_before=True)
                    rows.append({
                        "method": m_name,
                        "corruption": corr,
                        "severity": severity,
                        "seed": seed,
                        **res,
                    })

    metric_pts: list[dict[str, Any]] = []
    for m_name in methods:
        for bs in batch_sizes:
            sub = [r for r in rows if r["method"] == m_name and r["batch_size"] == bs]
            metric_pts.append({"metric_name": f"{m_name}_accuracy", "metric_value": round(float(np.mean([r["accuracy"] for r in sub])), 5), "step": bs})
            metric_pts.append({"metric_name": f"{m_name}_ece", "metric_value": round(float(np.mean([r["ece"] for r in sub])), 5), "step": bs})
            metric_pts.append({"metric_name": f"{m_name}_dom_ratio", "metric_value": round(float(np.mean([r["dominant_pred_ratio"] for r in sub])), 5), "step": bs})

    csv_path = work_dir / "exp2_batch_size_stability.csv"
    json_path = work_dir / "exp2_batch_size_stability.json"
    fig_acc_ece_path = work_dir / "fig_exp2_acc_ece_by_batch_size.png"
    fig_path = work_dir / "fig_exp2_batch_size_collapse.png"
    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps({"rows": rows}, indent=2))

    # Plot 1: Accuracy and ECE by Method & Batch Size (mean +/- SD across seeds & corruptions)
    fig_ae, axes_ae = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    x_pos = list(range(len(batch_sizes)))
    for m_name in methods:
        accs = [np.mean([r["accuracy"] * 100 for r in rows if r["method"] == m_name and r["batch_size"] == bs]) for bs in batch_sizes]
        acc_sd = [np.std([r["accuracy"] * 100 for r in rows if r["method"] == m_name and r["batch_size"] == bs], ddof=1) if len(seeds) > 1 else 0.0 for bs in batch_sizes]
        eces = [np.mean([r["ece"] for r in rows if r["method"] == m_name and r["batch_size"] == bs]) for bs in batch_sizes]
        ece_sd = [np.std([r["ece"] for r in rows if r["method"] == m_name and r["batch_size"] == bs], ddof=1) if len(seeds) > 1 else 0.0 for bs in batch_sizes]
        axes_ae[0].errorbar(x_pos, accs, yerr=acc_sd, marker="o", capsize=3, linewidth=2, label=m_name)
        axes_ae[1].errorbar(x_pos, eces, yerr=ece_sd, marker="s", capsize=3, linewidth=2, label=m_name)
    for ax in axes_ae:
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(b) for b in batch_sizes])
        ax.set_xlabel("Test Batch Size")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes_ae[0].set_title(f"Top-1 Accuracy by Batch Size (CIFAR-10-C Sev-{severity})")
    axes_ae[0].set_ylabel("Top-1 Accuracy (%)")
    axes_ae[1].set_title(f"15-Bin ECE by Batch Size (CIFAR-10-C Sev-{severity})")
    axes_ae[1].set_ylabel("Expected Calibration Error (lower is better)")
    plt.tight_layout()
    fig_ae.savefig(fig_acc_ece_path)
    plt.close(fig_ae)

    # Plot 2: Accuracy and Class-Collapse Diagnostic
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for m_name in methods:
        accs = [np.mean([r["accuracy"] * 100 for r in rows if r["method"] == m_name and r["batch_size"] == bs]) for bs in batch_sizes]
        doms = [np.mean([r["dominant_pred_ratio"] * 100 for r in rows if r["method"] == m_name and r["batch_size"] == bs]) for bs in batch_sizes]
        axes[0].plot(x_pos, accs, marker="o", linewidth=2, label=m_name)
        axes[1].plot(x_pos, doms, marker="^", linewidth=2, label=m_name)
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(b) for b in batch_sizes])
        ax.set_xlabel("Test Batch Size")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title(f"Batch-Size Sensitivity (CIFAR-10-C Sev-{severity})")
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_title("Class-Prediction Collapse Diagnostic")
    axes[1].set_ylabel("Dominant Predicted Class Share (%)")
    axes[1].axhline(10.0, linestyle="--", color="gray", linewidth=1, label="Balanced (10%)")
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "status": "completed",
        "notes": f"Completed EXP-2 across BS={batch_sizes}, corruptions={corruptions}, seeds={seeds}, n={n_samples}.",
        "metrics": metric_pts,
        "artifacts": [
            {"path": str(fig_acc_ece_path), "filename": fig_acc_ece_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(fig_path), "filename": fig_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(csv_path), "filename": csv_path.name, "mime_type": "text/csv", "kind": "predictions"},
            {"path": str(json_path), "filename": json_path.name, "mime_type": "application/json", "kind": "log"},
        ],
    }


def _select_eval_model(adapter: Any) -> torch.nn.Module:
    """Return the adapter module used for prediction (EMA teacher for CoTTA; adapted model otherwise)."""
    if getattr(adapter, "name", None) == "CoTTA" and hasattr(adapter, "model_ema"):
        return adapter.model_ema
    model_ema = getattr(adapter, "model_ema", None)
    if isinstance(model_ema, torch.nn.Module):
        return model_ema
    return adapter.model


def _eval_clean_retention(adapter: Any, x_clean: torch.Tensor, y_clean: torch.Tensor, batch_size: int = 64) -> dict[str, float]:
    """Evaluate the adapter's prediction model in frozen eval mode on clean ID data (without adapting)."""
    eval_model = _select_eval_model(adapter)
    eval_model.eval()
    for mod in eval_model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.track_running_stats = True
    logits_all = []
    with torch.no_grad():
        for start in range(0, x_clean.shape[0], batch_size):
            logits_all.append(eval_model(x_clean[start : start + batch_size]).cpu())
    return compute_classification_and_calibration(torch.cat(logits_all, dim=0), y_clean)


def _run_continual_forgetting_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """EXP-3: Non-resetting continual corruption sequence measuring OOD drift + clean ID forgetting."""
    methods = list(config.get("methods") or ["Source", "Tent", "EATA", "SAR", "CoTTA"])
    stream_corruptions = list(
        config.get("corruptions")
        or ["gaussian_noise", "impulse_noise", "defocus_blur", "glass_blur", "snow", "fog", "contrast", "jpeg_compression"]
    )
    severity = int(config.get("severity", 5))
    n_per_domain = int(config.get("n_samples", 400))
    n_clean_probe = int(config.get("n_clean_probe", 800))
    batch_size = int(config.get("batch_size", 64))
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    base_model = load_source_cifar10_resnet20()
    fishers = _get_or_compute_fishers(base_model, seed=seed) if "EATA" in methods else None

    # Clean CIFAR-10 probe subset for forgetting checks
    clean_ds = build_clean_cifar10_dataset("test")
    clean_idx = stratified_indices(np.array(clean_ds.targets), n_clean_probe, seed=seed)
    x_clean_list, y_clean_list = [], []
    for xb, yb in DataLoader(Subset(clean_ds, clean_idx.tolist()), batch_size=128, shuffle=False):
        x_clean_list.append(xb)
        y_clean_list.append(yb)
    x_clean = torch.cat(x_clean_list, dim=0)
    y_clean = torch.cat(y_clean_list, dim=0)

    # Preload domain sequence once so all methods face the exact same image stream
    domain_streams = [
        (corr, *load_cifar10c_arrays(corr, severity, n_samples=n_per_domain, seed=seed + idx))
        for idx, corr in enumerate(stream_corruptions)
    ]

    rows: list[dict[str, Any]] = []
    metric_pts: list[dict[str, Any]] = []
    for m_name in methods:
        adapter = make_adapter(m_name, base_model, fishers=fishers)
        init_clean = _eval_clean_retention(adapter, x_clean, y_clean)
        rows.append({
            "method": m_name,
            "domain_step": 0,
            "domain_name": "clean_initial",
            "ood_accuracy": init_clean["accuracy"],
            "ood_ece": init_clean["ece"],
            "clean_id_accuracy": init_clean["accuracy"],
            "clean_id_ece": init_clean["ece"],
            "ms_per_image": 0.0,
            "backwards": 0,
            "resets": 0,
        })
        metric_pts.append({"metric_name": f"{m_name}_clean_id_acc", "metric_value": init_clean["accuracy"], "step": 0})

        for step_idx, (corr, xs, ys) in enumerate(domain_streams, start=1):
            ood_res = evaluate_stream_online(adapter, xs, ys, batch_size=batch_size, reset_before=False)
            clean_res = _eval_clean_retention(adapter, x_clean, y_clean)
            rows.append({
                "method": m_name,
                "domain_step": step_idx,
                "domain_name": corr,
                "ood_accuracy": ood_res["accuracy"],
                "ood_ece": ood_res["ece"],
                "ood_nll": ood_res["nll"],
                "ood_dominant_ratio": ood_res["dominant_pred_ratio"],
                "clean_id_accuracy": clean_res["accuracy"],
                "clean_id_ece": clean_res["ece"],
                "ms_per_image": ood_res["ms_per_image"],
                "backwards": ood_res["backwards"],
                "resets": ood_res["resets"],
            })
            metric_pts.append({"metric_name": f"{m_name}_ood_acc", "metric_value": ood_res["accuracy"], "step": step_idx})
            metric_pts.append({"metric_name": f"{m_name}_ood_ece", "metric_value": ood_res["ece"], "step": step_idx})
            metric_pts.append({"metric_name": f"{m_name}_clean_id_acc", "metric_value": clean_res["accuracy"], "step": step_idx})

    csv_path = work_dir / "exp3_continual_forgetting.csv"
    json_path = work_dir / "exp3_continual_forgetting.json"
    fig_path = work_dir / "fig_exp3_continual_forgetting.png"
    _write_csv([r for r in rows if r["domain_step"] > 0], csv_path)
    json_path.write_text(json.dumps({"domains": stream_corruptions, "rows": rows}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    steps_ood = list(range(1, len(stream_corruptions) + 1))
    steps_clean = list(range(0, len(stream_corruptions) + 1))
    short_names = [c.split("_")[0] for c in stream_corruptions]
    for m_name in methods:
        m_ood = [r["ood_accuracy"] * 100 for r in rows if r["method"] == m_name and r["domain_step"] > 0]
        m_cln = [r["clean_id_accuracy"] * 100 for r in rows if r["method"] == m_name]
        axes[0].plot(steps_ood, m_ood, marker="o", linewidth=2, label=m_name)
        axes[1].plot(steps_clean, m_cln, marker="s", linewidth=2, label=m_name)
    axes[0].set_title("Continual OOD Accuracy (No Domain Reset, Sev-5)")
    axes[0].set_xticks(steps_ood)
    axes[0].set_xticklabels(short_names, rotation=25, fontsize=8)
    axes[0].set_ylabel("Online OOD Accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Catastrophic Forgetting: Clean ID Retention Over Stream")
    axes[1].set_xticks(steps_clean)
    axes[1].set_xticklabels(["init"] + short_names, rotation=25, fontsize=8)
    axes[1].set_ylabel("Clean CIFAR-10 Probe Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "status": "completed",
        "notes": f"Completed EXP-3 continual non-resetting stream across {len(stream_corruptions)} domains (n={n_per_domain}/domain, clean_probe={n_clean_probe}).",
        "metrics": metric_pts,
        "artifacts": [
            {"path": str(fig_path), "filename": fig_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(csv_path), "filename": csv_path.name, "mime_type": "text/csv", "kind": "predictions"},
            {"path": str(json_path), "filename": json_path.name, "mime_type": "application/json", "kind": "log"},
        ],
    }


def _run_imbalanced_wild_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """EXP-4: Online class-imbalanced label shift stress test vs shuffled stream."""
    methods = list(config.get("methods") or ["Source", "Tent", "EATA", "SAR"])
    corruptions = list(config.get("corruptions") or ["gaussian_noise", "snow"])
    batch_sizes = [int(b) for b in (config.get("batch_sizes") or [16, 64])]
    seeds = [int(s) for s in (config.get("seeds") or [42, 123, 456])]
    n_samples = int(config.get("n_samples", 500))
    severity = int(config.get("severity", 5))

    base_model = load_source_cifar10_resnet20()
    fishers = _get_or_compute_fishers(base_model, seed=42) if "EATA" in methods else None

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed_everything(seed)
        for corr in corruptions:
            for order_mode in ["shuffled", "class_sorted"]:
                x_s, y_s = load_cifar10c_arrays(
                    corr, severity, n_samples=n_samples, seed=seed,
                    imbalance_order=None if order_mode == "shuffled" else "class_sorted",
                )
                for bs in batch_sizes:
                    for m_name in methods:
                        adapter = make_adapter(m_name, base_model, fishers=fishers)
                        res = evaluate_stream_online(adapter, x_s, y_s, batch_size=bs, reset_before=True)
                        rows.append({
                            "method": m_name,
                            "corruption": corr,
                            "stream_order": order_mode,
                            "seed": seed,
                            **res,
                        })

    metric_pts: list[dict[str, Any]] = []
    for m_name in methods:
        for idx_o, order_mode in enumerate(["shuffled", "class_sorted"], start=1):
            sub = [r for r in rows if r["method"] == m_name and r["stream_order"] == order_mode]
            metric_pts.append({"metric_name": f"{m_name}_acc_{order_mode}", "metric_value": round(float(np.mean([r["accuracy"] for r in sub])), 5), "step": idx_o})
            metric_pts.append({"metric_name": f"{m_name}_macro_f1_{order_mode}", "metric_value": round(float(np.mean([r["macro_f1"] for r in sub])), 5), "step": idx_o})
            metric_pts.append({"metric_name": f"{m_name}_dom_ratio_{order_mode}", "metric_value": round(float(np.mean([r["dominant_pred_ratio"] for r in sub])), 5), "step": idx_o})

    csv_path = work_dir / "exp4_imbalanced_wild.csv"
    json_path = work_dir / "exp4_imbalanced_wild.json"
    fig_path = work_dir / "fig_exp4_imbalanced_collapse.png"
    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps({"rows": rows}, indent=2))

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
    x = np.arange(len(methods))
    width = 0.35
    shuf_accs = [np.mean([r["accuracy"] * 100 for r in rows if r["method"] == m and r["stream_order"] == "shuffled"]) for m in methods]
    imb_accs = [np.mean([r["accuracy"] * 100 for r in rows if r["method"] == m and r["stream_order"] == "class_sorted"]) for m in methods]
    ax.bar(x - width / 2, shuf_accs, width, label="IID Shuffled Stream")
    ax.bar(x + width / 2, imb_accs, width, label="Online Class-Sorted Label Shift")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_title("Impact of Online Imbalanced Label Shift (CIFAR-10-C Sev-5)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "status": "completed",
        "notes": f"Completed EXP-4 online label-shift stress test across {corruptions} BS={batch_sizes} seeds={seeds}.",
        "metrics": metric_pts,
        "artifacts": [
            {"path": str(fig_path), "filename": fig_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(csv_path), "filename": csv_path.name, "mime_type": "text/csv", "kind": "predictions"},
            {"path": str(json_path), "filename": json_path.name, "mime_type": "application/json", "kind": "log"},
        ],
    }


def _run_overhead_profile_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """EXP-5: Computational overhead comparison across all 6 methods (Source, BN-Adapt, Tent, EATA, SAR, CoTTA)."""
    methods = list(config.get("methods") or ["Source", "BN-Adapt", "Tent", "EATA", "SAR", "CoTTA"])
    corr = str(config.get("corruption", "gaussian_noise"))
    severity = int(config.get("severity", 5))
    n_samples = int(config.get("n_samples", 500))
    batch_size = int(config.get("batch_size", 64))
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    base_model = load_source_cifar10_resnet20()
    fishers = _get_or_compute_fishers(base_model, seed=seed)
    x_s, y_s = load_cifar10c_arrays(corr, severity, n_samples=n_samples, seed=seed)

    rows: list[dict[str, Any]] = []
    metric_pts: list[dict[str, Any]] = []
    for idx_m, m_name in enumerate(methods, start=1):
        adapter = make_adapter(m_name, base_model, fishers=fishers)
        res = evaluate_stream_online(adapter, x_s, y_s, batch_size=batch_size, reset_before=True)
        trainable_params = int(getattr(adapter, "trainable_param_count", 0))
        row = {"method": m_name, "trainable_params": trainable_params, **res}
        rows.append(row)
        metric_pts.append({"metric_name": f"{m_name}_ms_per_img", "metric_value": res["ms_per_image"], "step": 1})
        metric_pts.append({"metric_name": f"{m_name}_backwards", "metric_value": float(res["backwards"]), "step": 1})
        metric_pts.append({"metric_name": f"{m_name}_accuracy", "metric_value": res["accuracy"], "step": 1})

    csv_path = work_dir / "exp5_computational_overhead.csv"
    json_path = work_dir / "exp5_computational_overhead.json"
    fig_path = work_dir / "fig_exp5_overhead_frontier.png"
    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps({"rows": rows}, indent=2))

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=150)
    for r in rows:
        ax.scatter(r["ms_per_image"], r["accuracy"] * 100.0, s=110, label=f"{r['method']} ({r['ms_per_image']:.1f} ms/img)")
        ax.annotate(r["method"], (r["ms_per_image"], r["accuracy"] * 100.0), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("CPU Latency (ms / image)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(f"Accuracy vs. Computational Latency Frontier ({corr}, Sev-{severity}, n={n_samples})")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "status": "completed",
        "notes": f"Completed EXP-5 compute overhead benchmark on n={n_samples} ({corr} sev={severity}, BS={batch_size}).",
        "metrics": metric_pts,
        "artifacts": [
            {"path": str(fig_path), "filename": fig_path.name, "mime_type": "image/png", "kind": "plot"},
            {"path": str(csv_path), "filename": csv_path.name, "mime_type": "text/csv", "kind": "predictions"},
            {"path": str(json_path), "filename": json_path.name, "mime_type": "application/json", "kind": "log"},
        ],
    }
