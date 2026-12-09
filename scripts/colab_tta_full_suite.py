"""Self-contained Google Colab GPU script for full-scale TTA benchmarking on CIFAR-10 & CIFAR-10-C.

Usage in Google Colab (T4 / L4 / A100):
  1. !pip install -q torch torchvision numpy pandas matplotlib
  2. Download CIFAR-10-C.tar from https://zenodo.org/records/2535967 and extract to ./data/CIFAR-10-C
  3. Run: !python colab_tta_full_suite.py --data-dir ./data --out-bundle colab_run_bundle.json
  4. Upload colab_run_bundle.json into ResearchPilot Experiments -> "Import Run JSON"
     or POST to /api/experiments/{experiment_id}/import-run.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
ALL_15_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> dict[str, float]:
    probs = F.softmax(logits.float(), dim=1)
    confs, preds = probs.max(dim=1)
    correct = (preds == targets).float()
    acc = float(correct.mean().item())
    nll = float(F.nll_loss(torch.log(probs.clamp(min=1e-12)), targets).item())
    oh = F.one_hot(targets, num_classes=10).float()
    brier = float(((probs - oh) ** 2).sum(dim=1).mean().item())
    bounds = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs >= bounds[i]) & (confs <= bounds[i + 1]) if i == 0 else (confs > bounds[i]) & (confs <= bounds[i + 1])
        cnt = int(mask.sum().item())
        if cnt > 0:
            ece += (cnt / len(targets)) * abs(float(correct[mask].mean().item()) - float(confs[mask].mean().item()))
    return {"accuracy": acc, "ece": ece, "nll": nll, "brier": brier}


def run_tent(model: nn.Module, x_all: torch.Tensor, bs: int = 64, lr: float = 1e-3, device: str = "cuda") -> torch.Tensor:
    m = copy.deepcopy(model).to(device)
    m.requires_grad_(False)
    params = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.train()
            mod.track_running_stats = False
            mod.weight.requires_grad_(True)
            mod.bias.requires_grad_(True)
            params.extend([mod.weight, mod.bias])
    opt = torch.optim.Adam(params, lr=lr)
    outs = []
    for s in range(0, len(x_all), bs):
        xb = x_all[s : s + bs].to(device)
        opt.zero_grad()
        lg = m(xb)
        p = F.softmax(lg, dim=1)
        ent = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=1).mean()
        ent.backward()
        opt.step()
        outs.append(lg.detach().cpu())
    return torch.cat(outs, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--out-bundle", type=Path, default=Path("colab_run_bundle.json"))
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True, trust_repo=True)
    y_all = torch.from_numpy(np.load(args.data_dir / "CIFAR-10-C" / "labels.npy")[(args.severity - 1) * 10000 : args.severity * 10000].astype(np.int64))
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)

    rows = []
    metrics_payload = []
    t0 = time.perf_counter()
    for idx, corr in enumerate(ALL_15_CORRUPTIONS, start=1):
        arr = np.load(args.data_dir / "CIFAR-10-C" / f"{corr}.npy")[(args.severity - 1) * 10000 : args.severity * 10000]
        x_t = ((torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2) - mean) / std)
        lg = run_tent(model, x_t, bs=args.batch_size, device=device)
        m = compute_metrics(lg, y_all)
        rows.append({"corruption": corr, **m})
        metrics_payload.append({"metric_name": "Tent_full10k_accuracy", "metric_value": round(m["accuracy"], 5), "step": idx})
        metrics_payload.append({"metric_name": "Tent_full10k_ece", "metric_value": round(m["ece"], 5), "step": idx})

    bundle = {
        "execution_provider": "google_colab",
        "status": "completed",
        "notes": f"Full 10,000x15 CIFAR-10-C severity={args.severity} sweep executed on {device} in {time.perf_counter()-t0:.1f}s.",
        "metrics": metrics_payload,
        "artifacts": [
            {
                "filename": "colab_full_15corruptions.json",
                "mime_type": "application/json",
                "kind": "log",
                "content_text": json.dumps(rows, indent=2),
            }
        ],
    }
    args.out_bundle.write_text(json.dumps(bundle, indent=2))
    print(f"Saved Colab sync-back bundle to {args.out_bundle}")


if __name__ == "__main__":
    main()
