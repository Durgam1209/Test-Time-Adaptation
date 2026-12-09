"""Modular Test-Time Adaptation (TTA) benchmark engine & ResearchPilot presets.

Implements faithful label-free online adaptation methods:
- Source (frozen weights, frozen source BN running moments)
- BN-Adapt (frozen weights; per-batch BN normalization for bs >= 2 / stored source running-stat fallback at bs == 1)
- Tent (Wang et al., ICLR 2021): BN affine gamma/beta entropy minimization
- EATA (Niu et al., ICML 2022): active reliable+diverse sample filtering + diagonal Fisher regularization
- SAR (Niu et al., ICLR 2023): reliable entropy filtering + deep stage freeze + SAM + collapse recovery
- CoTTA (Wang et al., CVPR 2022): EMA teacher + confidence-gated augmentation averaging + stochastic weight restoration

Strict target-label isolation: labels NEVER enter adapt/predict calls; evaluation is prequential.
"""

from __future__ import annotations

import copy
import json
import math
import os
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
DEFAULT_DATA_ROOT = Path(os.environ.get("RESEARCHPILOT_TTA_DATA_ROOT", "/home/durga_12/ResearchPilotData/datasets/tta_benchmarks"))

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CORRUPTION_FAMILIES = {
    "gaussian_noise": "Noise",
    "shot_noise": "Noise",
    "impulse_noise": "Noise",
    "defocus_blur": "Blur",
    "glass_blur": "Blur",
    "motion_blur": "Blur",
    "zoom_blur": "Blur",
    "snow": "Weather",
    "frost": "Weather",
    "fog": "Weather",
    "brightness": "Weather",
    "contrast": "Digital",
    "elastic_transform": "Digital",
    "pixelate": "Digital",
    "jpeg_compression": "Digital",
}


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def load_source_cifar10_resnet20() -> nn.Module:
    """Load verified open-source CIFAR-10 ResNet-20 checkpoint cleanly."""
    model = torch.hub.load(
        "chenyaofo/pytorch-cifar-models",
        "cifar10_resnet20",
        pretrained=True,
        trust_repo=True,
    )
    model.eval()
    return model


def build_clean_cifar10_dataset(split: str = "test", data_root: Path = DEFAULT_DATA_ROOT) -> ImageFolder:
    root = data_root / "cifar10" / "cifar10" / split
    if not root.exists():
        raise FileNotFoundError(f"CIFAR-10 {split} directory not found at {root}")
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return ImageFolder(str(root), transform=tfm)


def stratified_indices(labels: np.ndarray, n_total: int, seed: int) -> np.ndarray:
    """Select n_total class-balanced indices deterministically."""
    if n_total >= len(labels):
        idx = np.arange(len(labels))
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        return idx
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_cls = max(1, n_total // len(classes))
    chosen: list[np.ndarray] = []
    for c in classes:
        c_idx = np.where(labels == c)[0]
        pick = rng.choice(c_idx, size=min(per_cls, len(c_idx)), replace=False)
        chosen.append(pick)
    merged = np.concatenate(chosen)
    rng.shuffle(merged)
    return merged[:n_total]


def load_cifar10c_arrays(
    corruption: str,
    severity: int,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    n_samples: int | None = None,
    seed: int = 42,
    imbalance_order: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load real CIFAR-10-C uint8 numpy arrays for a given corruption and severity (1..5)."""
    c_dir = data_root / "cifar10_c" / "CIFAR-10-C"
    x_path = c_dir / f"{corruption}.npy"
    y_path = c_dir / "labels.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"CIFAR-10-C files missing under {c_dir}")
    start = (severity - 1) * 10_000
    end = severity * 10_000
    x_mmap = np.load(x_path, mmap_mode="r")[start:end]
    y_all = np.load(y_path, mmap_mode="r")[start:end].astype(np.int64)

    if n_samples is not None and n_samples < len(y_all):
        idx = stratified_indices(y_all, n_samples, seed=seed)
    else:
        idx = np.arange(len(y_all))
        np.random.default_rng(seed).shuffle(idx)

    x_sub = np.array(x_mmap[idx], dtype=np.float32) / 255.0
    y_sub = np.array(y_all[idx], dtype=np.int64)

    if imbalance_order == "class_sorted":
        # Non-IID online class-ordered stream (worst-case online label shift, SAR Table 2)
        order_rng = np.random.default_rng(seed)
        class_perm = order_rng.permutation(10)
        ordered_indices: list[np.ndarray] = []
        for cls_id in class_perm:
            cls_pos = np.where(y_sub == cls_id)[0]
            order_rng.shuffle(cls_pos)
            ordered_indices.append(cls_pos)
        reorder = np.concatenate(ordered_indices)
        x_sub = x_sub[reorder]
        y_sub = y_sub[reorder]

    # NHWC -> NCHW & CIFAR-10 normalization
    x_t = torch.from_numpy(x_sub).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)
    x_t = (x_t - mean) / std
    y_t = torch.from_numpy(y_sub)
    return x_t, y_t


def compute_classification_and_calibration(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_bins: int = 15,
    num_classes: int = 10,
) -> dict[str, float]:
    """Compute top-1 accuracy, error, macro-F1, ECE, NLL, Brier, overconfidence gap, collapse ratio."""
    probs = F.softmax(logits.float(), dim=1)
    confs, preds = torch.max(probs, dim=1)
    n = float(targets.numel())
    correct = (preds == targets).float()
    acc = float(correct.mean().item())
    err_pct = (1.0 - acc) * 100.0

    # NLL & multi-class Brier
    nll = float(F.nll_loss(torch.log(probs.clamp(min=1e-12)), targets).item())
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    brier = float(((probs - one_hot) ** 2).sum(dim=1).mean().item())

    # 15-bin Equal-Width Expected Calibration Error (ECE)
    bin_bounds = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_bounds[b], bin_bounds[b + 1]
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            bin_acc = float(correct[mask].mean().item())
            bin_conf = float(confs[mask].mean().item())
            ece += (cnt / n) * abs(bin_acc - bin_conf)

    # Macro F1 across present classes
    f1s: list[float] = []
    for c in range(num_classes):
        tp = float(((preds == c) & (targets == c)).sum().item())
        fp = float(((preds == c) & (targets != c)).sum().item())
        fn = float(((preds != c) & (targets == c)).sum().item())
        denom = 2.0 * tp + fp + fn
        if (targets == c).sum().item() > 0 or denom > 0:
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(sum(f1s) / max(len(f1s), 1))

    mean_conf = float(confs.mean().item())
    overconf_gap = mean_conf - acc
    ent = float((-(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=1)).mean().item())
    counts = torch.bincount(preds, minlength=num_classes).float()
    dominant_pred_ratio = float((counts.max() / n).item())

    return {
        "accuracy": round(acc, 6),
        "error_pct": round(err_pct, 4),
        "macro_f1": round(macro_f1, 6),
        "ece": round(ece, 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "mean_conf": round(mean_conf, 6),
        "overconf_gap": round(overconf_gap, 6),
        "mean_entropy": round(ent, 6),
        "dominant_pred_ratio": round(dominant_pred_ratio, 6),
    }


def _collect_bn_params(model: nn.Module, freeze_layer3: bool = False) -> list[nn.Parameter]:
    model.requires_grad_(False)
    params: list[nn.Parameter] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            if freeze_layer3 and name.startswith("layer3"):
                continue
            if mod.weight is not None:
                mod.weight.requires_grad_(True)
                params.append(mod.weight)
            if mod.bias is not None:
                mod.bias.requires_grad_(True)
                params.append(mod.bias)
    return params


def _set_bn_mode(model: nn.Module, *, batch_size: int, use_batch_stats: bool) -> None:
    """Configure BatchNorm layers cleanly without mutating persistent running_mean/running_var buffers.

    When use_batch_stats=True and batch_size >= 2, modules run in train() with
    track_running_stats=False so PyTorch normalizes on transient batch moments while
    leaving persistent buffers untouched. When batch_size == 1 (per-batch variance is
    undefined), modules switch to eval() with track_running_stats=True so stored source
    running moments are used read-only.
    """
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            if use_batch_stats and batch_size >= 2:
                mod.train()
                mod.track_running_stats = False
            else:
                mod.eval()
                mod.track_running_stats = True


@dataclass
class StepStats:
    """Per-step execution telemetry aggregated over an online stream.

    - forwards: total image-level forward passes executed across sub-calls.
    - backwards: total active loss-contributing sample-backwards executed across
      ``.backward()`` calls (e.g., batch size for Tent/CoTTA, ``idx_active`` for
      EATA when a backward step runs, and ``n_act + n_act2`` for SAR across SAM
      Step 1 and Step 2).
    - active_samples: samples selected for adaptation before second-step checks.
    - resets: collapse/state resets triggered during the stream.
    """

    forwards: int = 0
    backwards: int = 0
    active_samples: int = 0
    resets: int = 0


class BaseTTAAdapter:
    name: str = "Base"

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        raise NotImplementedError

    def reset(self) -> None:
        pass


class SourceAdapter(BaseTTAAdapter):
    name = "Source"

    def __init__(self, base_model: nn.Module) -> None:
        self.model = copy.deepcopy(base_model)
        self.model.eval()
        self.model.requires_grad_(False)
        self.trainable_param_count = 0

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        with torch.no_grad():
            logits = self.model(x)
        return logits, StepStats(forwards=x.shape[0], backwards=0, active_samples=0)


class BNAdaptAdapter(BaseTTAAdapter):
    name = "BN-Adapt"

    def __init__(self, base_model: nn.Module) -> None:
        self.base_state = copy.deepcopy(base_model.state_dict())
        self.model = copy.deepcopy(base_model)
        self.model.requires_grad_(False)
        self.trainable_param_count = 0

    def reset(self) -> None:
        self.model.load_state_dict(copy.deepcopy(self.base_state))

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        _set_bn_mode(self.model, batch_size=x.shape[0], use_batch_stats=True)
        with torch.no_grad():
            logits = self.model(x)
        return logits, StepStats(forwards=x.shape[0], backwards=0, active_samples=0)


class TentAdapter(BaseTTAAdapter):
    name = "Tent"

    def __init__(self, base_model: nn.Module, *, lr: float = 1e-3) -> None:
        self.base_state = copy.deepcopy(base_model.state_dict())
        self.lr = lr
        self.model = copy.deepcopy(base_model)
        self.params = _collect_bn_params(self.model)
        self.trainable_param_count = sum(p.numel() for p in self.params)
        self.opt = torch.optim.Adam(self.params, lr=self.lr)

    def reset(self) -> None:
        self.model.load_state_dict(copy.deepcopy(self.base_state))
        self.params = _collect_bn_params(self.model)
        self.opt = torch.optim.Adam(self.params, lr=self.lr)

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        _set_bn_mode(self.model, batch_size=x.shape[0], use_batch_stats=True)
        self.opt.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=1).mean()
        entropy.backward()
        self.opt.step()
        return logits.detach(), StepStats(
            forwards=x.shape[0], backwards=x.shape[0], active_samples=x.shape[0]
        )


def compute_eata_fishers(
    base_model: nn.Module,
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[nn.Parameter, torch.Tensor] | dict[str, torch.Tensor]:
    """Estimate diagonal Fisher importance on ID training images using model pseudo-labels (EATA Sec. 4.2)."""
    train_ds = build_clean_cifar10_dataset("train", data_root)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_ds), size=min(n_samples, len(train_ds)), replace=False)
    loader = DataLoader(Subset(train_ds, idx.tolist()), batch_size=64, shuffle=False)

    m = copy.deepcopy(base_model)
    m.eval()
    bn_params = _collect_bn_params(m)
    named_bn = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    fishers: dict[str, torch.Tensor] = {n: torch.zeros_like(p.data) for n, p in named_bn}
    criterion = nn.CrossEntropyLoss()

    for x, _ in loader:
        m.zero_grad()
        logits = m(x)
        pseudo_targets = logits.argmax(dim=1)
        loss = criterion(logits, pseudo_targets)
        loss.backward()
        for n, p in named_bn:
            if p.grad is not None:
                fishers[n] += (p.grad.detach() ** 2) * x.shape[0]
    for n in fishers:
        fishers[n] /= float(len(idx))
    del bn_params
    return fishers


class EATAAdapter(BaseTTAAdapter):
    name = "EATA"

    def __init__(
        self,
        base_model: nn.Module,
        fishers: dict[str, torch.Tensor],
        *,
        lr: float = 1e-3,
        e_margin: float = 0.4 * math.log(10),
        d_margin: float = 0.4,
        fisher_alpha: float = 2000.0,
    ) -> None:
        self.base_state = copy.deepcopy(base_model.state_dict())
        self.fishers = {k: v.clone() for k, v in fishers.items()}
        self.lr = lr
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.fisher_alpha = fisher_alpha
        self._init_model_and_opt()

    def _init_model_and_opt(self) -> None:
        self.model = copy.deepcopy_base = copy.deepcopy(load_model_placeholder := None) if False else None
        # initialized explicitly below

    @classmethod
    def from_base(
        cls,
        base_model: nn.Module,
        fishers: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> "EATAAdapter":
        inst = object.__new__(cls)
        inst.base_model_ref = base_model
        inst.base_state = copy.deepcopy(base_model.state_dict())
        inst.fishers = {k: v.clone() for k, v in fishers.items()}
        inst.lr = kwargs.get("lr", 1e-3)
        inst.e_margin = kwargs.get("e_margin", 0.4 * math.log(10))
        inst.d_margin = kwargs.get("d_margin", 0.4)
        inst.fisher_alpha = kwargs.get("fisher_alpha", 2000.0)
        inst.reset()
        return inst

    def reset(self) -> None:
        self.model = copy.deepcopy(self.base_model_ref)
        self.model.load_state_dict(copy.deepcopy(self.base_state))
        _collect_bn_params(self.model)
        self.named_bn = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.init_bn = {n: p.detach().clone() for n, p in self.named_bn}
        self.trainable_param_count = sum(p.numel() for _, p in self.named_bn)
        self.opt = torch.optim.Adam([p for _, p in self.named_bn], lr=self.lr)
        self.current_model_probs: torch.Tensor | None = None

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        _set_bn_mode(self.model, batch_size=x.shape[0], use_batch_stats=True)
        self.opt.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=1)

        mask_ent = ent < self.e_margin
        idx_ent = torch.where(mask_ent)[0]
        if idx_ent.numel() == 0:
            return logits.detach(), StepStats(forwards=x.shape[0], backwards=0, active_samples=0)

        probs_ent = probs[idx_ent]
        if self.current_model_probs is not None:
            cos = F.cosine_similarity(
                self.current_model_probs.unsqueeze(0), probs_ent.detach(), dim=1
            )
            mask_div = torch.abs(cos) < self.d_margin
            idx_active = idx_ent[mask_div]
        else:
            idx_active = idx_ent

        if idx_active.numel() == 0:
            # Update EMA lightly with reliable probabilities without gradient step
            mean_rel = probs_ent.detach().mean(dim=0)
            self.current_model_probs = (
                mean_rel
                if self.current_model_probs is None
                else 0.9 * self.current_model_probs + 0.1 * mean_rel
            )
            return logits.detach(), StepStats(forwards=x.shape[0], backwards=0, active_samples=0)

        active_ent = ent[idx_active]
        coeff = 1.0 / torch.exp(active_ent.detach() - self.e_margin)
        loss = (active_ent * coeff).mean()
        if self.fishers:
            ewc = 0.0
            for n, p in self.named_bn:
                if n in self.fishers:
                    ewc = ewc + (self.fishers[n] * ((p - self.init_bn[n]) ** 2)).sum()
            loss = loss + self.fisher_alpha * ewc

        loss.backward()
        self.opt.step()

        mean_act = probs[idx_active].detach().mean(dim=0)
        self.current_model_probs = (
            mean_act
            if self.current_model_probs is None
            else 0.9 * self.current_model_probs + 0.1 * mean_act
        )
        return logits.detach(), StepStats(
            forwards=x.shape[0], backwards=int(idx_active.numel()), active_samples=int(idx_active.numel())
        )


class SARAdapter(BaseTTAAdapter):
    name = "SAR"

    def __init__(
        self,
        base_model: nn.Module,
        *,
        lr: float = 1e-3,
        rho: float = 0.05,
        e_margin: float = 0.4 * math.log(10),
        reset_constant_em: float = 0.03,
    ) -> None:
        self.base_model_ref = base_model
        self.base_state = copy.deepcopy(base_model.state_dict())
        self.lr = lr
        self.rho = rho
        self.e_margin = e_margin
        self.reset_constant_em = reset_constant_em
        self.reset()

    def reset(self) -> None:
        self.model = copy.deepcopy(self.base_model_ref)
        self.model.load_state_dict(copy.deepcopy(self.base_state))
        self.params = _collect_bn_params(self.model, freeze_layer3=True)
        self.trainable_param_count = sum(p.numel() for p in self.params)
        self.opt = torch.optim.SGD(self.params, lr=self.lr, momentum=0.9)
        self.ema_entropy: float | None = None

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        _set_bn_mode(self.model, batch_size=x.shape[0], use_batch_stats=True)
        self.opt.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=1)
        active = ent < self.e_margin
        n_act = int(active.sum().item())
        if n_act == 0:
            return logits.detach(), StepStats(forwards=x.shape[0], backwards=0, active_samples=0)

        # First step of SAM on reliable subset
        loss1 = ent[active].mean()
        loss1.backward()

        grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        grad_norm = torch.norm(torch.stack([torch.norm(g, p=2) for g in grads]), p=2) + 1e-12
        eps_list = [self.rho * g / grad_norm for g in grads]
        with torch.no_grad():
            for p, e in zip(self.params, eps_list):
                p.add_(e)

        # Second forward/backward at perturbed weights Theta + eps_hat.
        # Guard n_act == 1: when x.shape[0] >= 2 leaves only one surviving sample, BN batch
        # variance over x[active] is undefined while train() and track_running_stats=False.
        # Re-applying _set_bn_mode(..., batch_size=n_act) switches to read-only stored source
        # running moments (the same BS=1 rule used across all adapters), while preserving n_act >= 2.
        _set_bn_mode(self.model, batch_size=n_act, use_batch_stats=True)
        self.opt.zero_grad()
        logits2 = self.model(x[active])
        probs2 = F.softmax(logits2, dim=1)
        ent2 = -(probs2 * torch.log(probs2.clamp(min=1e-12))).sum(dim=1)
        mask2 = ent2 < self.e_margin
        n_act2 = int(mask2.sum().item())
        resets = 0

        if n_act2 > 0:
            loss2 = ent2[mask2].mean()
            loss2.backward()
            with torch.no_grad():
                for p, e in zip(self.params, eps_list):
                    p.sub_(e)
            self.opt.step()

            em_val = float(loss2.detach().item())
            self.ema_entropy = em_val if self.ema_entropy is None else 0.9 * self.ema_entropy + 0.1 * em_val
            if self.ema_entropy < self.reset_constant_em:
                self.reset()
                resets = 1
        else:
            with torch.no_grad():
                for p, e in zip(self.params, eps_list):
                    p.sub_(e)

        return logits.detach(), StepStats(
            forwards=x.shape[0] + n_act,
            backwards=n_act + n_act2,
            active_samples=n_act,
            resets=resets,
        )


class CoTTAAdapter(BaseTTAAdapter):
    name = "CoTTA"

    def __init__(
        self,
        base_model: nn.Module,
        *,
        lr: float = 1e-4,
        ema_alpha: float = 0.999,
        rst_prob: float = 0.01,
        ap_thresh: float = 0.92,
        n_aug: int = 4,
    ) -> None:
        self.base_model_ref = base_model
        self.base_state = copy.deepcopy(base_model.state_dict())
        self.lr = lr
        self.ema_alpha = ema_alpha
        self.rst_prob = rst_prob
        self.ap_thresh = ap_thresh
        self.n_aug = n_aug
        self.reset()

    def reset(self) -> None:
        self.model = copy.deepcopy(self.base_model_ref)
        self.model.load_state_dict(copy.deepcopy(self.base_state))
        self.model_anchor = copy.deepcopy(self.model)
        self.model_anchor.eval()
        self.model_anchor.requires_grad_(False)
        self.model_ema = copy.deepcopy(self.model)
        self.model_ema.eval()
        self.model_ema.requires_grad_(False)
        self.model.requires_grad_(True)
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.trainable_param_count = sum(p.numel() for p in self.trainable_params)
        self.opt = torch.optim.Adam(self.trainable_params, lr=self.lr)

    @staticmethod
    def _augment_views(x: torch.Tensor, n_aug: int) -> list[torch.Tensor]:
        views = [x, torch.flip(x, dims=[3])]
        if n_aug >= 3:
            views.append(torch.roll(x, shifts=2, dims=2))
        if n_aug >= 4:
            views.append(torch.roll(torch.flip(x, dims=[3]), shifts=-2, dims=3))
        return views[:n_aug]

    def predict_and_adapt(self, x: torch.Tensor) -> tuple[torch.Tensor, StepStats]:
        batch_size = x.shape[0]
        _set_bn_mode(self.model, batch_size=batch_size, use_batch_stats=True)
        _set_bn_mode(self.model_ema, batch_size=batch_size, use_batch_stats=True)
        _set_bn_mode(self.model_anchor, batch_size=batch_size, use_batch_stats=False)

        with torch.no_grad():
            anchor_probs = F.softmax(self.model_anchor(x), dim=1)
            n_fwd_anchor = batch_size
            anchor_conf = anchor_probs.max(dim=1).values.mean().item()

            teacher_logits_std = self.model_ema(x)
            n_fwd_teacher_std = batch_size
            teacher_probs_std = F.softmax(teacher_logits_std, dim=1)

            if anchor_conf < self.ap_thresh:
                views = self._augment_views(x, self.n_aug)
                # Reuse teacher_logits_std for the identity view (views[0] is x) so
                # model_ema(x) runs once instead of twice while keeping identical targets.
                reused_identity = False
                view_probs: list[torch.Tensor] = []
                n_fwd_aug = 0
                for v in views:
                    if not reused_identity and v is x:
                        view_probs.append(teacher_probs_std)
                        reused_identity = True
                    else:
                        view_probs.append(F.softmax(self.model_ema(v), dim=1))
                        n_fwd_aug += batch_size
                teacher_probs = sum(view_probs) / float(len(views))
            else:
                teacher_probs = teacher_probs_std
                n_fwd_aug = 0

        self.opt.zero_grad()
        student_logits = self.model(x)
        n_fwd_student = batch_size
        student_log_probs = F.log_softmax(student_logits, dim=1)
        loss = -(teacher_probs * student_log_probs).sum(dim=1).mean()
        loss.backward()
        self.opt.step()

        # EMA teacher update + stochastic weight restoration
        with torch.no_grad():
            for p_ema, p_s in zip(self.model_ema.parameters(), self.model.parameters()):
                p_ema.data.mul_(self.ema_alpha).add_(p_s.data, alpha=1.0 - self.ema_alpha)
            for (nm, p_s), (_, p0) in zip(self.model.named_parameters(), self.model_anchor.named_parameters()):
                if p_s.requires_grad:
                    mask = (torch.rand_like(p_s.data) < self.rst_prob)
                    p_s.data = torch.where(mask, p0.data, p_s.data)

        total_forwards = n_fwd_anchor + n_fwd_teacher_std + n_fwd_aug + n_fwd_student
        return teacher_logits_std.detach(), StepStats(
            forwards=total_forwards,
            backwards=batch_size,
            active_samples=batch_size,
        )


def evaluate_stream_online(
    adapter: BaseTTAAdapter,
    x_stream: torch.Tensor,
    y_stream: torch.Tensor,
    *,
    batch_size: int = 64,
    reset_before: bool = True,
) -> dict[str, Any]:
    """Strict prequential online evaluation: predict -> accumulate logits/y -> adapt strictly label-free."""
    if reset_before:
        adapter.reset()
    n = x_stream.shape[0]
    logits_all: list[torch.Tensor] = []
    stats_total = StepStats()
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        xb = x_stream[start : start + batch_size]
        logits_b, st = adapter.predict_and_adapt(xb)
        logits_all.append(logits_b.cpu())
        stats_total.forwards += st.forwards
        stats_total.backwards += st.backwards
        stats_total.active_samples += st.active_samples
        stats_total.resets += st.resets
    elapsed = time.perf_counter() - t0
    all_logits = torch.cat(logits_all, dim=0)
    metrics = compute_classification_and_calibration(all_logits, y_stream)
    metrics.update({
        "n_samples": int(n),
        "batch_size": int(batch_size),
        "elapsed_s": round(elapsed, 4),
        "ms_per_image": round((elapsed / max(n, 1)) * 1000.0, 3),
        "forwards": stats_total.forwards,
        "backwards": stats_total.backwards,
        "active_samples": stats_total.active_samples,
        "resets": stats_total.resets,
        "peak_rss_mb": get_rss_mb(),
    })
    return metrics


def make_adapter(method: str, base_model: nn.Module, fishers: dict[str, torch.Tensor] | None = None) -> BaseTTAAdapter:
    if method == "Source":
        return SourceAdapter(base_model)
    if method == "BN-Adapt":
        return BNAdaptAdapter(base_model)
    if method == "Tent":
        return TentAdapter(base_model, lr=1e-3)
    if method == "EATA":
        if fishers is None:
            raise ValueError("EATA requires precomputed Fisher matrix.")
        return EATAAdapter.from_base(base_model, fishers, lr=1e-3, d_margin=0.4, fisher_alpha=2000.0)
    if method == "SAR":
        return SARAdapter(base_model, lr=1e-3, rho=0.05)
    if method == "CoTTA":
        return CoTTAAdapter(base_model, lr=1e-4, n_aug=4)
    raise ValueError(f"Unknown TTA method: {method}")


def _run_clean_verification_preset(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    max_samples = int(config.get("n_samples", 10000))
    batch_size = int(config.get("batch_size", 128))
    seed_everything(seed)

    base_model = load_source_cifar10_resnet20()
    ds = build_clean_cifar10_dataset("test")
    n = min(max_samples, len(ds))
    loader = DataLoader(Subset(ds, list(range(n))), batch_size=batch_size, shuffle=False)

    adapter = SourceAdapter(base_model)
    logits_all, targets_all = [], []
    t0 = time.perf_counter()
    for xb, yb in loader:
        lg, _ = adapter.predict_and_adapt(xb)
        logits_all.append(lg)
        targets_all.append(yb)
    elapsed = time.perf_counter() - t0

    metrics_dict = compute_classification_and_calibration(torch.cat(logits_all), torch.cat(targets_all))
    metrics_dict["n_samples"] = n
    metrics_dict["elapsed_s"] = round(elapsed, 3)
    metrics_dict["ms_per_image"] = round((elapsed / n) * 1000.0, 3)
    metrics_dict["peak_rss_mb"] = get_rss_mb()

    out_json = work_dir / "clean_source_verification.json"
    out_json.write_text(json.dumps(metrics_dict, indent=2))

    return {
        "status": "completed",
        "notes": f"Verified chenyaofo/cifar10_resnet20 on n={n} clean CIFAR-10 test images: Acc={metrics_dict['accuracy']*100:.2f}%, ECE={metrics_dict['ece']:.4f}, NLL={metrics_dict['nll']:.4f}.",
        "metrics": [
            {"metric_name": "clean_accuracy", "metric_value": metrics_dict["accuracy"], "step": 1},
            {"metric_name": "clean_error_pct", "metric_value": metrics_dict["error_pct"], "step": 1},
            {"metric_name": "ece", "metric_value": metrics_dict["ece"], "step": 1},
            {"metric_name": "nll", "metric_value": metrics_dict["nll"], "step": 1},
            {"metric_name": "brier", "metric_value": metrics_dict["brier"], "step": 1},
            {"metric_name": "ms_per_image", "metric_value": metrics_dict["ms_per_image"], "step": 1},
        ],
        "artifacts": [
            {"path": str(out_json), "filename": "clean_source_verification.json", "mime_type": "application/json", "kind": "log"},
        ],
    }
