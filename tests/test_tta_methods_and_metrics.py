import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from tta_benchmark.core import (
    CoTTAAdapter,
    SARAdapter,
    _set_bn_mode,
    compute_classification_and_calibration,
    make_adapter,
)
from tta_benchmark.experiments import _eval_clean_retention, _select_eval_model


def _tiny_cnn() -> nn.Module:
    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer1 = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1, bias=False),
                nn.BatchNorm2d(8),
                nn.ReLU(),
            )
            self.layer3 = nn.Sequential(
                nn.Conv2d(8, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            )
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.layer3(self.layer1(x)))

    return TinyNet()


def _deterministic_bn_net() -> nn.Module:
    """Single-BN CNN whose channel-0 activation controls sample entropy deterministically."""
    net = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10),
    )
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].weight[0, 0, 0, 0] = 1.0  # out ch0 = in ch0
        net[0].weight[1, 1, 0, 0] = 1.0  # out ch1 = in ch1
        net[1].weight.fill_(1.0)
        net[1].bias.zero_()
        net[1].running_mean.zero_()
        net[1].running_var.fill_(1.0)
        net[5].weight.zero_()
        net[5].bias.zero_()
        net[5].weight[0, 0] = 20.0  # positive ch0 -> confident class 0
        net[5].weight[1, 1] = 20.0  # positive ch1 -> confident class 1
    return net


def _snapshot_bn_buffers(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            out[name] = (
                mod.running_mean.detach().clone(),
                mod.running_var.detach().clone(),
                mod.num_batches_tracked.detach().clone() if mod.num_batches_tracked is not None else None,
            )
    return out


def _assert_bn_buffers_unchanged(model: nn.Module, snap: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            rm, rv, nbt = snap[name]
            assert torch.equal(mod.running_mean, rm), f"running_mean changed on {name}"
            assert torch.equal(mod.running_var, rv), f"running_var changed on {name}"
            if nbt is not None and mod.num_batches_tracked is not None:
                assert torch.equal(mod.num_batches_tracked, nbt), f"num_batches_tracked changed on {name}"


def test_metrics_exactness_and_collapse_detection() -> None:
    logits = torch.zeros((4, 10), dtype=torch.float32)
    logits[:, 0] = 10.0  # all predicted class 0 with ~1.0 confidence
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    res = compute_classification_and_calibration(logits, targets, n_bins=15, num_classes=10)
    assert res["accuracy"] == 0.25
    assert res["dominant_pred_ratio"] == 1.0
    assert res["ece"] > 0.70
    assert res["overconf_gap"] > 0.70


def test_all_tta_adapters_step_label_free_and_small_batch() -> None:
    torch.manual_seed(0)
    base = _tiny_cnn()
    fishers = {n: torch.ones_like(p) * 0.01 for n, p in base.named_parameters() if "bn" in n or ".1." in n or ".4." in n}
    for method in ["Source", "BN-Adapt", "Tent", "EATA", "SAR", "CoTTA"]:
        adapter = make_adapter(method, base, fishers=fishers if method == "EATA" else None)
        for bs in (8, 1):
            x = torch.randn(bs, 3, 16, 16)
            logits, st = adapter.predict_and_adapt(x)
            assert logits.shape == (bs, 10)
            assert torch.isfinite(logits).all()
            assert st.forwards >= bs


def test_cotta_forward_counts_low_and_high_confidence_branches() -> None:
    torch.manual_seed(7)
    base = _tiny_cnn()
    x = torch.randn(4, 3, 16, 16)

    # Low-confidence branch (anchor_conf < ap_thresh): 1B anchor + 1B std EMA + 3B aug EMA + 1B student = 6B
    cotta_low = CoTTAAdapter(base, ap_thresh=1.01, n_aug=4)
    counts = {"anchor": 0, "ema": 0, "student": 0}
    h1 = cotta_low.model_anchor.register_forward_hook(lambda m, inp, out: counts.__setitem__("anchor", counts["anchor"] + inp[0].shape[0]))
    h2 = cotta_low.model_ema.register_forward_hook(lambda m, inp, out: counts.__setitem__("ema", counts["ema"] + inp[0].shape[0]))
    h3 = cotta_low.model.register_forward_hook(lambda m, inp, out: counts.__setitem__("student", counts["student"] + inp[0].shape[0]))
    try:
        logits_low, st_low = cotta_low.predict_and_adapt(x)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    assert logits_low.shape == (4, 10)
    assert counts == {"anchor": 4, "ema": 16, "student": 4}  # 16 = 4 (std) + 12 (3 non-identity views)
    assert st_low.forwards == 24  # 6 * B
    assert st_low.backwards == 4
    assert st_low.active_samples == 4

    # High-confidence branch (anchor_conf >= ap_thresh): 1B anchor + 1B std EMA + 0 aug + 1B student = 3B
    cotta_high = CoTTAAdapter(base, ap_thresh=0.0, n_aug=4)
    counts = {"anchor": 0, "ema": 0, "student": 0}
    h1 = cotta_high.model_anchor.register_forward_hook(lambda m, inp, out: counts.__setitem__("anchor", counts["anchor"] + inp[0].shape[0]))
    h2 = cotta_high.model_ema.register_forward_hook(lambda m, inp, out: counts.__setitem__("ema", counts["ema"] + inp[0].shape[0]))
    h3 = cotta_high.model.register_forward_hook(lambda m, inp, out: counts.__setitem__("student", counts["student"] + inp[0].shape[0]))
    try:
        logits_high, st_high = cotta_high.predict_and_adapt(x)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    assert logits_high.shape == (4, 10)
    assert counts == {"anchor": 4, "ema": 4, "student": 4}
    assert st_high.forwards == 12  # 3 * B
    assert st_high.backwards == 4
    assert st_high.active_samples == 4


def test_cotta_numerical_equivalence_and_returned_logits() -> None:
    torch.manual_seed(11)
    base = _tiny_cnn()
    x = torch.randn(6, 3, 16, 16)

    # Optimized implementation
    opt_adapter = CoTTAAdapter(base, ap_thresh=1.01, n_aug=4)
    # Reference pre-optimization implementation logic on an identical copy
    ref_adapter = copy.deepcopy(opt_adapter)

    # Execute pre-optimization CoTTA step explicitly with identical RNG state for restoration
    _set_bn_mode(ref_adapter.model, batch_size=x.shape[0], use_batch_stats=True)
    _set_bn_mode(ref_adapter.model_ema, batch_size=x.shape[0], use_batch_stats=True)
    _set_bn_mode(ref_adapter.model_anchor, batch_size=x.shape[0], use_batch_stats=False)
    with torch.no_grad():
        anchor_probs = F.softmax(ref_adapter.model_anchor(x), dim=1)
        assert anchor_probs.max(dim=1).values.mean().item() < ref_adapter.ap_thresh
        ref_teacher_logits_std = ref_adapter.model_ema(x)
        views = ref_adapter._augment_views(x, ref_adapter.n_aug)
        ref_teacher_probs = sum(F.softmax(ref_adapter.model_ema(v), dim=1) for v in views) / float(len(views))

    # Compare adaptation target before student step using a temporary gradient check
    ref_adapter.opt.zero_grad()
    ref_student_logits = ref_adapter.model(x)
    ref_loss = -(ref_teacher_probs * F.log_softmax(ref_student_logits, dim=1)).sum(dim=1).mean()
    ref_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in ref_adapter.trainable_params]
    ref_adapter.opt.step()

    torch.manual_seed(12345)
    with torch.no_grad():
        for p_ema, p_s in zip(ref_adapter.model_ema.parameters(), ref_adapter.model.parameters()):
            p_ema.data.mul_(ref_adapter.ema_alpha).add_(p_s.data, alpha=1.0 - ref_adapter.ema_alpha)
        for (_, p_s), (_, p0) in zip(ref_adapter.model.named_parameters(), ref_adapter.model_anchor.named_parameters()):
            if p_s.requires_grad:
                mask = torch.rand_like(p_s.data) < ref_adapter.rst_prob
                p_s.data = torch.where(mask, p0.data, p_s.data)

    # Reset RNG to exact same seed before stochastic restoration (earlier steps use no RNG)
    torch.manual_seed(12345)
    opt_ret_logits, opt_stats = opt_adapter.predict_and_adapt(x)
    assert opt_stats.forwards == 6 * x.shape[0]

    # Verify returned evaluation logits are identical
    assert torch.max(torch.abs(opt_ret_logits - ref_teacher_logits_std)).item() == 0.0
    # Verify student and EMA teacher weights after step match identically (proving identical adaptation targets)
    for (n1, p1), (n2, p2) in zip(opt_adapter.model.named_parameters(), ref_adapter.model.named_parameters()):
        assert n1 == n2
        assert torch.max(torch.abs(p1.data - p2.data)).item() == 0.0
    for (n1, p1), (n2, p2) in zip(opt_adapter.model_ema.named_parameters(), ref_adapter.model_ema.named_parameters()):
        assert n1 == n2
        assert torch.max(torch.abs(p1.data - p2.data)).item() == 0.0
    assert ref_grads  # sanity check gradients flowed


def test_clean_retention_uses_ema_for_cotta_and_preserves_state() -> None:
    torch.manual_seed(21)
    base = _tiny_cnn()
    fishers = {n: torch.ones_like(p) * 0.01 for n, p in base.named_parameters() if "bn" in n or ".1." in n or ".4." in n}
    x_clean = torch.randn(12, 3, 16, 16)
    y_clean = torch.randint(0, 10, (12,))

    # 1. CoTTA: make student diverge from EMA teacher intentionally
    cotta = make_adapter("CoTTA", base)
    with torch.no_grad():
        for p in cotta.model.parameters():
            p.zero_()
    # Put student & EMA into train BN mode as OOD step does
    _set_bn_mode(cotta.model, batch_size=8, use_batch_stats=True)
    _set_bn_mode(cotta.model_ema, batch_size=8, use_batch_stats=True)

    cotta_calls = {"student": 0, "ema": 0, "anchor": 0}
    grad_flags: list[bool] = []
    h_s = cotta.model.register_forward_hook(lambda m, i, o: cotta_calls.__setitem__("student", cotta_calls["student"] + 1))
    h_e = cotta.model_ema.register_forward_hook(
        lambda m, i, o: (
            cotta_calls.__setitem__("ema", cotta_calls["ema"] + 1)
            or grad_flags.append(torch.is_grad_enabled())
        )
    )
    h_a = cotta.model_anchor.register_forward_hook(lambda m, i, o: cotta_calls.__setitem__("anchor", cotta_calls["anchor"] + 1))

    before_s = [p.detach().clone() for p in cotta.model.parameters()]
    before_e = [p.detach().clone() for p in cotta.model_ema.parameters()]
    before_bn_e = _snapshot_bn_buffers(cotta.model_ema)
    try:
        res = _eval_clean_retention(cotta, x_clean, y_clean, batch_size=6)
    finally:
        h_s.remove()
        h_e.remove()
        h_a.remove()

    assert _select_eval_model(cotta) is cotta.model_ema
    assert cotta_calls == {"student": 0, "ema": 2, "anchor": 0}
    assert grad_flags and all(not g for g in grad_flags)
    for mod in cotta.model_ema.modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert not mod.training
            assert mod.track_running_stats is True
    for p0, p1 in zip(before_s, cotta.model.parameters()):
        assert torch.equal(p0, p1)
    for p0, p1 in zip(before_e, cotta.model_ema.parameters()):
        assert torch.equal(p0, p1)
    _assert_bn_buffers_unchanged(cotta.model_ema, before_bn_e)

    # Confirm returned metric matches model_ema rather than corrupted zeroed student
    cotta.model_ema.eval()
    with torch.no_grad():
        direct_ema = compute_classification_and_calibration(cotta.model_ema(x_clean), y_clean)
    assert abs(res["accuracy"] - direct_ema["accuracy"]) < 1e-12
    assert abs(res["ece"] - direct_ema["ece"]) < 1e-12

    # 2. Other adapters must continue evaluating adapter.model under no_grad with weights frozen
    for method in ["Source", "BN-Adapt", "Tent", "EATA", "SAR"]:
        adapter = make_adapter(method, base, fishers=fishers if method == "EATA" else None)
        _set_bn_mode(adapter.model, batch_size=8, use_batch_stats=(method != "Source"))
        grad_seen: list[bool] = []
        called = {"n": 0}
        hk = adapter.model.register_forward_hook(
            lambda m, i, o: called.__setitem__("n", called["n"] + 1) or grad_seen.append(torch.is_grad_enabled())
        )
        params_before = [p.detach().clone() for p in adapter.model.parameters()]
        bn_before = _snapshot_bn_buffers(adapter.model)
        try:
            _eval_clean_retention(adapter, x_clean, y_clean, batch_size=6)
        finally:
            hk.remove()
        assert _select_eval_model(adapter) is adapter.model
        assert called["n"] == 2
        assert all(not g for g in grad_seen)
        for p0, p1 in zip(params_before, adapter.model.parameters()):
            assert torch.equal(p0, p1)
        _assert_bn_buffers_unchanged(adapter.model, bn_before)


def test_sar_single_survivor_zero_and_multi_survivor_paths() -> None:
    x_single = torch.zeros(4, 3, 4, 4)
    x_single[0, 0] = 4.0  # ch0 > 0 on sample 0 only -> n_act = 1

    # 1. Single surviving sample with Step-2 survival (n_act == 1, mask2.sum() == 1)
    net_single = _deterministic_bn_net()
    sar_single = SARAdapter(net_single, reset_constant_em=0.03)
    bn_mode_in_step2: list[tuple[bool, bool, int]] = []

    def _spy(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        bn = mod[1]
        bn_mode_in_step2.append((bn.training, bn.track_running_stats, inp[0].shape[0]))

    hook = sar_single.model.register_forward_hook(_spy)
    bn_before = _snapshot_bn_buffers(sar_single.model)
    try:
        logits1, st1 = sar_single.predict_and_adapt(x_single)
    finally:
        hook.remove()

    assert logits1.shape == (4, 10)
    assert torch.isfinite(logits1).all()
    assert st1.active_samples == 1
    assert st1.forwards == 5  # 4 (Step 1) + 1 (Step 2)
    assert st1.backwards == 2  # 1 (Step 1) + 1 (Step 2)
    # Step 1 ran on B=4 with batch stats; Step 2 ran on n_act=1 with eval() + stored source stats
    assert bn_mode_in_step2 == [(True, False, 4), (False, True, 1)]
    _assert_bn_buffers_unchanged(sar_single.model, bn_before)

    # 2. Single surviving sample where Step 2 filters out (n_act == 1, mask2.sum() == 0)
    net_single_skip = _deterministic_bn_net()
    with torch.no_grad():
        net_single_skip[5].weight[0, 0] = 2.5  # ent ~ 0.54 < 0.921 so Step 1 activates & Step-1 grad flips BN gamma under rho=2.0
    sar_single_skip = SARAdapter(net_single_skip, rho=2.0, reset_constant_em=0.03)
    params_single_skip_before = [p.detach().clone() for p in sar_single_skip.model.parameters()]
    logits1s, st1s = sar_single_skip.predict_and_adapt(x_single)
    assert torch.isfinite(logits1s).all()
    assert st1s.active_samples == 1
    assert st1s.forwards == 5  # 4 (Step 1) + 1 (Step 2)
    assert st1s.backwards == 1  # 1 (Step 1) + 0 (Step 2 skipped)
    for p0, p1 in zip(params_single_skip_before, sar_single_skip.model.parameters()):
        assert torch.allclose(p0, p1, atol=1e-6)  # +eps/-eps restored without opt.step()

    # 3. Zero surviving samples (n_act == 0 with B == 4): early return with zero backward passes
    net_zero = _deterministic_bn_net()
    with torch.no_grad():
        net_zero[5].weight.zero_()
    sar_zero = SARAdapter(net_zero, reset_constant_em=0.03)
    params_before = [p.detach().clone() for p in sar_zero.model.parameters()]
    logits0, st0 = sar_zero.predict_and_adapt(x_single)
    assert logits0.shape == (4, 10)
    assert st0.active_samples == 0
    assert st0.forwards == 4
    assert st0.backwards == 0
    for p0, p1 in zip(params_before, sar_zero.model.parameters()):
        assert torch.equal(p0, p1)

    # 4. n_act >= 2 and mask2.sum() == 0: Step 2 collapses to uniform -> Step 2 backward skipped
    net_m0 = _deterministic_bn_net()
    sar_m0 = SARAdapter(net_m0, reset_constant_em=0.03)
    x_m0 = torch.zeros(4, 3, 4, 4)
    x_m0[0, 0] = 4.0
    x_m0[1, 0] = 4.0  # identical active samples have 0 variance in x[active] -> Step 2 ent = ln(10)
    modes_m0: list[tuple[bool, bool, int]] = []
    params_m0_before = [p.detach().clone() for p in sar_m0.model.parameters()]
    hook_m0 = sar_m0.model.register_forward_hook(
        lambda m, inp, out: modes_m0.append((m[1].training, m[1].track_running_stats, inp[0].shape[0]))
    )
    try:
        logits_m0, st_m0 = sar_m0.predict_and_adapt(x_m0)
    finally:
        hook_m0.remove()
    assert torch.isfinite(logits_m0).all()
    assert st_m0.active_samples == 2
    assert st_m0.forwards == 6  # 4 + 2
    assert st_m0.backwards == 2  # 2 (Step 1) + 0 (Step 2 skipped)
    assert modes_m0 == [(True, False, 4), (True, False, 2)]
    for p0, p1 in zip(params_m0_before, sar_m0.model.parameters()):
        assert torch.allclose(p0, p1, atol=1e-6)

    # 5. n_act >= 2 and 0 < mask2.sum() < n_act: partial Step 2 survival (1 of 2 survives)
    net_mp = _deterministic_bn_net()
    sar_mp = SARAdapter(net_mp, reset_constant_em=0.03)
    x_mp = torch.zeros(4, 3, 4, 4)
    x_mp[0, 0] = 10.0
    x_mp[1, 0] = 4.0
    x_mp[2, 0] = -7.0
    x_mp[3, 0] = -7.0  # Step 1 mean=0 -> {0,1} active; Step 2 mean=7 -> only {0} > 7 passes mask2
    logits_mp, st_mp = sar_mp.predict_and_adapt(x_mp)
    assert torch.isfinite(logits_mp).all()
    assert st_mp.active_samples == 2
    assert st_mp.forwards == 6  # 4 + 2
    assert st_mp.backwards == 3  # 2 (Step 1) + 1 (Step 2)

    # 6. n_act >= 2 and mask2.sum() == n_act: all active samples survive Step 2
    net_ma = _deterministic_bn_net()
    sar_ma = SARAdapter(net_ma, reset_constant_em=0.03)
    x_ma = torch.zeros(4, 3, 4, 4)
    x_ma[0, 0] = 10.0  # class 0 via ch0
    x_ma[1, 1] = 10.0  # class 1 via ch1 -> both survive Step 1 & Step 2
    modes_ma: list[tuple[bool, bool, int]] = []
    hook_ma = sar_ma.model.register_forward_hook(
        lambda m, inp, out: modes_ma.append((m[1].training, m[1].track_running_stats, inp[0].shape[0]))
    )
    try:
        logits_ma, st_ma = sar_ma.predict_and_adapt(x_ma)
    finally:
        hook_ma.remove()
    assert torch.isfinite(logits_ma).all()
    assert st_ma.active_samples == 2
    assert st_ma.forwards == 6  # 4 + 2
    assert st_ma.backwards == 4  # 2 (Step 1) + 2 (Step 2)
    assert modes_ma == [(True, False, 4), (True, False, 2)]


def test_other_adapters_backward_telemetry_semantics_preserved() -> None:
    torch.manual_seed(41)
    base = _tiny_cnn()
    fishers = {n: torch.ones_like(p) * 0.01 for n, p in base.named_parameters() if "bn" in n or ".1." in n or ".4." in n}
    x = torch.randn(5, 3, 16, 16)

    _, st_src = make_adapter("Source", base).predict_and_adapt(x)
    _, st_bn = make_adapter("BN-Adapt", base).predict_and_adapt(x)
    _, st_tent = make_adapter("Tent", base).predict_and_adapt(x)
    _, st_eata = make_adapter("EATA", base, fishers=fishers).predict_and_adapt(x)
    _, st_cotta = make_adapter("CoTTA", base).predict_and_adapt(x)

    assert st_src.backwards == 0
    assert st_bn.backwards == 0
    assert st_tent.backwards == 5
    assert st_eata.backwards == st_eata.active_samples <= 5
    assert st_cotta.backwards == 5


def test_batchnorm_modes_and_persistent_buffers_regression() -> None:
    torch.manual_seed(33)
    base = _tiny_cnn()
    fishers = {n: torch.ones_like(p) * 0.01 for n, p in base.named_parameters() if "bn" in n or ".1." in n or ".4." in n}
    x8 = torch.randn(8, 3, 16, 16)
    x1 = torch.randn(1, 3, 16, 16)

    # 1. Persistent running_mean/running_var remain completely unchanged across all adapters at BS=8 and BS=1
    for method in ["Source", "BN-Adapt", "Tent", "EATA", "SAR", "CoTTA"]:
        adapter = make_adapter(method, base, fishers=fishers if method == "EATA" else None)
        snap_m = _snapshot_bn_buffers(adapter.model)
        snap_ema = _snapshot_bn_buffers(adapter.model_ema) if hasattr(adapter, "model_ema") else None
        for xb in (x8, x1):
            adapter.predict_and_adapt(xb)
            _assert_bn_buffers_unchanged(adapter.model, snap_m)
            if snap_ema is not None:
                _assert_bn_buffers_unchanged(adapter.model_ema, snap_ema)

    # 2. Prove BS >= 2 BN-Adapt uses current-batch stats (invariant to stored running_mean),
    # while Source and BS=1 BN-Adapt fallback use stored source running_mean read-only.
    src = make_adapter("Source", base)
    bn_a = make_adapter("BN-Adapt", base)
    bn_b = make_adapter("BN-Adapt", base)
    with torch.no_grad():
        for mod in bn_b.model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_mean.add_(50.0)

    logits_a8, _ = bn_a.predict_and_adapt(x8)
    logits_b8, _ = bn_b.predict_and_adapt(x8)
    assert torch.allclose(logits_a8, logits_b8, atol=1e-6)  # running_mean ignored at BS >= 2

    logits_src1, _ = src.predict_and_adapt(x1)
    logits_a1, _ = bn_a.predict_and_adapt(x1)
    logits_b1, _ = bn_b.predict_and_adapt(x1)
    assert torch.allclose(logits_a1, logits_src1, atol=1e-6)  # BS=1 falls back to stored source stats
    assert not torch.allclose(logits_b1, logits_a1, atol=1e-3)  # BS=1 reads stored running_mean

