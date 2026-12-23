"""The ZeRO-3 grad-norm skip patch must not turn off gradient clipping.

hy_v4_flash_swift_patches.py replaces DeepSpeedZeroOptimizer_Stage3._get_norm_groups to avoid
the expensive norm computation when max_grad_norm=0. DeepSpeed clips with that
norm, so with max_grad_norm > 0 the real norm has to be kept.

Run with:  python -m pytest finetune/ms_swift_support/tests
"""

import os
import sys

import pytest

pytest.importorskip("swift")
torch = pytest.importorskip("torch")
stage3 = pytest.importorskip("deepspeed.runtime.zero.stage3")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v4_flash_swift_patches  # noqa: E402

Stage3 = stage3.DeepSpeedZeroOptimizer_Stage3


@pytest.fixture
def real_norm_groups(monkeypatch):
    """Stand-in for the real _get_norm_groups (needs a live ZeRO-3 engine)."""
    calls = []

    def _norm_groups(self):
        calls.append(self)
        return [self.fp32_partitioned_groups_flat[0].grad.norm()]

    monkeypatch.setattr(Stage3, "_get_norm_groups", _norm_groups)
    hy_v4_flash_swift_patches._apply_skip_grad_norm_patch()
    return calls


def _optimizer(clip_grad):
    """A Stage3 optimizer with one sub-group whose gradient has L2 norm 10."""
    opt = object.__new__(Stage3)
    opt.clip_grad = clip_grad
    opt.custom_loss_scaler = True
    opt.external_loss_scale = 1.0
    param = torch.nn.Parameter(torch.zeros(4))
    param.grad = torch.full((4,), 5.0)
    opt.fp32_partitioned_groups_flat = [param]
    return opt


def _step_grad_norm(opt):
    # What DeepSpeedZeroOptimizer_Stage3.step() does with the norm (single sub-group).
    total_norm = Stage3._get_norm_groups(opt)[0]
    opt.unscale_and_clip_grads(0, total_norm)
    return float(opt.fp32_partitioned_groups_flat[0].grad.norm())


def test_clipping_still_applies_when_max_grad_norm_set(real_norm_groups):
    opt = _optimizer(clip_grad=1.0)
    assert _step_grad_norm(opt) == pytest.approx(1.0, rel=1e-4)
    assert real_norm_groups == [opt]


def test_norm_skipped_when_clipping_disabled(real_norm_groups):
    opt = _optimizer(clip_grad=0.0)
    assert [float(n) for n in Stage3._get_norm_groups(opt)] == [0.0]
    assert real_norm_groups == []
    assert _step_grad_norm(opt) == pytest.approx(10.0)


def test_patch_is_idempotent(real_norm_groups):
    patched = Stage3._get_norm_groups
    hy_v4_flash_swift_patches._apply_skip_grad_norm_patch()
    assert Stage3._get_norm_groups is patched
