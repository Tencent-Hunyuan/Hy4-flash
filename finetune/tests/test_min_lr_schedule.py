"""--min_lr must set the floor of the cosine_with_min_lr schedule.

train_vl.py turns --min_lr (an absolute learning rate) into the scheduler's
min_lr_rate = min_lr / learning_rate. When --min_lr is not given, the floor
must be learning_rate * 0.01, not a rate of 0.01 / learning_rate, which makes
the learning rate climb to 0.01 during training. Schedulers other than
cosine_with_min_lr do not accept min_lr_rate.

Run with:  python -m pytest finetune/tests
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deepspeed_support"))
import train_vl  # noqa: E402

STEPS = 20


def _args(tmp_path, *extra):
    parser = transformers.HfArgumentParser(train_vl.TrainingArguments)
    (args,) = parser.parse_args_into_dataclasses(
        ["--output_dir", str(tmp_path), "--learning_rate", "1e-5", "--report_to", "none", *extra]
    )
    return args


def _learning_rates(args):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=args.learning_rate)
    scheduler = transformers.get_scheduler(
        args.lr_scheduler_type, optimizer, num_warmup_steps=0, num_training_steps=STEPS,
        scheduler_specific_kwargs=train_vl.build_lr_scheduler_kwargs(args),
    )
    lrs = []
    for _ in range(STEPS):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    lrs.append(scheduler.get_last_lr()[0])
    return lrs


def test_default_min_lr_is_one_percent_of_learning_rate(tmp_path):
    lrs = _learning_rates(_args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr"))
    assert max(lrs) == pytest.approx(1e-5)
    assert lrs[-1] == pytest.approx(1e-7)


def test_explicit_min_lr_is_absolute(tmp_path):
    lrs = _learning_rates(_args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr", "--min_lr", "1e-6"))
    assert max(lrs) == pytest.approx(1e-5)
    assert lrs[-1] == pytest.approx(1e-6)


def test_min_lr_rate_in_lr_scheduler_kwargs_is_kept(tmp_path):
    args = _args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr",
                 "--lr_scheduler_kwargs", '{"min_lr_rate": 0.1}')
    assert _learning_rates(args)[-1] == pytest.approx(1e-6)


@pytest.mark.parametrize("minimum", ["-0.00001", "nan", "inf", "-inf"])
def test_invalid_min_lr_is_rejected_before_scheduling(tmp_path, minimum):
    args = _args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr", f"--min_lr={minimum}")
    with pytest.raises(ValueError, match="min_lr"):
        train_vl.build_lr_scheduler_kwargs(args)


@pytest.mark.parametrize("rate", [float("nan"), float("inf")])
def test_nonfinite_base_rate_with_explicit_floor(tmp_path, rate):
    args = _args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr", "--min_lr", "0")
    args.learning_rate = rate
    with pytest.raises(ValueError, match="learning_rate"):
        train_vl.build_lr_scheduler_kwargs(args)


def test_zero_learning_rate_with_zero_floor_stays_zero(tmp_path):
    args = _args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr", "--min_lr", "0")
    args.learning_rate = 0.0
    assert _learning_rates(args) == [0.0] * (STEPS + 1)


def test_min_lr_above_learning_rate_is_rejected(tmp_path):
    args = _args(tmp_path, "--lr_scheduler_type", "cosine_with_min_lr", "--min_lr", "1e-4")
    with pytest.raises(ValueError, match="min_lr"):
        train_vl.build_lr_scheduler_kwargs(args)


@pytest.mark.parametrize("scheduler", ["linear", "cosine", "constant"])
def test_other_schedulers_get_no_min_lr_rate(tmp_path, scheduler):
    lrs = _learning_rates(_args(tmp_path, "--lr_scheduler_type", scheduler))
    assert max(lrs) == pytest.approx(1e-5)
