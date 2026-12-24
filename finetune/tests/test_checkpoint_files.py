"""Saved checkpoints must keep the config.json written by save_pretrained (PR#7 / Issue #6).

Training disables Engram (engram_layer_ids/ple_layer_ids=None), so the Engram
weights are not saved. If the save callbacks overwrite the checkpoint's
config.json with the base model's (Engram enabled), loading the checkpoint
re-creates the Engram layers with randomly initialized weights. Both callbacks
must therefore copy only the files the checkpoint lacks and never replace the
saved config.json.

Run with:  python -m pytest finetune/tests
"""

import json
import os
import sys
import types

import pytest

pytest.importorskip("transformers")

FINETUNE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_CONFIG = {"model_type": "hy_v4_flash", "text_config": {"engram_layer_ids": [2, 12, 22, 32]}}
TRAINED_CONFIG = {"model_type": "hy_v4_flash", "text_config": {"engram_layer_ids": None}}


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


@pytest.fixture
def dirs(tmp_path):
    base = tmp_path / "base"
    out = tmp_path / "out"
    ckpt = out / "checkpoint-10"
    base.mkdir()
    ckpt.mkdir(parents=True)
    _write_json(base / "config.json", BASE_CONFIG)
    _write_json(base / "tokenizer_config.json", {"tokenizer_class": "TokenizersBackend"})
    (base / "chat_template.jinja").write_text("{{ messages }}")
    # what save_pretrained wrote for the model that was trained (Engram off)
    _write_json(ckpt / "config.json", TRAINED_CONFIG)
    return base, out, ckpt


def _assert_checkpoint(ckpt):
    # the trained config survives: Engram stays disabled on reload
    assert _read_json(ckpt / "config.json") == TRAINED_CONFIG
    # files the checkpoint lacks are still copied
    assert (ckpt / "tokenizer_config.json").is_file()
    assert (ckpt / "chat_template.jinja").is_file()


@pytest.mark.parametrize("explicit_tokenizer", [True, False])
def test_deepspeed_save_callback_keeps_saved_config(dirs, explicit_tokenizer):
    pytest.importorskip("peft")
    sys.path.insert(0, os.path.join(FINETUNE, "deepspeed_support"))
    import train_vl

    base, out, ckpt = dirs
    args = types.SimpleNamespace(
        output_dir=str(out),
        tokenizer_name_or_path=str(base) if explicit_tokenizer else None,
        model_name_or_path=str(out) if explicit_tokenizer else str(base),
    )
    train_vl.CustomSaveCallback().on_save(args, types.SimpleNamespace(global_step=10), None)
    _assert_checkpoint(ckpt)


def test_llama_factory_save_callback_keeps_saved_config(dirs):
    sys.path.insert(0, os.path.join(FINETUNE, "llama_factory_support"))
    import hy_v4_patches

    base, out, ckpt = dirs
    args = types.SimpleNamespace(output_dir=str(out))
    callback = hy_v4_patches.HYV4PatchCallback(tokenizer_dir=str(base))
    callback.on_save(args, types.SimpleNamespace(global_step=10), None)
    _assert_checkpoint(ckpt)


def test_engram_disabled_under_both_field_names():
    """PR 50903 renamed `engram_layer_ids` -> `ple_layer_ids`; every training
    path must disable BOTH, otherwise a new checkpoint keeps the ~59 GiB
    PLE/Engram table enabled (ZeRO-3 all-gather OOM)."""
    sources = [
        os.path.join(FINETUNE, "deepspeed_support", "train_vl.py"),
        os.path.join(FINETUNE, "llama_factory_support", "hy_v4_patches.py"),
        os.path.join(FINETUNE, "ms_swift_support", "hy_v4_flash_swift_patches.py"),
    ]
    for path in sources:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        assert "'engram_layer_ids', 'ple_layer_ids'" in text, path
