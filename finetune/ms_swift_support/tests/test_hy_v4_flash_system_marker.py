"""Check that the ms-swift hy_v4_flash templates keep the reasoning-mode marker.

chat_template.jinja always ends the leading system turn with the reasoning-mode
marker, after the system prompt when the sample has one. ms-swift replaces
default_system with the sample's (or --system's) system prompt, so the marker
must not live only in default_system.

Run with:  python -m pytest finetune/ms_swift_support/tests

Set HY_V4_FLASH_TOKENIZER_DIR to a Hy4-flash checkpoint (only the tokenizer
files and chat_template.jinja are needed) to also compare against the
official template via apply_chat_template.
"""

import os
import sys
import types

import pytest

pytest.importorskip("swift")
pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v4_flash_swift_patches  # noqa: E402,F401  (registers hy_v4_flash / hy_v4_flash_vl)
from swift.template import get_template  # noqa: E402

START, MIDDLE, END = "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"
MARKER = "<｜reasoning_mode:opensource｜>reasoning_effort:no_think"
THINK = "<think:opensource></think:opensource>"
SPECIALS = [START, MIDDLE, END, "<｜reasoning_mode:opensource｜>", "<think:opensource>", "</think:opensource>",
            "<｜hy_pad:opensource｜>"]

TURN = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "bonjour"}]
TWO_TURNS = [
    {"role": "user", "content": "a"},
    {"role": "assistant", "content": "b"},
    {"role": "user", "content": "c"},
    {"role": "assistant", "content": "d"},
]
CASES = [(None, TURN), ("You are a translator.", TURN), ("Keep it short.", TWO_TURNS)]
IDS = ["no-system", "system", "system-two-turns"]
TEMPLATES = ["hy_v4_flash", "hy_v4_flash_vl"]


def _tiny_tokenizer():
    """Character-level tokenizer with the Hy4 special tokens; no download needed."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = sorted(set("".join(SPECIALS)) | set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:_-?"))
    vocab = {"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=END, pad_token="<｜hy_pad:opensource｜>")
    fast.add_special_tokens({"additional_special_tokens": SPECIALS})
    return fast


def _template(tokenizer, template_type, **kwargs):
    tokenizer.model_info = types.SimpleNamespace(config=None, task_type="causal_lm", max_model_len=4096)
    tokenizer.model_meta = types.SimpleNamespace(is_multimodal=template_type.endswith("_vl"),
                                                 template=template_type)
    template = get_template(tokenizer, template_type=template_type, **kwargs)
    template.set_mode("train")
    return template


def _encode(template, system, messages):
    full = ([{"role": "system", "content": system}] if system is not None else []) + messages
    return template.encode({"messages": full})["input_ids"]


def _expected(system, messages):
    """Format of chat_template.jinja (no tools, reasoning_effort=no_think)."""
    out = START + "system" + MIDDLE + (system or "") + MARKER + END
    for m in messages:
        if m["role"] == "user":
            out += START + "user" + MIDDLE + m["content"] + END
        else:
            out += START + "assistant" + MIDDLE + THINK + m["content"] + END
    return out


@pytest.mark.parametrize("template_type", TEMPLATES)
@pytest.mark.parametrize("system,messages", CASES, ids=IDS)
def test_system_turn_keeps_reasoning_marker(template_type, system, messages):
    tok = _tiny_tokenizer()
    ids = _encode(_template(tok, template_type), system, messages)
    assert tok.decode(ids) == _expected(system, messages)


@pytest.mark.parametrize("template_type", TEMPLATES)
def test_cli_default_system_keeps_reasoning_marker(template_type):
    # `swift sft --system ...` sets the template's default_system.
    tok = _tiny_tokenizer()
    ids = _encode(_template(tok, template_type, default_system="Be brief."), None, TURN)
    assert tok.decode(ids) == _expected("Be brief.", TURN)


@pytest.mark.skipif(not os.environ.get("HY_V4_FLASH_TOKENIZER_DIR"), reason="HY_V4_FLASH_TOKENIZER_DIR not set")
@pytest.mark.parametrize("template_type", TEMPLATES)
@pytest.mark.parametrize("system,messages", CASES, ids=IDS)
def test_matches_chat_template_jinja(template_type, system, messages):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["HY_V4_FLASH_TOKENIZER_DIR"])
    ids = _encode(_template(tok, template_type), system, messages)
    full = ([{"role": "system", "content": system}] if system is not None else []) + messages
    ref = tok.apply_chat_template(full, tokenize=True, return_dict=True, reasoning_effort="no_think")["input_ids"]
    assert list(ids) == list(ref)


HIGH_MARKER = "<｜reasoning_mode:opensource｜>reasoning_effort:high"
COT_TURN = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "<think:opensource>greet back</think:opensource>bonjour"},
]


@pytest.mark.parametrize("template_type", TEMPLATES)
@pytest.mark.parametrize("system", [None, "Be brief."], ids=["no-system", "system"])
def test_reasoning_sample_gets_high_marker_and_one_think_block(template_type, system):
    # chat_template.jinja keeps the reasoning only with reasoning_effort=high,
    # and the turn must not get an extra empty think block in front of it.
    tok = _tiny_tokenizer()
    ids = _encode(_template(tok, template_type), system, COT_TURN)
    expected = (START + "system" + MIDDLE + (system or "") + HIGH_MARKER + END
                + START + "user" + MIDDLE + "hello" + END
                + START + "assistant" + MIDDLE + "<think:opensource>greet back</think:opensource>bonjour" + END)
    assert tok.decode(ids) == expected


@pytest.mark.parametrize("template_type", TEMPLATES)
def test_empty_think_block_keeps_no_think_marker(template_type):
    tok = _tiny_tokenizer()
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": THINK + "bonjour"}]
    ids = _encode(_template(tok, template_type), None, messages)
    assert tok.decode(ids) == _expected(None, TURN)


@pytest.mark.skipif(not os.environ.get("HY_V4_FLASH_TOKENIZER_DIR"), reason="HY_V4_FLASH_TOKENIZER_DIR not set")
@pytest.mark.parametrize("template_type", TEMPLATES)
def test_reasoning_sample_matches_chat_template_jinja(template_type):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["HY_V4_FLASH_TOKENIZER_DIR"])
    ids = _encode(_template(tok, template_type), "Be brief.", COT_TURN)
    full = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "bonjour", "reasoning_content": "greet back"}]
    ref = tok.apply_chat_template(full, tokenize=True, return_dict=True, reasoning_effort="high")["input_ids"]
    assert list(ids) == list(ref)
