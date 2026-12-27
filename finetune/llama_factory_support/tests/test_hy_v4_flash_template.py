"""Check that the hy_v4_flash LLaMA-Factory templates match chat_template.jinja.

Run with:  python -m pytest finetune/llama_factory_support/tests

Set HY_V4_FLASH_TOKENIZER_DIR to a Hy4-flash checkpoint (only the tokenizer
files and chat_template.jinja are needed) to also compare against the
official template via apply_chat_template.
"""

import os
import sys

import pytest

pytest.importorskip("llamafactory")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v4_template  # noqa: E402,F401  (registers hy_v4_flash / hy_v4_flash_vl)
from llamafactory.data.template import get_template_and_fix_tokenizer  # noqa: E402
from llamafactory.hparams import DataArguments  # noqa: E402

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


def _tiny_tokenizer():
    """Character-level tokenizer with the Hy4 special tokens; no download needed."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    chars = sorted(set("".join(SPECIALS)) | set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:_-"))
    vocab = {"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=END, pad_token="<｜hy_pad:opensource｜>")
    fast.add_special_tokens({"additional_special_tokens": SPECIALS})
    return fast


def _render(tokenizer, template_name, messages, system):
    data_args = DataArguments(template=template_name, enable_thinking=False)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    pairs = template.encode_multiturn(tokenizer, messages, system=system)
    return [i for prompt, response in pairs for i in prompt + response]


def _expected(system, messages):
    """Format of chat_template.jinja (no tools, reasoning_effort=no_think)."""
    out = START + "system" + MIDDLE + (system or "") + MARKER + END
    for m in messages:
        if m["role"] == "user":
            out += START + "user" + MIDDLE + m["content"] + END
        else:
            out += START + "assistant" + MIDDLE + THINK + m["content"] + END
    return out


@pytest.mark.parametrize("template_name", ["hy_v4_flash", "hy_v4_flash_vl"])
@pytest.mark.parametrize("system,messages", CASES, ids=IDS)
def test_system_turn_keeps_reasoning_marker(template_name, system, messages):
    tokenizer = _tiny_tokenizer()
    ids = _render(tokenizer, template_name, messages, system)
    assert tokenizer.decode(ids) == _expected(system, messages)


@pytest.mark.skipif(not os.environ.get("HY_V4_FLASH_TOKENIZER_DIR"), reason="HY_V4_FLASH_TOKENIZER_DIR not set")
@pytest.mark.parametrize("system,messages", CASES, ids=IDS)
def test_matches_chat_template_jinja(system, messages):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HY_V4_FLASH_TOKENIZER_DIR"])
    ids = _render(tokenizer, "hy_v4_flash", messages, system)
    full = ([{"role": "system", "content": system}] if system else []) + messages
    ref = tokenizer.apply_chat_template(full, tokenize=True, return_dict=True, reasoning_effort="no_think")["input_ids"]
    assert ids == list(ref)


HIGH_MARKER = "<｜reasoning_mode:opensource｜>reasoning_effort:high"
COT_TURN = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "<think:opensource>greet back</think:opensource>bonjour"},
]


def _render_thinking(tokenizer, template_name, messages, system):
    data_args = DataArguments(template=template_name, enable_thinking=True)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    pairs = template.encode_multiturn(tokenizer, messages, system=system)
    return [i for prompt, response in pairs for i in prompt + response]


@pytest.mark.parametrize("template_name", ["hy_v4_flash", "hy_v4_flash_vl"])
@pytest.mark.parametrize("system", [None, "Be brief."], ids=["no-system", "system"])
def test_reasoning_sample_gets_high_marker(template_name, system):
    # chat_template.jinja keeps the reasoning only with reasoning_effort=high.
    tokenizer = _tiny_tokenizer()
    ids = _render_thinking(tokenizer, template_name, COT_TURN, system)
    expected = (START + "system" + MIDDLE + (system or "") + HIGH_MARKER + END
                + START + "user" + MIDDLE + "hello" + END
                + START + "assistant" + MIDDLE + "<think:opensource>greet back</think:opensource>bonjour" + END)
    assert tokenizer.decode(ids) == expected


@pytest.mark.parametrize("template_name", ["hy_v4_flash", "hy_v4_flash_vl"])
def test_empty_think_block_keeps_no_think_marker(template_name):
    tokenizer = _tiny_tokenizer()
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": THINK + "bonjour"}]
    ids = _render_thinking(tokenizer, template_name, messages, None)
    assert tokenizer.decode(ids) == _expected(None, TURN)


@pytest.mark.skipif(not os.environ.get("HY_V4_FLASH_TOKENIZER_DIR"), reason="HY_V4_FLASH_TOKENIZER_DIR not set")
def test_reasoning_sample_matches_chat_template_jinja():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HY_V4_FLASH_TOKENIZER_DIR"])
    ids = _render_thinking(tokenizer, "hy_v4_flash", COT_TURN, "Be brief.")
    full = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "bonjour", "reasoning_content": "greet back"}]
    ref = tokenizer.apply_chat_template(full, tokenize=True, return_dict=True, reasoning_effort="high")["input_ids"]
    assert ids == list(ref)
