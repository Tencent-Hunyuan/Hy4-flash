"""Check that the hy_v4_flash_vl ms-swift template lays out images/videos like chat_template.jinja.

chat_template.jinja renders every image as <hy_image start><hy_image pad><hy_image end>
(and videos with the video start/pad/end tokens); the processor then expands the
single pad token to the per-image token count. Training samples encoded by the
template must have the same layout.

Run with:  python -m pytest finetune/ms_swift_support/tests
"""

import os
import sys
import types

import pytest

pytest.importorskip("swift")
torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v4_flash_swift_patches  # noqa: E402,F401  (registers hy_v4_flash_vl)
from swift.template import get_template  # noqa: E402

START, MIDDLE, END = "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"
MARKER = "<｜reasoning_mode:opensource｜>reasoning_effort:no_think"
THINK = "<think:opensource></think:opensource>"
IMG_START = "<｜hy_image▁start:opensource｜>"
IMG_PAD = "<｜hy_image▁pad:opensource｜>"
IMG_END = "<｜hy_image▁end:opensource｜>"
VID_START = "<｜hy_video▁start:opensource｜>"
VID_PAD = "<｜hy_video▁pad:opensource｜>"
VID_END = "<｜hy_video▁end:opensource｜>"
SPECIALS = [START, MIDDLE, END, "<｜reasoning_mode:opensource｜>", "<think:opensource>", "</think:opensource>",
            "<｜hy_pad:opensource｜>", IMG_START, IMG_PAD, IMG_END, VID_START, VID_PAD, VID_END]
# Token ids the template hard-codes for the pad tokens (from config.json).
SPECIAL_IDS = {IMG_PAD: 120120, VID_PAD: 120124}

IMAGE_GRID = [1, 4, 6]  # -> (4 // 2) * (6 // 2 + 1) = 8 tokens
VIDEO_GRID = [2, 4, 4]  # -> 2 * (4 // 2) * (4 // 2 + 1) = 12 tokens


class _FakeImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros(len(images), 4), "image_grid_thw": torch.tensor([IMAGE_GRID] * len(images))}


class _FakeVideoProcessor:
    merge_size = 2

    def __call__(self, videos, return_tensors="pt"):
        return {"pixel_values_videos": torch.zeros(len(videos), 4),
                "video_grid_thw": torch.tensor([VIDEO_GRID] * len(videos))}


def _tiny_tokenizer():
    """Character-level tokenizer with the Hy4 special tokens; no download needed."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = sorted(set("".join(SPECIALS)) | set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:_-?"))
    vocab = {"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    # The template expands media with hard-coded pad ids, so give the pad tokens those ids.
    vocab.update({tok: idx for tok, idx in SPECIAL_IDS.items()})
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=END, pad_token="<｜hy_pad:opensource｜>")
    fast.add_special_tokens({"additional_special_tokens": SPECIALS})
    return fast


def _template():
    tok = _tiny_tokenizer()
    tok.image_processor = _FakeImageProcessor()
    tok.video_processor = _FakeVideoProcessor()
    tok.model_info = types.SimpleNamespace(config=None, task_type="causal_lm", max_model_len=4096)
    tok.model_meta = types.SimpleNamespace(is_multimodal=True, template="hy_v4_flash_vl")
    template = get_template(tok, template_type="hy_v4_flash_vl")
    template.set_mode("train")
    return tok, template


def _expected(user_content):
    return (START + "system" + MIDDLE + MARKER + END + START + "user" + MIDDLE + user_content + END
            + START + "assistant" + MIDDLE + THINK + "ok" + END)


def _encode(template, content, **media):
    messages = [{"role": "user", "content": content}, {"role": "assistant", "content": "ok"}]
    return template.encode({"messages": messages, **media})


def test_image_is_wrapped_in_start_end_tokens():
    tok, template = _template()
    enc = _encode(template, "<image>Describe.", images=[Image.new("RGB", (64, 64))])
    assert tok.decode(enc["input_ids"]) == _expected(IMG_START + IMG_PAD * 8 + IMG_END + "Describe.")
    # The start/end/pad tokens belong to the prompt and are not trained on.
    media_ids = set(tok.convert_tokens_to_ids([IMG_START, IMG_PAD, IMG_END]))
    assert all(label == -100 for i, label in zip(enc["input_ids"], enc["labels"]) if i in media_ids)


def test_two_images_each_wrapped():
    tok, template = _template()
    images = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
    enc = _encode(template, "<image>a<image>b", images=images)
    block = IMG_START + IMG_PAD * 8 + IMG_END
    assert tok.decode(enc["input_ids"]) == _expected(block + "a" + block + "b")


def test_video_is_wrapped_in_start_end_tokens():
    tok, template = _template()
    enc = _encode(template, "<video>What happens?", videos=["clip.mp4"])
    assert tok.decode(enc["input_ids"]) == _expected(VID_START + VID_PAD * 12 + VID_END + "What happens?")
