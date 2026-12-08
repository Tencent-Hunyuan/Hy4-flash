"""max_seq_length truncation must not cut through image/video tokens.

The model checks that the number of image placeholder tokens equals the
number of image features, so a sample whose image tokens were truncated but
whose pixel_values were kept crashes the forward pass.

Run with:  python -m pytest finetune/tests
"""

import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deepspeed_support"))
import train_vl  # noqa: E402

IMAGE_ID = 120120
TEXT_ID = 7


class FakeTokenizer:
    pad_token_id = 120002
    image_token = "<image_pad>"
    video_token = "<video_pad>"

    def encode(self, text, add_special_tokens=False):
        return [9]

    def convert_tokens_to_ids(self, tok):
        return {"<image_pad>": IMAGE_ID, "<video_pad>": 120124}[tok]

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return "rendered"


class FakeProcessor:
    """Returns a fixed layout: 2 text tokens, n_image image tokens, then text and an assistant turn."""

    def __init__(self, n_image, n_tail, with_mm_types=True):
        self.tokenizer = FakeTokenizer()
        self.n_image, self.n_tail, self.with_mm_types = n_image, n_tail, with_mm_types

    def __call__(self, text, images=None, return_tensors="pt", **kwargs):
        ids = [TEXT_ID, TEXT_ID] + [IMAGE_ID] * self.n_image + [TEXT_ID] * self.n_tail
        ids += [train_vl.HY_START_ID, 9, train_vl.HY_MIDDLE_ID, TEXT_ID, train_vl.HY_END_ID]
        out = {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "pixel_values": torch.zeros(self.n_image * 4, 8),
            "image_grid_thw": torch.tensor([[1, 2, 2 * self.n_image]]),
        }
        if self.with_mm_types:
            out["mm_token_type_ids"] = (out["input_ids"] == IMAGE_ID).long()
        return out


def _dataset(tmp_path, processor, max_seq_length):
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({
        "messages": [{"role": "user", "content": "<image>hi"}, {"role": "assistant", "content": "ok"}],
        "images": ["missing.jpg"],
    }) + "\n")
    return train_vl.VLSFTDataset(str(data), processor, max_seq_length=max_seq_length)


def _image_tokens(sample):
    return int((sample["input_ids"] == IMAGE_ID).sum())


@pytest.mark.parametrize("with_mm_types", [True, False])
def test_truncation_through_image_does_not_leave_mismatched_features(tmp_path, with_mm_types):
    ds = _dataset(tmp_path, FakeProcessor(n_image=16, n_tail=4, with_mm_types=with_mm_types), max_seq_length=10)
    sample = ds[0]
    if "pixel_values" in sample:
        # every image feature row (4 patches per token here) needs its placeholder token
        assert _image_tokens(sample) * 4 == sample["pixel_values"].shape[0]
    else:
        assert _image_tokens(sample) == 0
        assert (sample["labels"] == train_vl.IGNORE_INDEX).all()


def test_truncating_only_text_keeps_the_image(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=20), max_seq_length=12)
    sample = ds[0]
    assert sample["input_ids"].shape[0] == 12
    assert _image_tokens(sample) == 4
    assert sample["pixel_values"].shape[0] == 16


def test_short_sample_is_unchanged(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=2), max_seq_length=64)
    sample = ds[0]
    assert _image_tokens(sample) == 4
    assert (sample["labels"] != train_vl.IGNORE_INDEX).sum() == 2  # assistant text + <hy_end>
