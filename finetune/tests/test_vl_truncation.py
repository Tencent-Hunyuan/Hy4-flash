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
from PIL import Image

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

    def __init__(self, n_image, n_tail, with_mm_types=True, placeholder_image_tokens=1):
        self.tokenizer = FakeTokenizer()
        self.n_image, self.n_tail, self.with_mm_types = n_image, n_tail, with_mm_types
        self.placeholder_image_tokens = placeholder_image_tokens

    def __call__(self, text, images=None, return_tensors="pt", **kwargs):
        n_image, n_tail = self.n_image, self.n_tail
        if images and images[0].size == (32, 32):  # the dataset's tiny placeholder image
            n_image, n_tail = self.placeholder_image_tokens, 0
        ids = [TEXT_ID, TEXT_ID] + [IMAGE_ID] * n_image + [TEXT_ID] * n_tail
        ids += [train_vl.HY_START_ID, 9, train_vl.HY_MIDDLE_ID, TEXT_ID, train_vl.HY_END_ID]
        out = {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "pixel_values": torch.zeros(n_image * 4, 8),
            "image_grid_thw": torch.tensor([[1, 2, 2 * n_image]]),
        }
        if self.with_mm_types:
            out["mm_token_type_ids"] = (out["input_ids"] == IMAGE_ID).long()
        return out


def _dataset(tmp_path, processor, max_seq_length, images=None):
    if images is None:
        Image.new("RGB", (64, 64)).save(tmp_path / "sample.png")
        images = ("sample.png",)
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({
        "messages": [{"role": "user", "content": "<image>hi"}, {"role": "assistant", "content": "ok"}],
        "images": list(images),
    }) + "\n")
    return train_vl.VLSFTDataset(str(data), processor, max_seq_length=max_seq_length, image_base_dir=str(tmp_path))


def _image_tokens(sample):
    return int((sample["input_ids"] == IMAGE_ID).sum())


@pytest.mark.parametrize("with_mm_types", [True, False])
def test_truncation_through_image_does_not_leave_mismatched_features(tmp_path, with_mm_types):
    ds = _dataset(tmp_path, FakeProcessor(n_image=16, n_tail=4, with_mm_types=with_mm_types), max_seq_length=10)
    sample = ds[0]
    # every image feature row (4 patches per token here) needs its placeholder token
    assert _image_tokens(sample) * 4 == sample["pixel_values"].shape[0]
    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()


@pytest.mark.parametrize(
    "content,images,videos",
    [
        ("<image><image>describe", ["sample.png"], []),
        ("<image>describe", [], []),
        ("describe", ["sample.png"], []),
        ([{"type": "video"}], ["sample.png"], []),
        ("<image><video>compare", ["sample.png"], []),
        ("<video>describe", [], ["a.mp4", "b.mp4"]),
    ],
)
def test_mismatched_media_counts_skip_supervision(tmp_path, content, images, videos):
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=2), max_seq_length=64)
    record = json.loads(ds.data_list[0])
    record["messages"][0]["content"] = content
    record.update(images=images, videos=videos)
    ds.data_list[0] = json.dumps(record)

    sample = ds[0]
    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()
    assert ("pixel_values" in sample) == bool(images or videos)


@pytest.mark.parametrize("image", ["missing.png", "broken.png"])
def test_unreadable_image_does_not_supervise_a_gray_substitute(tmp_path, image):
    (tmp_path / "broken.png").write_bytes(b"not an image")
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=2), max_seq_length=64, images=[image])
    sample = ds[0]

    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()
    assert _image_tokens(sample) == 1
    assert sample["pixel_values"].shape[0] == 4
    assert sample["image_grid_thw"].tolist() == [[1, 2, 2]]


def test_dropped_media_sample_still_carries_an_image(tmp_path):
    """Under ZeRO-3 every rank must run the vision tower, so the placeholder keeps a real image."""
    ds = _dataset(tmp_path, FakeProcessor(n_image=16, n_tail=4), max_seq_length=10)
    sample = ds[0]
    assert _image_tokens(sample) == 1
    assert sample["pixel_values"].shape[0] == 4
    assert sample["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert sample["mm_token_type_ids"].shape == sample["input_ids"].shape
    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()


def test_placeholder_copies_do_not_share_tensors(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=16, n_tail=4), max_seq_length=10)
    first = ds[0]
    first["input_ids"].zero_()
    first["pixel_values"].fill_(1)
    second = ds[0]
    assert _image_tokens(second) == 1
    assert (second["pixel_values"] == 0).all()


def test_placeholder_that_does_not_fit_falls_back_to_text(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=16, n_tail=4, placeholder_image_tokens=12), max_seq_length=10)
    sample = ds[0]
    assert "pixel_values" not in sample
    assert _image_tokens(sample) == 0
    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()


def test_text_only_sample_gets_text_only_placeholder(tmp_path):
    """A text-only sample must not make one rank start running the vision tower."""
    ds = _dataset(tmp_path, FakeProcessor(n_image=0, n_tail=20), max_seq_length=10, images=())
    ds.tokenizer.apply_chat_template = lambda *a, **k: ""  # empty text -> dropped
    sample = ds[0]
    assert "pixel_values" not in sample
    assert (sample["labels"] == train_vl.IGNORE_INDEX).all()


def test_truncating_only_text_keeps_the_image(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=20), max_seq_length=12)
    sample = ds[0]
    assert sample["input_ids"].shape[0] == 12
    assert _image_tokens(sample) == 4
    assert sample["pixel_values"].shape[0] == 16


def test_truncating_the_assistant_end_marker_keeps_answer_labels(tmp_path):
    # 2 text + 4 image + 2 text + 3 header + 1 answer token, then <hy_end>.
    processor = FakeProcessor(n_image=4, n_tail=2)
    full = _dataset(tmp_path, processor, max_seq_length=13)[0]
    cropped = _dataset(tmp_path, processor, max_seq_length=12)[0]

    assert full["labels"][-1].item() == train_vl.HY_END_ID
    assert torch.equal(cropped["input_ids"], full["input_ids"][:-1])
    assert torch.equal(cropped["labels"], full["labels"][:-1])
    assert cropped["labels"][-1].item() == TEXT_ID
    assert (cropped["labels"][:-1] == train_vl.IGNORE_INDEX).all()


def test_short_sample_is_unchanged(tmp_path):
    ds = _dataset(tmp_path, FakeProcessor(n_image=4, n_tail=2), max_seq_length=64)
    sample = ds[0]
    assert _image_tokens(sample) == 4
    assert (sample["labels"] != train_vl.IGNORE_INDEX).sum() == 2  # assistant text + <hy_end>
