"""Check that the hyv4_flash_vl LLaMA-Factory plugin lays out images/videos like chat_template.jinja.

chat_template.jinja renders every image as <hy_image start><hy_image pad><hy_image end>
(and videos with the video start/pad/end tokens); the processor then expands the
single pad token to the per-image token count. Training data built by the plugin
must have the same layout.

Run with:  python -m pytest finetune/llama_factory_support/tests
"""

import os
import sys

import pytest

pytest.importorskip("llamafactory")
torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v4_template  # noqa: E402,F401  (registers hy_v4_flash_vl and the hyv4_flash_vl plugin)
from llamafactory.data.template import TEMPLATES  # noqa: E402

IMG_START = "<｜hy_image▁start:opensource｜>"
IMG_PAD = "<｜hy_image▁pad:opensource｜>"
IMG_END = "<｜hy_image▁end:opensource｜>"
VID_START = "<｜hy_video▁start:opensource｜>"
VID_PAD = "<｜hy_video▁pad:opensource｜>"
VID_END = "<｜hy_video▁end:opensource｜>"

IMAGE_GRID = [1, 4, 6]  # -> (4 // 2) * (6 // 2 + 1) = 8 tokens
VIDEO_GRID = [2, 4, 4]  # -> 2 * (4 // 2) * (4 // 2 + 1) = 12 tokens


class _FakeImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors="pt"):
        return {
            "pixel_values": torch.zeros(len(images), 4),
            "image_grid_thw": torch.tensor([IMAGE_GRID] * len(images)),
        }


class _FakeVideoProcessor:
    merge_size = 2

    def preprocess(self, images=None, videos=None, return_tensors="pt"):
        return self(images=images, videos=videos, return_tensors=return_tensors)

    def __call__(self, images=None, videos=None, return_tensors="pt"):
        return {
            "pixel_values_videos": torch.zeros(len(videos), 4),
            "video_grid_thw": torch.tensor([VIDEO_GRID] * len(videos)),
        }


class _FakeProcessor:
    image_processor = _FakeImageProcessor()
    video_processor = _FakeVideoProcessor()


def _plugin():
    return TEMPLATES["hy_v4_flash_vl"].mm_plugin


def _image():
    return Image.new("RGB", (64, 64))


def test_image_is_wrapped_in_start_end_tokens():
    messages = [{"role": "user", "content": "<image>Describe this image."}]
    out = _plugin().process_messages(messages, [_image()], [], [], _FakeProcessor())
    assert out[0]["content"] == IMG_START + IMG_PAD * 8 + IMG_END + "Describe this image."


def test_two_images_each_wrapped():
    messages = [{"role": "user", "content": "<image>first<image>second"}]
    out = _plugin().process_messages(messages, [_image(), _image()], [], [], _FakeProcessor())
    block = IMG_START + IMG_PAD * 8 + IMG_END
    assert out[0]["content"] == block + "first" + block + "second"


def test_video_is_wrapped_in_start_end_tokens():
    frames = [_image() for _ in range(4)]
    messages = [{"role": "user", "content": "<video>What happens?"}]
    out = _plugin().process_messages(messages, [], [frames], [], _FakeProcessor())
    assert out[0]["content"] == VID_START + VID_PAD * 12 + VID_END + "What happens?"


def test_unexpanded_placeholder_keeps_start_end_tokens():
    # expand_mm_tokens=False (e.g. vLLM inference): the engine's processor expands the
    # single pad token later, so start/end must still be present.
    plugin = _plugin()
    old = plugin.expand_mm_tokens
    plugin.expand_mm_tokens = False
    try:
        messages = [{"role": "user", "content": "<image>hi"}]
        out = plugin.process_messages(messages, [_image()], [], [], _FakeProcessor())
    finally:
        plugin.expand_mm_tokens = old
    assert out[0]["content"] == IMG_START + IMG_PAD + IMG_END + "hi"
