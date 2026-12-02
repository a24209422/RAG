import pytest
from PIL import Image

from news_rag.figures.screenshots import VARIANTS, make_screenshot


def _sample(size=(800, 600), mode="RGB"):
    # 漸層讓不同裁切位置的像素不同，種子不同時才比得出差異
    image = Image.new("RGB", size)
    width, height = size
    image.putdata([
        (x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), (x + y) % 256)
        for y in range(height) for x in range(width)
    ])
    return image.convert(mode) if mode != "RGB" else image


@pytest.mark.parametrize("variant", VARIANTS)
def test_same_seed_produces_identical_pixels(variant):
    first = make_screenshot(_sample(), variant, "fig-1")
    second = make_screenshot(_sample(), variant, "fig-1")
    assert first.mode == "RGB"
    assert first.tobytes() == second.tobytes()


def test_crop_differs_between_seed_keys():
    first = make_screenshot(_sample(), "crop", "fig-1")
    second = make_screenshot(_sample(), "crop", "fig-2")
    assert first.tobytes() != second.tobytes()


def test_crop_keeps_60_to_80_percent_of_area():
    for index in range(20):
        out = make_screenshot(_sample(), "crop", f"fig-{index}")
        assert 0.60 <= out.width * out.height / (800 * 600) <= 0.80


def test_output_sizes():
    assert make_screenshot(_sample(), "webpage", "x").width == 1280
    assert make_screenshot(_sample(), "phone", "x").width == 1080
    assert make_screenshot(_sample(), "video", "x").size == (1920, 1080)
    assert max(make_screenshot(_sample(), "recompress", "x").size) == 640


def test_transparent_png_is_composited_on_white():
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    out = make_screenshot(rgba, "crop", "x")
    assert out.getpixel((out.width // 2, out.height // 2)) == (255, 255, 255)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("size", [(50, 10), (10, 50), (4000, 300)])
def test_tiny_and_extreme_aspect_images(variant, size):
    out = make_screenshot(_sample(size, "P"), variant, "x")
    assert out.mode == "RGB"
    assert out.width > 0 and out.height > 0
