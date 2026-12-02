import subprocess
import sys

import pytest
from PIL import Image

from news_rag.figures.embedder import (
    cached_embeddings,
    file_sha256,
    fit_max_pixels,
    peak_memory_mb,
)


class FakeEmbedder:
    def __init__(self, profile_key="fake@1"):
        self.profile_key = profile_key
        self.calls: list[int] = []

    def embed_images(self, images):
        self.calls.append(len(images))
        return [[float(image.getpixel((0, 0))[0]), 1.0] for image in images]


def _image(path, red):
    Image.new("RGB", (8, 8), (red, 0, 0)).save(path)
    return path


def test_importing_figure_modules_does_not_import_torch():
    code = ("import sys, news_rag.figures.embedder, news_rag.figures.evaluate_embeddings;"
            "assert not {'torch', 'transformers', 'sentence_transformers'} & set(sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_cached_embeddings_only_embeds_new_images(tmp_path):
    first, second = _image(tmp_path / "a.png", 10), _image(tmp_path / "b.png", 20)
    cache = tmp_path / "cache"
    embedder = FakeEmbedder()
    vectors = cached_embeddings(embedder, [("a", first), ("b", second)], cache)
    assert vectors == {"a": [10.0, 1.0], "b": [20.0, 1.0]}
    cached_embeddings(embedder, [("a", first), ("b", second)], cache)
    third = _image(tmp_path / "c.png", 30)
    cached_embeddings(embedder, [("a", first), ("c", third)], cache)
    assert embedder.calls == [2, 1]


def test_cache_is_keyed_by_content_and_profile(tmp_path):
    first, copy = _image(tmp_path / "a.png", 10), _image(tmp_path / "copy.png", 10)
    assert file_sha256(first) == file_sha256(copy)
    cache = tmp_path / "cache"
    embedder = FakeEmbedder()
    vectors = cached_embeddings(embedder, [("a", first), ("copy", copy)], cache)
    assert embedder.calls == [1]
    assert vectors["a"] == vectors["copy"]
    other = FakeEmbedder("fake@2")
    cached_embeddings(other, [("a", first)], cache)
    assert other.calls == [1]


@pytest.mark.skipif(sys.platform != "win32", reason="只在 Windows 讀尖峰工作集")
def test_peak_memory_is_reported_on_windows():
    assert peak_memory_mb() > 1


def test_fit_max_pixels_keeps_aspect_and_limit():
    out = fit_max_pixels(Image.new("RGB", (4000, 1000)), 1_000_000)
    assert out.width * out.height <= 1_000_000
    assert abs(out.width / out.height - 4) < 0.02
    small = Image.new("RGB", (10, 10))
    assert fit_max_pixels(small, None) is small
    assert fit_max_pixels(small, 1_000_000).size == (10, 10)
