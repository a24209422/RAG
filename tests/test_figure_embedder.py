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
class FailOnSecondBatch(FakeEmbedder):
    def embed_images(self, images):
        if self.calls:
            raise RuntimeError("連線中斷")
        return super().embed_images(images)


def test_cache_keeps_finished_batches_when_a_later_batch_fails(tmp_path):
    paths = [("a", _image(tmp_path / "a.png", 10)), ("b", _image(tmp_path / "b.png", 20)),
             ("c", _image(tmp_path / "c.png", 30))]
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError):
        cached_embeddings(FailOnSecondBatch(), paths, cache, batch_size=2)
    rerun = FakeEmbedder()
    cached_embeddings(rerun, paths, cache, batch_size=2)
    # 前一批已經算過（雲端已計費），重跑只該補最後一張
    assert rerun.calls == [1]


def test_peak_memory_is_reported_on_windows():
    assert peak_memory_mb() > 1


def test_fit_max_pixels_keeps_aspect_and_limit():
    out = fit_max_pixels(Image.new("RGB", (4000, 1000)), 1_000_000)
    assert out.width * out.height <= 1_000_000
    assert abs(out.width / out.height - 4) < 0.02
    small = Image.new("RGB", (10, 10))
    assert fit_max_pixels(small, None) is small
    assert fit_max_pixels(small, 1_000_000).size == (10, 10)


def _router(handler):
    import httpx

    from news_rag.figures.embedder import OpenRouterImageEmbedder

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterImageEmbedder(client, "test-key", model="mongodb/voyage-multimodal-3.5",
                                   max_pixels=1_000_000, batch_size=2, retry_delay=0)


def test_openrouter_sends_images_as_data_urls_and_restores_order():
    import base64
    import io
    import json as jsonlib

    import httpx

    bodies = []

    def handler(request):
        body = jsonlib.loads(request.content)
        bodies.append(body)
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model"] == "mongodb/voyage-multimodal-3.5"
        data = [{"index": i, "embedding": [float(i + 1), 0.0]}
                for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": list(reversed(data)),
                                         "usage": {"total_tokens": 10, "cost": 0.001}})

    embedder = _router(handler)
    images = [Image.new("RGB", (2000, 1000), (red, 0, 0)) for red in (1, 2, 3)]
    vectors = embedder.embed_images(images)
    assert [len(body["input"]) for body in bodies] == [2, 1]
    part = bodies[0]["input"][0]["content"][0]
    assert part["type"] == "image_url"
    url = part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert sent.width * sent.height <= 1_000_000
    assert vectors[0] == [1.0, 0.0] and vectors[1] == [1.0, 0.0]
    assert embedder.usage == {"requests": 2, "total_tokens": 20, "cost": 0.002}
    assert embedder.profile_key == "openrouter:mongodb/voyage-multimodal-3.5:max_pixels=1000000"


def test_openrouter_retries_rate_limit_then_succeeds():
    import httpx

    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"code": 429, "message": "slow"}})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0, 2.0]}]})

    assert _router(handler).embed_images([Image.new("RGB", (4, 4))]) == [[0.0, 1.0]]
    assert len(calls) == 2


def test_openrouter_rejects_wrong_vector_count():
    import httpx

    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    with pytest.raises(ValueError, match="2"):
        _router(handler).embed_images([Image.new("RGB", (4, 4))] * 2)


def test_openrouter_retries_dropped_connection():
    import httpx

    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadError("連線中斷", request=request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]})

    assert _router(handler).embed_images([Image.new("RGB", (4, 4))]) == [[0.6, 0.8]]
    assert len(calls) == 2
