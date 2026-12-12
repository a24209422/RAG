import io
import json
import struct
import zlib
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.deps import get_figure_embedder, get_generator, get_now, get_ocr, get_store
from api.main import app
from news_rag.answer import Statement
from news_rag.figures.kb_store import KbFigure, replace_source
from news_rag.import_news import import_jsonl
from news_rag.store import NewsStore

PROFILE = "fake-embedder"
NOW = datetime(2027, 2, 1, tzinfo=UTC)


class FakeEmbedder:
    profile_key = PROFILE

    def __init__(self):
        self.images = []

    def embed_images(self, images):
        self.images.extend(images)
        return [[1.0, 0.0] for _ in images]


# 圖表頁只能靠數字確認是哪一場，預設的頁面與截圖要讀得到同一組數字
PAGE_TEXT = "營收趨勢 1,494.3 59.5 37.2"


class FakeOcr:
    def __init__(self, text=PAGE_TEXT):
        self.text = text

    def read_text(self, image):
        return self.text


class FakeGenerator:
    def __init__(self, statements=None):
        self.statements = statements
        self.calls = 0

    def generate(self, question, evidence):
        self.calls += 1
        return self.statements


def news_row(news_id, title, published_at):
    return {
        "id": news_id, "url": f"https://example.org/{news_id}", "title": title,
        "summary": f"{title}的新聞摘要。", "publisher": "TSMC", "source_kind": "company",
        "language": "zh", "topics": ["taiwan_supply_chain"], "aliases": ["台積電"],
        "published_at": published_at, "source_timezone": "Asia/Taipei",
        "event_id": news_id, "claim_status": "confirmed",
    }


def kb_figure(figure_id, news_id, *, kind="chart", period=None, text=PAGE_TEXT):
    return KbFigure(
        id=figure_id, news_id=news_id, kind=kind, source_id=news_id, page=3,
        period=period, sha256="0" * 64, text=text, credit="TSMC",
        source_url=f"https://example.org/{news_id}.pdf",
    )


def png_bytes(size=(8, 8)):
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, "PNG")
    return buffer.getvalue()


def huge_png_header(width, height):
    # 只寫 IHDR：Pillow 開檔就讀得到宣稱的尺寸，不必真的產生五十億像素
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")


def seed(tmp_path, figures):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    rows = [
        news_row("tsmc-2026q2", "台積電 2026 第二季法說", "2026-07-16T14:00:00+08:00"),
        news_row("tsmc-2026q3", "台積電 2026 第三季法說", "2026-10-16T14:00:00+08:00"),
    ]
    batch.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import_jsonl(store, batch)
    with store.connection() as db:
        by_source = {}
        for kb_figure_, score in figures:
            by_source.setdefault(kb_figure_.source_id, []).append(
                (kb_figure_, [score, (1.0 - score * score) ** 0.5]))
        for source_id, entries in by_source.items():
            replace_source(db, source_id, entries, PROFILE)
    return store


@pytest.fixture
def use(tmp_path):
    def configure(figures, *, embedder=None, generator=None, ocr=None):
        embedder = embedder or FakeEmbedder()
        store = seed(tmp_path, figures)
        app.dependency_overrides[get_store] = lambda: store
        app.dependency_overrides[get_now] = lambda: NOW
        app.dependency_overrides[get_figure_embedder] = lambda: embedder
        app.dependency_overrides[get_ocr] = lambda: ocr or FakeOcr()
        app.dependency_overrides[get_generator] = lambda: generator
        return TestClient(app)
    return configure


def ask(client, content=None, **fields):
    data = {"question": "這頁在講什麼？"} | fields
    return client.post("/news/ask-image", data=data,
                       files={"image": ("shot.png", content or png_bytes(), "image/png")})


def test_route_exists():
    assert "/news/ask-image" in app.openapi()["paths"]


def test_matched_answer_cites_figure_and_news(use):
    generator = FakeGenerator([
        Statement(text="本頁談營收趨勢。", source_ids=["q3-p3"]),
        Statement(text="這是第三季法說。", source_ids=["tsmc-2026q3"]),
    ])
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)], generator=generator)
    body = ask(client).json()
    assert body["status"] == "matched"
    assert body["figure"]["id"] == "q3-p3"
    assert body["figure"]["news_id"] == "tsmc-2026q3"
    assert body["answer"]["answer_mode"] == "generated"
    assert {item for statement in body["answer"]["statements"]
            for item in statement["source_ids"]} == {"q3-p3", "tsmc-2026q3"}
    assert generator.calls == 1


def test_evidence_mode_without_generator_returns_page_text(use):
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)])
    body = ask(client).json()
    assert body["answer"]["answer_mode"] == "evidence"
    assert body["answer"]["statements"][0] == {"text": PAGE_TEXT, "source_ids": ["q3-p3"]}


def test_not_found_never_calls_generator(use):
    generator = FakeGenerator([])
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.1)], generator=generator)
    body = ask(client).json()
    assert body["status"] == "not_found"
    assert body["message"] == "沒有在 KB 找到這張圖"
    assert body["answer"] is None
    assert generator.calls == 0


def test_ambiguous_lists_candidate_events_without_numbers(use):
    generator = FakeGenerator([])
    client = use([
        (kb_figure("q2-p1", "tsmc-2026q2", period="2026Q2", text="免責聲明"), 0.98),
        (kb_figure("q3-p1", "tsmc-2026q3", period="2026Q3", text="免責聲明"), 0.99),
    ], generator=generator, ocr=FakeOcr("免責聲明"))
    body = ask(client).json()
    assert body["status"] == "ambiguous"
    assert body["message"] == "認出是簡報頁，但無法判定是哪一季或哪一場"
    assert body["answer"] is None
    assert body["figure"] is None
    assert {ref["news_id"] for ref in body["candidates"]} == {"tsmc-2026q2", "tsmc-2026q3"}
    assert generator.calls == 0


def test_ask_image_rejects_bad_uploads(use):
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)])
    assert ask(client, "這不是圖片".encode()).status_code == 400
    assert ask(client, b"\0" * (11 * 1024 * 1024)).status_code == 400
    assert ask(client, huge_png_header(50000, 50000)).status_code == 400
    # 寬高各自不大、乘起來卻超過上限，也要擋下來
    assert ask(client, huge_png_header(7000, 7000)).status_code == 400
    assert ask(client, png_bytes()).status_code == 200


def test_ask_image_requires_matching_profile(use):
    empty = use([])
    response = ask(empty)
    assert response.status_code == 503
    assert response.json()["detail"] == "圖片 KB 尚未建立或需要重建"

    class OtherEmbedder(FakeEmbedder):
        profile_key = "another-model"

    other = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)], embedder=OtherEmbedder())
    assert ask(other).status_code == 503


def test_ask_image_without_api_key_is_503(use, monkeypatch):
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)])
    # 不覆寫 embedder，走真正的依賴：沒有金鑰就不能查
    del app.dependency_overrides[get_figure_embedder]
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    response = ask(client)
    assert response.status_code == 503
    assert response.json()["detail"] == "圖片查詢未設定 OPENROUTER_API_KEY"


def test_ask_image_respects_as_of(use):
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)])
    assert ask(client, as_of="2027-01-01").json()["status"] == "matched"
    # 截止日在第三季法說之前，那一頁不能被比對到
    assert ask(client, as_of="2026-09-01").json()["status"] == "not_found"


def encoded(image, kind, **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


def uploaded_image(use, content):
    embedder = FakeEmbedder()
    client = use([(kb_figure("q3-p3", "tsmc-2026q3"), 0.95)], embedder=embedder)
    assert ask(client, content).status_code == 200
    (image,) = embedder.images
    return image


def test_upload_follows_exif_orientation(use):
    # 手機拍的照片像素是橫的，靠 EXIF 標記轉正；不轉的話向量與 OCR 看到的都是躺著的圖
    sideways = Image.new("RGB", (40, 20), (200, 30, 40))
    exif = Image.Exif()
    exif[0x0112] = 6
    image = uploaded_image(use, encoded(sideways, "JPEG", exif=exif))
    assert image.mode == "RGB"
    assert image.size == (20, 40)


def test_transparent_upload_gets_white_background(use):
    # 和校準截圖同一套轉換：透明背景直接 convert 會變黑底，新聞網頁上看到的是白底
    transparent = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    image = uploaded_image(use, encoded(transparent, "PNG"))
    assert image.mode == "RGB"
    assert image.getpixel((4, 4)) == (255, 255, 255)


def test_palette_upload_with_transparency_gets_white_background(use):
    palette = Image.new("P", (8, 8), 0)
    palette.putpalette([0, 0, 0] * 256)
    image = uploaded_image(use, encoded(palette, "PNG", transparency=0))
    assert image.mode == "RGB"
    assert image.getpixel((4, 4)) == (255, 255, 255)


def test_old_ambiguity_margin_env_is_ignored(monkeypatch):
    # 舊的 .env 可能還設著已移除的 NEWS_FIGURE_AMBIGUITY_MARGIN，不能因此啟動失敗
    from api.news_settings import NewsSettings

    monkeypatch.setenv("NEWS_FIGURE_AMBIGUITY_MARGIN", "0.01")
    settings = NewsSettings(_env_file=None)
    assert not hasattr(settings, "figure_ambiguity_margin")
