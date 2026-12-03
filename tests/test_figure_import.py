import io
import json

import httpx
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from news_rag.figures import import_figures as importer
from news_rag.figures.import_figures import import_figures
from news_rag.figures.kb_sources import FigureSource
from news_rag.import_news import import_jsonl
from news_rag.store import NewsStore


def _pdf_bytes(pages: list[str]) -> bytes:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(200, 200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _png_bytes(color=(10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buffer, "PNG")
    return buffer.getvalue()


class FakeEmbedder:
    profile_key = "fake-profile"

    def __init__(self):
        self.calls = 0

    def embed_images(self, images):
        self.calls += 1
        return [[1.0, 0.0, 0.0] for _ in images]


class Server:
    """依網址回應固定內容，並記下被請求的網址。"""

    def __init__(self, files: dict[str, tuple[str, bytes]]):
        self.files = files
        self.requests: list[str] = []

    def client(self) -> httpx.Client:
        def handler(request):
            self.requests.append(str(request.url))
            content_type, body = self.files[str(request.url)]
            return httpx.Response(200, headers={"Content-Type": content_type}, content=body)

        return httpx.Client(transport=httpx.MockTransport(handler))


def seeded_store(tmp_path):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    row = {
        "id": "tsmc-2026q3", "url": "https://example.org/tsmc-2026q3",
        "title": "台積電 2026 第三季法說", "summary": "第三季營收創新高。",
        "publisher": "TSMC", "source_kind": "company", "language": "zh",
        "topics": ["taiwan_supply_chain"], "aliases": ["台積電"],
        "published_at": "2026-10-16T14:00:00+08:00", "source_timezone": "Asia/Taipei",
        "event_id": "tsmc-2026q3", "claim_status": "confirmed",
    }
    batch.write_text(json.dumps(row) + "\n", encoding="utf-8")
    import_jsonl(store, batch)
    return store


DECK_URL = "https://example.org/deck.pdf"
PHOTO_URL = "https://example.org/photo.jpg"


def deck(**overrides):
    values = dict(
        id="deck", news_id="tsmc-2026q3", kind="deck", source_url="https://example.org/ir",
        file_url=DECK_URL, credit="TSMC", license_note="測試", period="2026Q3",
    )
    return FigureSource(**(values | overrides))


def photo(**overrides):
    values = dict(
        id="photo", news_id="tsmc-2026q3", kind="photo", source_url="https://example.org/news",
        file_url=PHOTO_URL, credit="TSMC", license_note="測試", caption="魏哲家在法說會上",
    )
    return FigureSource(**(values | overrides))


def rows(store):
    with store.connection() as db:
        return [dict(row) for row in db.execute("SELECT * FROM figures ORDER BY id")]


def test_missing_news_ids_stop_before_any_download(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({})
    report = import_figures(
        store, [deck(news_id="ghost-1"), photo(news_id="ghost-2")],
        cache_dir=tmp_path / "cache", client=server.client(), embedder=FakeEmbedder(),
    )
    assert report.missing_news == ["ghost-1", "ghost-2"]
    assert report.imported == 0
    assert server.requests == []
    assert rows(store) == []


def test_deck_becomes_one_chart_per_page_with_text_and_period(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["Revenue 3Q26", "Gross margin"]))})
    report = import_figures(store, [deck()], cache_dir=tmp_path / "cache",
                            client=server.client(), embedder=FakeEmbedder())
    assert report.imported == 2
    assert report.failed_downloads == [] and report.missing_news == []
    figures = rows(store)
    assert [row["id"] for row in figures] == ["deck#p1", "deck#p2"]
    assert "Revenue 3Q26" in figures[0]["text"]
    assert "Gross margin" in figures[1]["text"]
    assert {row["period"] for row in figures} == {"2026Q3"}
    assert {row["kind"] for row in figures} == {"chart"}
    assert [row["page"] for row in figures] == [1, 2]
    with store.connection() as db:
        keys = {row[0] for row in db.execute("SELECT profile_key FROM figure_vectors")}
    assert keys == {"fake-profile"}


def test_keynote_becomes_charts_without_period(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["Rubin roadmap"]))})
    report = import_figures(store, [deck(kind="keynote", period=None)],
                            cache_dir=tmp_path / "cache", client=server.client(),
                            embedder=FakeEmbedder())
    assert report.imported == 1 and report.failed_downloads == []
    figures = rows(store)
    assert [(row["id"], row["kind"], row["period"]) for row in figures] == [
        ("deck#p1", "chart", None)]


def test_photo_uses_caption_and_source_id(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({PHOTO_URL: ("image/png", _png_bytes())})
    report = import_figures(store, [photo()], cache_dir=tmp_path / "cache",
                            client=server.client(), embedder=FakeEmbedder())
    assert report.imported == 1
    [row] = rows(store)
    assert (row["id"], row["kind"], row["text"], row["page"]) == (
        "photo", "photo", "魏哲家在法說會上", None)


def test_pages_field_limits_imported_pages(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two", "three"]))})
    import_figures(store, [deck(pages=[1, 3])], cache_dir=tmp_path / "cache",
                   client=server.client(), embedder=FakeEmbedder())
    assert [row["id"] for row in rows(store)] == ["deck#p1", "deck#p3"]


def test_reimport_removes_pages_missing_from_new_pdf(tmp_path):
    store = seeded_store(tmp_path)
    cache = tmp_path / "cache"
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two", "three"]))})
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder())
    assert len(rows(store)) == 3
    # 使用者手動換上新版 PDF：已下載的檔案存在就不重下，所以直接覆寫快取裡的檔案
    [cached] = list((cache / "files").glob("deck.*"))
    cached.write_bytes(_pdf_bytes(["new one", "new two"]))
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder())
    figures = rows(store)
    assert [row["id"] for row in figures] == ["deck#p1", "deck#p2"]
    assert "new one" in figures[0]["text"]


def test_html_block_page_counts_as_failed_download(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({
        DECK_URL: ("text/html", b"<html>blocked</html>"),
        PHOTO_URL: ("image/png", _png_bytes()),
    })
    report = import_figures(store, [deck(), photo()], cache_dir=tmp_path / "cache",
                            client=server.client(), embedder=FakeEmbedder())
    assert report.failed_downloads == ["deck"]
    assert report.imported == 1
    assert [row["id"] for row in rows(store)] == ["photo"]


def test_generic_content_type_is_judged_by_content(tmp_path):
    # NVIDIA 新聞室的圖檔 CDN 把 JPEG 標成 binary/octet-stream，只看 Content-Type 會整批漏收
    store = seeded_store(tmp_path)
    other = "https://example.org/other.jpg"
    server = Server({
        PHOTO_URL: ("binary/octet-stream", _png_bytes()),
        other: ("application/octet-stream", b"<html>blocked</html>"),
    })
    report = import_figures(store, [photo(), photo(id="blocked", file_url=other)],
                            cache_dir=tmp_path / "cache", client=server.client(),
                            embedder=FakeEmbedder())
    assert report.failed_downloads == ["blocked"]
    assert [row["id"] for row in rows(store)] == ["photo"]
    assert list((tmp_path / "cache" / "files").glob("photo.*"))[0].suffix == ".png"


def test_rerun_does_not_embed_again(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"])),
                     PHOTO_URL: ("image/png", _png_bytes())})
    embedder = FakeEmbedder()
    cache = tmp_path / "cache"
    import_figures(store, [deck(), photo()], cache_dir=cache, client=server.client(),
                   embedder=embedder)
    calls = embedder.calls
    assert calls > 0
    report = import_figures(store, [deck(), photo()], cache_dir=cache,
                            client=server.client(), embedder=embedder)
    assert embedder.calls == calls
    assert report.imported == 3
    # 已下載的檔案不重下
    assert server.requests == [DECK_URL, PHOTO_URL]


def _write_sources(path, sources):
    path.write_text("".join(item.model_dump_json(exclude_none=True) + "\n"
                            for item in sources), encoding="utf-8")


def test_cli_without_api_key_exits_before_download(tmp_path, monkeypatch, capsys):
    store = seeded_store(tmp_path)
    sources = tmp_path / "sources.jsonl"
    _write_sources(sources, [deck()])
    monkeypatch.setattr(importer, "_openrouter_key", lambda: None)

    def no_client():
        raise AssertionError("沒有金鑰時不該建立下載用的 client")

    monkeypatch.setattr(importer, "_http_client", no_client)
    code = importer.main(["--db", str(store.path), str(sources),
                          "--cache-dir", str(tmp_path / "cache")])
    assert code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_cli_imports_and_reports_failures(tmp_path, monkeypatch, capsys):
    store = seeded_store(tmp_path)
    sources = tmp_path / "sources.jsonl"
    _write_sources(sources, [deck(), photo()])
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one"])),
                     PHOTO_URL: ("text/html", b"<html>blocked</html>")})
    monkeypatch.setattr(importer, "_openrouter_key", lambda: "test-key")
    monkeypatch.setattr(importer, "_http_client", server.client)
    monkeypatch.setattr(importer, "_make_embedder", lambda api_key: FakeEmbedder())
    code = importer.main(["--db", str(store.path), str(sources),
                          "--cache-dir", str(tmp_path / "cache"), "--no-ocr"])
    assert code == 1
    captured = capsys.readouterr()
    assert "photo" in captured.err
    assert "test-key" not in captured.out + captured.err
    assert [row["id"] for row in rows(store)] == ["deck#p1"]


class FakeOcr:
    def __init__(self):
        self.calls = 0

    def read_text(self, image):
        self.calls += 1
        return "59.5 12.3 45.6"


def test_import_runs_ocr_on_deck_pages_only(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"])),
                     PHOTO_URL: ("image/png", _png_bytes())})
    ocr = FakeOcr()
    import_figures(store, [deck(), photo()], cache_dir=tmp_path / "cache",
                   client=server.client(), embedder=FakeEmbedder(), ocr=ocr)
    assert ocr.calls == 2
    texts = {row["id"]: row["ocr_text"] for row in rows(store)}
    assert texts == {"deck#p1": "59.5 12.3 45.6", "deck#p2": "59.5 12.3 45.6", "photo": ""}


def test_import_reuses_ocr_text_when_hash_unchanged(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"]))})
    cache = tmp_path / "cache"
    first = FakeOcr()
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=first)
    before = [row["ocr_text"] for row in rows(store)]
    second = FakeOcr()
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=second)
    assert first.calls == 2 and second.calls == 0
    assert [row["ocr_text"] for row in rows(store)] == before


def test_reimport_without_ocr_keeps_stored_ocr_text(tmp_path):
    # --no-ocr 只是不跑辨識，不能把先前花 15 分鐘讀好的結果洗成空字串
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"]))})
    cache = tmp_path / "cache"
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=FakeOcr())
    before = [row["ocr_text"] for row in rows(store)]
    assert before == ["59.5 12.3 45.6"] * 2
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=None)
    assert [row["ocr_text"] for row in rows(store)] == before


def test_reimport_without_ocr_blanks_changed_pages(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"]))})
    cache = tmp_path / "cache"
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=FakeOcr())
    [cached] = list((cache / "files").glob("deck.*"))
    cached.write_bytes(_pdf_bytes(["one", "changed"]))
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=None)
    assert [row["ocr_text"] for row in rows(store)] == ["59.5 12.3 45.6", ""]


def test_import_reruns_ocr_when_page_hash_changed(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"]))})
    cache = tmp_path / "cache"
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=FakeOcr())
    [cached] = list((cache / "files").glob("deck.*"))
    cached.write_bytes(_pdf_bytes(["one", "changed"]))
    second = FakeOcr()
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=second)
    assert second.calls == 1


def test_import_reruns_ocr_when_stored_text_is_empty(tmp_path):
    store = seeded_store(tmp_path)
    server = Server({DECK_URL: ("application/pdf", _pdf_bytes(["one", "two"]))})
    cache = tmp_path / "cache"
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=None)
    second = FakeOcr()
    import_figures(store, [deck()], cache_dir=cache, client=server.client(),
                   embedder=FakeEmbedder(), ocr=second)
    assert second.calls == 2
