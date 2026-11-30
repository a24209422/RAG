import json
from datetime import UTC, date, datetime

import pytest

from news_rag.store import NewsStore


def test_sec_filing_metadata_separates_official_date_from_acceptance(tmp_path):
    from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
    from news_rag.research_corpus import import_research_news, read_research_news
    from news_rag.research_sources import Security, sec_filings
    from news_rag.sec_filing import sec_metadata

    class CachedSec:
        def get(self, url):
            if url.endswith(".json"):
                return json.dumps({"filings": {"recent": {
                    "form": ["10-Q"], "filingDate": ["2026-07-31"],
                    "acceptanceDateTime": ["2026-07-30T22:11:13Z"],
                    "accessionNumber": ["0001018724-26-000026"],
                    "primaryDocument": ["amzn.htm"],
                }, "files": []}}).encode()
            return b"<p>Operating results and revenue.</p>"

    security = Security(issuer_id="1018724", exchange="NASDAQ", name="Amazon",
                        inclusion_reason="cloud", stock={"market": "US", "symbol": "AMZN"})
    day = date(2026, 7, 31)
    source, = sec_filings(CachedSec(), security, day, day, [])
    record = source.document.record
    assert record.sec_filing.filing_date == day
    assert record.visible_at.astimezone(UTC).date() == date(2026, 7, 30)
    legacy = record.model_copy(update={"sec_filing": None})
    assert "sec_filing" not in legacy.model_dump()
    assert sec_metadata(legacy) == record.sec_filing
    assert sec_metadata(legacy.model_copy(update={"source_kind": "media"})) is None
    path = tmp_path / "source.jsonl"
    path.write_text(source.document.model_dump_json() + "\n", encoding="utf8")
    config = ResearchCorpusConfig(start=date(2026, 7, 30), end=day, universe_version="test",
                                  sources={"test": path})
    store = NewsStore(tmp_path / "research.sqlite3")
    output = tmp_path / "out"
    manifest = prepare_research_news(config, output=output)
    imported = import_research_news(store, output / "manifest.json")
    assert imported.inserted
    assert not import_research_news(store, output / "manifest.json").inserted
    restored, = read_research_news(
        store, manifest.snapshot_id, upper=datetime(2026, 8, 1, tzinfo=UTC),
    ).documents
    assert restored.record.sec_filing == record.sec_filing


def test_8k_excerpt_skips_cover_page_before_first_item():
    from news_rag.research_sources import _filing_excerpt

    cover = (
        "Check the appropriate box below if the Form 8-K filing is intended to "
        "simultaneously satisfy the filing obligation of the registrant."
    )
    content = (
        "On November 11, 2026, the Board of Directors accepted the resignation of "
        "the Chief Executive Officer, effective immediately."
    )
    raw = (
        f"<p>{cover}</p><p>Written communications pursuant to Rule 425 under the "
        "Securities Act (17 CFR 230.425)</p>"
        "<p>Item 5.02 Departure of Directors or Certain Officers.</p>"
        f"<p>{content}</p>"
    ).encode()
    summary, body, _ = _filing_excerpt(raw, "8-K")
    assert summary == content
    assert "Check the appropriate box" not in body
    assert content in body


def test_8k_excerpt_drops_exhibit_list_and_signature():
    from news_rag.research_sources import _filing_excerpt

    content = (
        "On November 11, 2026, the Board of Directors accepted the resignation of "
        "the Chief Executive Officer, effective immediately."
    )
    exhibit = (
        "104 The cover page of this Current Report on Form 8-K, formatted in inline XBRL "
        "(included as Exhibit 101)"
    )
    signature = (
        "Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant "
        "has duly caused this report to be signed on its behalf."
    )
    raw = (
        "<p>Item 5.02 Departure of Directors.</p>"
        f"<p>{content}</p><p>Item 9.01 Financial Statements and Exhibits.</p>"
        f"<p>{exhibit}</p><p>SIGNATURE</p><p>{signature}</p>"
    ).encode()
    _, body, _ = _filing_excerpt(raw, "8-K")
    assert body == content


def test_8k_excerpt_drops_signature_without_item_901():
    from news_rag.research_sources import _filing_excerpt

    content = (
        "On June 24, 2026, the company released the results of its company-run stress "
        "test, which are furnished pursuant to Item 7.01."
    )
    signature = (
        "Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant "
        "has duly caused this report to be signed on its behalf."
    )
    raw = (
        f"<p>Item 7.01 Regulation FD Disclosure.</p><p>{content}</p><p>{signature}</p>"
    ).encode()
    _, body, _ = _filing_excerpt(raw, "8-K")
    assert body == content


def test_8k_excerpt_ignores_table_of_contents_entries():
    from news_rag.research_sources import _filing_excerpt

    # Amazon 的 8-K 開頭有目錄，列出 Item 9.01 與 SIGNATURES，不能當成結尾切點。
    content = (
        "On July 30, 2026, Amazon.com, Inc. announced its second quarter 2026 financial "
        "results in a press release."
    )
    long_heading = (
        "ITEM 5.02. DEPARTURE OF DIRECTORS OR CERTAIN OFFICERS; ELECTION OF DIRECTORS; "
        "APPOINTMENT OF CERTAIN OFFICERS."
    )
    raw = (
        f"<p>{long_heading}</p>"
        "<p>ITEM 2.02. RESULTS OF OPERATIONS AND FINANCIAL CONDITION.</p>"
        "<p>ITEM 9.01. FINANCIAL STATEMENTS AND EXHIBITS.</p><p>SIGNATURES</p>"
        "<p>ITEM 2.02. RESULTS OF OPERATIONS AND FINANCIAL CONDITION.</p>"
        f"<p>{content}</p><p>ITEM 9.01. FINANCIAL STATEMENTS AND EXHIBITS.</p>"
        "<p>99.1 Press Release dated July 30, 2026 announcing Amazon.com, Inc. second "
        "quarter results.</p>"
    ).encode()
    summary, body, _ = _filing_excerpt(raw, "8-K")
    assert summary == content
    assert body.endswith(content)
    assert "Press Release dated" not in body


def test_8k_excerpt_without_item_heading_keeps_all_paragraphs():
    from news_rag.research_sources import _filing_excerpt

    # 新聞稿附件沒有 Item 標題，不能因為找不到標題就把正文丟光。
    release = (
        "CINCINNATI, July 29, 2026 - The company reported fourth quarter and fiscal year "
        "results today."
    )
    summary, body, _ = _filing_excerpt(f"<p>{release}</p>".encode(), "8-K")
    assert summary == release
    assert body == release


def test_research_snapshot_is_immutable_and_time_filtered(tmp_path):
    from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
    from news_rag.research_corpus import import_research_news, read_research_news

    stock = {"market": "US", "symbol": "NVDA"}
    original = {
        "id": "release", "event_id": "change", "url": "https://example.com/release",
        "title": "Model price change", "summary": "New price", "publisher": "Example",
        "source_kind": "company", "language": "en", "topics": ["global_ai"],
        "published_at": "2025-01-02", "source_timezone": "America/New_York",
        "claim_status": "confirmed", "body": "Source body", "stocks": [stock],
    }
    link = {
        "event_id": "change", "news_id": "revision", "stock": stock,
        "relation": "supplier", "verified_at": "2025-01-04T00:00:00Z",
        "evidence_url": "https://example.com/release",
    }
    source = tmp_path / "source.jsonl"
    rows = [
        {"record": original, "available_at": "2025-01-03T05:00:00Z", "rights": "link"},
        {"record": original | {"id": "revision", "revision_public_at": "2025-01-03"},
         "available_at": "2025-01-04T05:00:00Z", "rights": "body", "links": [link]},
    ]
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = ResearchCorpusConfig(
        start="2025-01-01", end="2025-01-10", universe_version="test", sources={"test": source},
    )
    output = tmp_path / "out"
    manifest = prepare_research_news(config, output=output)
    store = NewsStore(tmp_path / "db.sqlite3")
    path = output / "manifest.json"
    assert import_research_news(store, path).inserted
    assert not import_research_news(store, path).inserted
    before = read_research_news(store, manifest.snapshot_id, upper=datetime(2025, 1, 4, tzinfo=UTC))
    assert [row.record.id for row in before.documents] == ["release"]
    assert not before.links
    assert before.documents[0].record.body is None
    after = read_research_news(store, manifest.snapshot_id, upper=datetime(2025, 1, 5, tzinfo=UTC))
    assert [row.record.id for row in after.documents] == ["revision"]
    assert after.links[0].stock.symbol == "NVDA"
    (output / "news.jsonl").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="雜湊"):
        import_research_news(store, path)


def test_source_cache_reuses_finished_downloads_after_interruption(tmp_path):
    import httpx

    from news_rag.research_sources import DownloadCache

    first = "https://example.com/one"
    second = "https://example.com/two"
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200 if str(request.url) == first else 503, content=b"cached",
    ))) as client:
        cache = DownloadCache(tmp_path, client, retry_delays=())
        assert cache.get(first) == b"cached"
        with pytest.raises(httpx.HTTPStatusError):
            cache.get(second)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200 if str(request.url) == second else 503, content=b"new",
    ))) as client:
        cache = DownloadCache(tmp_path, client, retry_delays=())
        assert cache.get(first) == b"cached"
        assert cache.get(second) == b"new"


def test_security_resolution_rejects_collisions_and_excludes_delisted_securities():
    from datetime import date

    from news_rag.research_sources import Security, Universe

    common = {"exchange": "NASDAQ", "inclusion_reason": "test", "aliases": ["Example"]}
    first = Security(
        **common, stock={"market": "US", "symbol": "AAA"}, name="Example A", issuer_id="1",
        listed_from="2020-01-01", listed_until="2025-01-02",
    )
    second = Security(
        **common, stock={"market": "US", "symbol": "BBB"}, name="Example B", issuer_id="2",
        symbol_from="2024-01-01",
    )
    universe = Universe(
        version="test", start="2025-01-01", end="2025-01-10", bias="test",
        securities=[first, second],
    )
    assert universe.resolve("US", "Example", date(2025, 1, 2)) is None
    assert universe.resolve("US", "AAA", date(2025, 1, 3)) is None
    assert universe.resolve("US", "Example", date(2025, 1, 3)) == second


def _article(day):
    paragraphs = "".join(
        f"<p>Example lab explains finding {index} of the new model in detail.</p>"
        for index in range(12)
    )
    return (f'<html><head><meta property="article:published_time" content="{day}"></head>'
            f"<body><article>{paragraphs}</article></body></html>").encode()


def _fill_config(tmp_path):
    from news_rag.prepare_research_news import ResearchCorpusConfig

    base = {
        "event_id": "e", "title": "Model news", "summary": "Short note", "publisher": "Example",
        "source_kind": "company", "language": "en", "topics": ["global_ai"],
        "published_at": "2025-01-02", "source_timezone": "UTC", "claim_status": "reported",
    }
    rows = [
        {"record": base | {"id": "ok", "event_id": "ok", "url": "https://a.test/ok"},
         "rights": "summary"},
        {"record": base | {"id": "blocked", "event_id": "blocked",
                           "url": "https://a.test/blocked"}, "rights": "summary"},
    ]
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return ResearchCorpusConfig(
        start="2025-01-01", end="2025-01-10", universe_version="test",
        sources={"test": source}, cache=tmp_path / "cache", fetch_bodies=True,
    )


def test_prepare_fills_bodies_and_writes_failure_list(tmp_path, monkeypatch):
    import httpx

    from news_rag import prepare_research_news as preparing
    from news_rag.research_corpus import import_research_news

    routes = {"https://a.test/robots.txt": httpx.Response(404),
              "https://a.test/ok": httpx.Response(200, content=_article("2025-01-02")),
              "https://a.test/blocked": httpx.Response(403)}
    online = httpx.MockTransport(lambda request: routes[str(request.url)])
    real_client = httpx.Client
    monkeypatch.setattr(preparing.httpx, "Client",
                        lambda **options: real_client(transport=online, **options))
    monkeypatch.setattr(preparing, "_BODY_INTERVAL", 0.0)
    config = _fill_config(tmp_path)
    manifest = preparing.prepare_research_news(config, output=tmp_path / "out")
    news = (tmp_path / "out/news.jsonl").read_text("utf8")
    rows = [json.loads(line) for line in news.splitlines()]
    ok = next(row for row in rows if row["record"]["id"] == "ok")
    assert ok["rights"] == "body" and "finding 0" in ok["record"]["body"]
    failures = [json.loads(line) for line in
                (tmp_path / "out/body-failures.jsonl").read_text("utf8").splitlines()]
    assert failures == [{"news_id": "blocked", "url": "https://a.test/blocked",
                         "publisher": "Example", "reason": "HTTP 403"}]
    coverage = json.loads((tmp_path / "out/coverage.json").read_text("utf8"))
    assert coverage["bodies"]["fetched"] == 1
    assert import_research_news(NewsStore(tmp_path / "db.sqlite3"),
                                tmp_path / "out/manifest.json").inserted

    def offline(request):
        raise AssertionError(f"重建快照不應連網：{request.url}")

    monkeypatch.setattr(preparing.httpx, "Client", lambda **options: real_client(
        transport=httpx.MockTransport(offline), **options))
    again = preparing.prepare_research_news(config, output=tmp_path / "again")
    assert again.snapshot_id == manifest.snapshot_id


def test_rss_summary_uses_description(tmp_path):
    import httpx

    from news_rag.research_sources import DownloadCache, rss_news

    feed = b"""<rss><channel>
      <item><title>One</title><link>https://a.test/1</link>
        <description><![CDATA[ Lab tests found binding. ]]></description>
        <pubDate>Tue, 24 Nov 2026 13:00:00 GMT</pubDate></item>
      <item><title>Two</title><link>https://a.test/2</link>
        <pubDate>Tue, 24 Nov 2026 13:00:00 GMT</pubDate></item>
    </channel></rss>"""
    with httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=feed),
    )) as client:
        items = list(rss_news(DownloadCache(tmp_path, client, retry_delays=()),
                              "https://a.test/rss", "Lab", date(2026, 11, 1), date(2026, 11, 30)))
    assert [item.document.record.summary for item in items] == [
        "Lab tests found binding.", "請參閱原始連結。",
    ]
