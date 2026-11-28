import json
from datetime import UTC, datetime

import pytest

from news_rag.store import NewsStore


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
