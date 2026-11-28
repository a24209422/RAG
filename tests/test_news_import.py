import json
from datetime import UTC, datetime

import pytest


def record(**overrides):
    return {
        "id": "release", "url": "https://example.org/release", "title": "Vera Rubin",
        "summary": "平台宣布開始量產。", "publisher": "NVIDIA", "source_kind": "company",
        "language": "zh", "topics": ["global_ai"], "aliases": ["輝達"],
        "published_at": "2026-11-23", "source_timezone": "America/Los_Angeles",
        "event_id": "rubin", "claim_status": "confirmed", **overrides,
    }


def write_batch(path, *records):
    path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
    return path


def test_import_retries_and_normalizes_url(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = write_batch(tmp_path / "news.jsonl", record())
    assert import_jsonl(store, batch).inserted == 1
    write_batch(batch, record(url="https://EXAMPLE.org/release?utm_source=a#top"))
    assert import_jsonl(store, batch).unchanged == 1
    with store.connection() as db:
        assert db.execute("SELECT id FROM news WHERE id = 'release'").fetchone()[0] == "release"
        hits = db.execute("SELECT id FROM news_fts WHERE news_fts MATCH 'Rubin'").fetchall()
        assert [hit["id"] for hit in hits] == ["release"]


def test_import_rolls_back_batch_on_conflict_or_invalid_line(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = write_batch(tmp_path / "news.jsonl", record())
    import_jsonl(store, batch)
    fresh = record(id="other", url="https://example.org/other")
    for invalid in (record(summary="改寫原本版本"), record(url="javascript:alert(1)")):
        write_batch(batch, fresh, invalid)
        with pytest.raises(ValueError, match="news.jsonl:2"):
            import_jsonl(store, batch)
        with store.connection() as db:
            assert db.execute("SELECT count(*) FROM news").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM news_fts").fetchone()[0] == 1


def test_date_only_publication_uses_source_end_of_day():
    from news_rag.models import NewsRecord

    article = NewsRecord.model_validate(record())
    assert article.visible_at == datetime(2026, 11, 24, 7, 59, 59, 999999, UTC)
    assert article.published_at == "2026-11-23"



@pytest.mark.parametrize("override", [
    {"source_timezone": "Bad/Zone"},
    {"published_at": "2026-11-23T10:00:00"},
    {"revision_public_at": "2026-11-20"},
])
def test_import_rejects_unreliable_dates(override):
    from news_rag.models import NewsRecord

    with pytest.raises(ValueError):
        NewsRecord.model_validate(record(**override))


def test_canonical_source_url_preserves_content_parameters():
    from news_rag.models import NewsRecord

    article = NewsRecord.model_validate(record(
        url="https://EXAMPLE.org:443/release?file=A&gclid=123#part"
    ))
    assert article.url == "https://example.org/release?file=A"


def test_legacy_record_can_be_replayed_and_backfilled(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = write_batch(tmp_path / "news.jsonl", record())
    assert import_jsonl(store, batch).inserted == 1
    with store.connection() as db:
        db.execute("UPDATE news SET record = json_remove(record, '$.body')")
    assert import_jsonl(store, batch).unchanged == 1

    body = "  第一段。\r\n\r\n第二段。  "
    assert import_jsonl(store, write_batch(batch, record(body=body))).backfilled == 1
    assert import_jsonl(store, batch).unchanged == 1
    assert import_jsonl(store, write_batch(batch, record())).unchanged == 1
    with store.connection() as db:
        payload = db.execute("SELECT record FROM news WHERE id='release'").fetchone()[0]
    assert json.loads(payload)["body"] == body


def test_conflicting_body_rolls_back_backfill_batch(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    first, second = record(), record(id="other", url="https://example.org/other", body="原文")
    batch = write_batch(tmp_path / "news.jsonl", first, second)
    assert import_jsonl(store, batch).inserted == 2
    write_batch(batch, dict(first, body="補錄"), dict(second, body="改寫"))
    with pytest.raises(ValueError, match="news.jsonl:2"):
        import_jsonl(store, batch)
    with store.connection() as db:
        payload = db.execute("SELECT record FROM news WHERE id='release'").fetchone()[0]
    assert json.loads(payload).get("body") is None

    for bad in (dict(first, body=" \r\n "), dict(second, summary="改寫摘要")):
        with pytest.raises(ValueError, match="news.jsonl:1"):
            import_jsonl(store, write_batch(batch, bad))
    revision = dict(second, id="other-v2", body="新版", revision_public_at="2026-11-25")
    assert import_jsonl(store, write_batch(batch, revision)).inserted == 1


def test_stock_refs_backfill_preserves_body_and_rejects_conflicts(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.models import NewsRecord
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = tmp_path / "news.jsonl"
    refs = [{"market": "US", "symbol": "nvda"}, {"market": "US", "symbol": "NVDA"}]
    assert NewsRecord.model_validate(record()).stocks == []
    assert import_jsonl(store, write_batch(batch, record(body="全文"))).inserted == 1
    assert import_jsonl(store, write_batch(batch, record(stocks=refs))).backfilled == 1
    assert import_jsonl(store, write_batch(batch, record())).unchanged == 1
    with pytest.raises(ValueError):
        import_jsonl(store, write_batch(batch, record(stocks=[{"market": "TW", "symbol": "2330"}])))
    with store.connection() as db:
        stored = NewsRecord.model_validate_json(db.execute("SELECT record FROM news").fetchone()[0])
    assert stored.body == "全文"
    assert [item.symbol for item in stored.stocks] == ["NVDA"]
