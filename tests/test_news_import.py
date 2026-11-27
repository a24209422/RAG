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
