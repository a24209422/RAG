from datetime import UTC, datetime
from pathlib import Path

from news_rag.import_news import import_jsonl
from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
from news_rag.research_corpus import import_research_news
from news_rag.store import NewsStore


def test_benchmark_keeps_generated_index_outside_research_store(tmp_path: Path):
    from news_rag.benchmark_research import benchmark_research

    source = tmp_path / "empty.jsonl"
    source.touch()
    config = ResearchCorpusConfig(
        start="2025-01-01", end="2025-01-31", universe_version="test", sources={"empty": source},
    )
    manifest = prepare_research_news(config, output=tmp_path)
    store = NewsStore(tmp_path / "news.sqlite3")
    import_research_news(store, tmp_path / "manifest.json")
    first = benchmark_research(store, manifest.snapshot_id, [10], concurrencies=[1], queries=2)
    second = benchmark_research(store, manifest.snapshot_id, [10], concurrencies=[1], queries=2)
    assert first["snapshot"] == second["snapshot"] == manifest.snapshot_id
    assert first["cases"][0]["dataset_digest"] == second["cases"][0]["dataset_digest"]
    assert first["cases"][0]["query"][0]["errors"] == 0
    assert first["cases"][0]["passages"] == 10
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM news").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM research_documents").fetchone()[0] == 0


def test_persistent_fts_does_not_include_future_or_superseded_versions(tmp_path: Path, monkeypatch):
    from news_rag import retrieval
    from news_rag.benchmark_research import _generated

    store = NewsStore(tmp_path / "news.sqlite3")
    source = tmp_path / "source.jsonl"
    prior = _generated(1)
    later = prior.model_copy(update={
        "id": "later", "title": "New title", "revision_public_at": "2026-02-01T00:00:00Z",
    })
    before = datetime(2026, 1, 10, tzinfo=UTC)
    after = datetime(2026, 3, 1, tzinfo=UTC)
    source.write_text(prior.model_dump_json(), encoding="utf-8")
    import_jsonl(store, source)
    def unexpected_rebuild(*_args):
        raise AssertionError("完整快照應沿用持久索引")

    def hits(instant):
        ranked = retrieval.retrieve(store, "compute procurement", now=instant)
        return [hit.id for hit in ranked.hits]

    with monkeypatch.context() as patch:
        patch.setattr(retrieval, "_eligible_full_text", unexpected_rebuild)
        assert hits(before) == [prior.id]
    source.write_text(later.model_dump_json(), encoding="utf-8")
    import_jsonl(store, source)
    assert hits(before) == [prior.id]
    assert not hits(after)
