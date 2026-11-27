from datetime import UTC, date, datetime
from pathlib import Path

import pytest

NOW = datetime(2026, 11, 27, tzinfo=UTC)


class Encoder:
    profile_key = "test-1"

    def embed_documents(self, texts):
        return [[0.0, 1.0] if "復職" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, text):
        return [0.0, 1.0]


@pytest.fixture
def news_store(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    for name in ("seed", "update"):
        import_jsonl(store, Path(f"data/news/{name}.jsonl"))
    return store


def test_cutoff_applies_to_both_rankings(news_store):
    from news_rag.embeddings import rebuild_vectors
    from news_rag.retrieval import retrieve

    provider = Encoder()
    rebuild_vectors(news_store, provider)
    for encoder in (None, provider):
        result = retrieve(news_store, "黃仁勳誰代理 CEO", as_of=date(2026, 11, 20),
                          provider=encoder, now=NOW)
        ids = {item.id for item in result.hits}
        assert "nvidia-ceo-resign-8k" in ids
        assert not any("reinstate" in key for key in ids)
    assert result.mode == "hybrid"


def test_topic_filter_runs_after_revision_selection(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "version.sqlite3")
    batch = write_batch(tmp_path / "versions.jsonl", record(published_at="2026-11-10"),
                        record(id="revision", topics=["taiwan_supply_chain"],
                               published_at="2026-11-10", revision_public_at="2026-11-22"))
    import_jsonl(store, batch)
    old = retrieve(store, "Vera Rubin", topic="global_ai", as_of=date(2026, 11, 20), now=NOW)
    assert [item.id for item in old.hits] == ["release"]
    assert retrieve(store, "Vera Rubin", topic="global_ai", now=NOW).hits == []


def test_syndication_keeps_new_stage(news_store):
    from news_rag.retrieval import retrieve

    hits = retrieve(news_store, "黃仁勳 Jensen Huang 離任 復職", now=NOW).hits
    assert sum(item.syndication_key == "nvidia-reinstatement-release" for item in hits) == 1
    assert {item.event_stage for item in hits} >= {"離任與代理", "復職"}


def test_stale_vectors_fall_back(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "stale.sqlite3")
    path = write_batch(tmp_path / "item.jsonl", record())
    import_jsonl(store, path)
    provider = Encoder()
    rebuild_vectors(store, provider)
    assert retrieve(store, "Vera Rubin", now=NOW, provider=provider).mode == "hybrid"
    import_jsonl(store, write_batch(path, record(id="new", url="https://example.org/new")))
    assert retrieve(store, "Vera Rubin", now=NOW, provider=provider).mode == "keyword"


def test_rebuild_rejects_concurrent_import(news_store, tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl

    class UpdatingEncoder(Encoder):
        def embed_documents(self, texts):
            import_jsonl(news_store, write_batch(tmp_path / "new.jsonl", record()))
            return super().embed_documents(texts)

    with pytest.raises(ValueError, match="語料已變更"):
        rebuild_vectors(news_store, UpdatingEncoder())


def test_alias_variants_and_unknown_query(news_store):
    from news_rag.retrieval import retrieve

    for alias in ("黃仁勳", "Jensen Huang"):
        hits = retrieve(news_store, alias, now=NOW).hits
        assert "nvidia-ceo-resign-8k" in {item.id for item in hits}
    assert retrieve(news_store, "亞馬遜雨林青蛙", now=NOW).hits == []


def test_low_semantic_similarity_does_not_claim_evidence(news_store):
    from news_rag.embeddings import rebuild_vectors
    from news_rag.retrieval import retrieve

    class LowConfidenceEncoder(Encoder):
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.70, 0.7141428428]

    provider = LowConfidenceEncoder()
    rebuild_vectors(news_store, provider)
    result = retrieve(news_store, "亞馬遜雨林青蛙", now=NOW, provider=provider)
    assert result.mode == "hybrid"
    assert result.hits == []


def test_zero_query_vector_and_invalid_document_vectors(news_store):
    from news_rag.embeddings import rebuild_vectors
    from news_rag.retrieval import retrieve

    class ZeroQuery(Encoder):
        def embed_query(self, text):
            return [0.0, 0.0]

    class BrokenIndex(Encoder):
        def embed_documents(self, texts):
            return [[float("nan"), 0.0] for _ in texts]

    provider = ZeroQuery()
    rebuild_vectors(news_store, provider)
    assert retrieve(news_store, "Vera Rubin", now=NOW, provider=provider).mode == "keyword"
    with pytest.raises(ValueError, match="有限"):
        rebuild_vectors(news_store, BrokenIndex())


def test_close_title_and_equal_summary_grouped_but_stage_kept():
    from test_news_import import record

    from news_rag.models import NewsRecord
    from news_rag.retrieval import same_story

    title = "Vera Rubin NVL72 architecture begins full-scale production with Taiwanese partners"
    original = NewsRecord.model_validate(record(title=title, event_stage="量產"))
    copy = NewsRecord.model_validate(record(title=title + " x", event_stage="量產"))
    new = NewsRecord.model_validate(record(title=title + " x", event_stage="已出貨"))
    assert same_story(original, copy)
    assert not same_story(original, new)


def test_future_import_cannot_reorder_historical_keyword_hits(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "temporal.sqlite3")
    batch = tmp_path / "batch.jsonl"

    def article(key, title, published_at="2026-11-10"):
        return record(id=key, url=f"https://example.org/{key}", title=title,
                      published_at=published_at, aliases=[])

    import_jsonl(store, write_batch(batch, article("a", "apple"), article("b", "mango"),
                                   *(article(str(i), "filler") for i in range(3))))
    initial = retrieve(store, "apple mango", as_of=date(2026, 11, 20), now=NOW)
    import_jsonl(store, write_batch(batch, *(
        article(f"future-{i}", "apple", "2026-11-24") for i in range(20)
    )))
    repeated = retrieve(store, "apple mango", as_of=date(2026, 11, 20), now=NOW)
    assert [hit.id for hit in initial.hits] == [hit.id for hit in repeated.hits] == ["a", "b"]


def test_damaged_vector_index_uses_keyword_results(news_store):
    from news_rag.embeddings import rebuild_vectors
    from news_rag.retrieval import retrieve

    provider = Encoder()
    for damage in ("UPDATE news_vectors SET vector = '[0, 0]'",
                   "DELETE FROM news_vectors WHERE id = 'nvidia-ceo-resign-8k'"):
        rebuild_vectors(news_store, provider)
        with news_store.connection() as db:
            db.execute(damage)
        result = retrieve(news_store, "黃仁勳", now=NOW, provider=provider)
        assert result.mode == "keyword"
        assert "nvidia-ceo-resign-8k" in {hit.id for hit in result.hits}


def test_ceo_query_omits_unrelated_news_from_same_company(news_store):
    from news_rag.retrieval import retrieve

    result = retrieve(news_store, "誰代理 NVIDIA CEO？", as_of=date(2026, 11, 20), now=NOW)
    assert {item.id for item in result.hits} == {
        "nvidia-ceo-resign-8k", "nvidia-ceo-resign-release",
    }
