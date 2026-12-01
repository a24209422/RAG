from datetime import UTC, date, datetime
from pathlib import Path

import pytest

NOW = datetime(2026, 11, 27, tzinfo=UTC)


class Encoder:
    profile_key = "test-1"

    def count_tokens(self, text):
        return len(text) + 2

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


@pytest.fixture
def rerank_news(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    class ConstantEncoder(Encoder):
        def embed_documents(self, texts):
            return [self.embed_query("") for _ in texts]

    store = NewsStore(tmp_path / "rerank.sqlite3")
    rows = [
        record(id=f"news-{i}", url=f"https://example.org/{i}", event_id=f"event-{i}",
               title="Rubin", summary=f"摘要 {i}", published_at="2026-11-10",
               body="可引用的原文。" if i == 5 else None)
        for i in range(6)
    ]
    rows += [
        dict(rows[0], id="syndicated", url="https://example.org/syndicated"),
        dict(rows[5], id="future", url="https://example.org/future", title="下週的原文",
             published_at="2026-11-26"),
        dict(rows[0], id="revision", title="修訂版本", revision_public_at="2026-11-26"),
    ]
    import_jsonl(store, write_batch(tmp_path / "rerank.jsonl", *rows))
    provider = ConstantEncoder()
    rebuild_vectors(store, provider)
    return store, dict(provider=provider, as_of=date(2026, 11, 20), now=NOW)


def test_rerank_promotes_candidate_and_preserves_evidence(rerank_news):
    from news_rag.retrieval import retrieve

    store, options = rerank_news

    class Reranker:
        def score(self, query, texts):
            assert query == "Rubin"
            assert len(texts) == 6
            assert "Rubin\n摘要 0" in texts
            assert "Rubin\n可引用的原文。" in texts
            assert all("修訂版本" not in text and "下週的原文" not in text for text in texts)
            return [float("原文" in text) for text in texts]

    assert [hit.id for hit in retrieve(store, "Rubin", **options).hits] == [
        "news-0", "news-1", "news-2", "news-3", "news-4",
    ]
    result = retrieve(store, "Rubin", reranker=Reranker(), **options)
    assert [hit.id for hit in result.hits] == ["news-5", "news-0", "news-1", "news-2", "news-3"]
    assert set(result.passages) == {"news-5"}
    match = result.passages["news-5"]
    assert match.match == result.hits[0].body[match.start:match.end] == "可引用的原文。"


@pytest.mark.parametrize("bad_score", [
    None, float("nan"), float("inf"), RuntimeError("model"), IndexError("model"),
])
def test_rerank_preserves_rrf_on_invalid_scores(rerank_news, bad_score):
    from news_rag.retrieval import retrieve

    store, options = rerank_news

    class Reranker:
        def score(self, query, texts):
            if isinstance(bad_score, Exception):
                raise bad_score
            return [] if bad_score is None else [bad_score] * len(texts)

    assert retrieve(store, "Rubin", reranker=Reranker(), **options) == (
        retrieve(store, "Rubin", **options)
    )
    with pytest.raises(ValueError, match="重排"):
        retrieve(store, "Rubin", reranker=Reranker(), strict_rerank=True, **options)


def test_rerank_skips_empty_single_and_keyword(rerank_news, tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    class Reranker:
        def score(self, query, texts):
            pytest.fail("候選不足或使用全文時不需要重排")

    store = NewsStore(tmp_path / "single.sqlite3")
    _, options = rerank_news
    import_jsonl(store, write_batch(tmp_path / "single.jsonl", record(published_at="2026-11-10")))
    assert retrieve(store, "Rubin", reranker=Reranker(), **options).mode == "keyword"
    rebuild_vectors(store, options["provider"])
    assert len(retrieve(store, "Rubin", reranker=Reranker(), **options).hits) == 1
    assert not retrieve(store, "Rubin", reranker=Reranker(), topic="taiwan_supply_chain",
                        **options).hits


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


def test_body_and_summary_snapshots_coexist_and_body_backfill_invalidates_only_body(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors, vector_rank
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    body = "甲" * 250 + "。\n\n" + "乙" * 250 + "。"
    batch = write_batch(tmp_path / "news.jsonl", record(body=body),
                        record(id="other", url="https://example.org/other"))
    import_jsonl(store, batch)
    provider = Encoder()
    assert rebuild_vectors(store, provider) == 3
    assert rebuild_vectors(store, provider, strategy="summary") == 2
    with store.connection() as db:
        assert vector_rank(db, {"release"}, provider, "查詢") == []
        assert vector_rank(db, {"release"}, provider, "查詢", strategy="summary") == []
    write_batch(batch, record(id="other", url="https://example.org/other", body="補錄正文。"))
    import_jsonl(store, batch)
    with store.connection() as db:
        assert vector_rank(db, {"release"}, provider, "查詢") is None
        assert vector_rank(db, {"release"}, provider, "查詢", strategy="summary") == []


def test_partial_chunk_index_falls_back(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    path = write_batch(tmp_path / "news.jsonl", record(body="甲" * 250 + "\n\n" + "乙" * 250))
    import_jsonl(store, path)
    provider = Encoder()
    assert rebuild_vectors(store, provider) == 2
    with store.connection() as db:
        db.execute("DELETE FROM news_passage_vectors WHERE ordinal = 1")
    assert retrieve(store, "Vera Rubin", now=NOW, provider=provider).mode == "keyword"


def test_summary_vector_does_not_have_neighbor_positions(news_store):
    from news_rag.embeddings import VectorHit, neighbor_span

    hit = VectorHit("article", None, 1.0, None, None)
    with news_store.connection() as db, pytest.raises(ValueError, match="沒有正文位置"):
        neighbor_span(db, Encoder.profile_key, "summary", hit)


@pytest.mark.parametrize("bad_end", ["damage", 9999])
def test_damaged_body_offsets_use_keyword_results(tmp_path, bad_end):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = write_batch(tmp_path / "news.jsonl", record(body="復職報告。"))
    import_jsonl(store, batch)
    provider = Encoder()
    rebuild_vectors(store, provider)
    with store.connection() as db:
        db.execute("UPDATE news_passage_vectors SET end = ?", (bad_end,))
    result = retrieve(store, "Vera Rubin", provider=provider, now=NOW)
    assert result.mode == "keyword"
    assert [item.id for item in result.hits] == ["release"]
    assert result.passages == {}


def test_rebuild_rejects_concurrent_body_backfill(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    batch = write_batch(tmp_path / "news.jsonl", record())
    import_jsonl(store, batch)

    class UpdatingEncoder(Encoder):
        def embed_documents(self, texts):
            import_jsonl(store, write_batch(batch, record(body="正文補錄。")))
            return super().embed_documents(texts)

    with pytest.raises(ValueError, match="語料已變更"):
        rebuild_vectors(store, UpdatingEncoder())


@pytest.mark.parametrize("matching_chunk", [0, 1, 2])
def test_body_hits_are_grouped_by_visible_article(tmp_path, matching_chunk):
    from test_news_import import record, write_batch

    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    parts = [f"關鍵{index}" + "甲" * 245 + "。" for index in range(3)]
    first = record(published_at="2026-11-10", body="\n\n".join(parts))
    newer = dict(first, id="future", body="未來版本的關鍵", revision_public_at="2026-11-22")
    second = record(id="second", url="https://example.org/second", published_at="2026-11-10",
                    summary="另一篇獨立報導。", body="第二篇的關鍵")
    store = NewsStore(tmp_path / "news.sqlite3")
    import_jsonl(store, write_batch(tmp_path / "news.jsonl", first, newer, second))

    class BodyEncoder(Encoder):
        def embed_documents(self, texts):
            return [[1.0, 0.0] if parts[matching_chunk] in text else
                     [0.95, 0.1] if "關鍵" in text else [0.0, 1.0] for text in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    provider = BodyEncoder()
    rebuild_vectors(store, provider)
    result = retrieve(store, "條件", as_of=date(2026, 11, 20), limit=2, provider=provider, now=NOW)
    assert [item.id for item in result.hits] == ["release", "second"]
    passage = result.passages["release"]
    assert passage.match == parts[matching_chunk]
    assert passage.context == "\n\n".join(parts[max(0, matching_chunk - 1):matching_chunk + 2])
    assert first["body"][passage.start:passage.end] == passage.match
    assert result.passages["second"].context == second["body"]
    assert all("未來版本" not in item.context for item in result.passages.values())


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


def test_edgar_index_and_primary_document_are_same_story():
    from test_news_import import record

    from news_rag.models import NewsRecord
    from news_rag.retrieval import same_story

    base = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/"
    index = NewsRecord.model_validate(record(url=base + "0001045810-26-000090-index.htm"))
    filing = NewsRecord.model_validate(record(url=base + "nvda-20261122.htm", summary="另一份摘要"))
    assert same_story(index, filing)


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
    for damage in ("UPDATE news_passage_vectors SET vector = '[0, 0]'",
                   "DELETE FROM news_passage_vectors WHERE id = 'nvidia-ceo-resign-8k'"):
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
