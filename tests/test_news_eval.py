from datetime import date

import pytest


def test_eval_metrics_on_known_rankings():
    from test_news_import import record

    from news_rag.evaluate import metrics
    from news_rag.models import NewsRecord

    first = NewsRecord.model_validate(record(id="a", published_at="2026-11-12",
                                             syndication_key="wire"))
    second = NewsRecord.model_validate(record(id="b", published_at="2026-11-23",
                                              syndication_key="wire"))
    got = metrics([(["a"], [first], date(2026, 11, 20)),
                   (["b", "c"], [second, first], date(2026, 11, 20)),
                   ([], [], None)])
    assert got["recall_at_5"] == 0.75
    assert got["duplicate_hits"] == got["after_cutoff_hits"] == got["empty_correct"] == 1


def test_eval_flags_missing_hybrid_index(news_db):
    from datetime import UTC, datetime

    from test_news_retrieval import Encoder

    from news_rag.evaluate import evaluate

    with pytest.raises(ValueError, match="向量索引"):
        evaluate(news_db, [{"id": "q", "question": "Rubin", "relevant_ids": ["release"]}],
                 datetime(2026, 11, 27, tzinfo=UTC), Encoder())


@pytest.fixture
def news_db(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    import_jsonl(store, write_batch(tmp_path / "test.jsonl", record()))
    return store
