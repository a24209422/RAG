import json
from datetime import date
from pathlib import Path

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


def test_article_hit_does_not_count_as_passage_hit(news_db, tmp_path):
    from datetime import UTC, datetime

    from test_news_import import record, write_batch
    from test_news_retrieval import Encoder

    from news_rag.embeddings import rebuild_vectors
    from news_rag.evaluate import evaluate
    from news_rag.import_news import import_jsonl

    class MatchEncoder(Encoder):
        def embed_query(self, text):
            return [1.0, 0.0]

    quote = "測試一共六週。"
    article = record(body=quote + "甲" * 250 + "\n\n相鄰段落才有的內容。" + "乙" * 250)
    import_jsonl(news_db, write_batch(tmp_path / "body.jsonl", article))
    provider = MatchEncoder()
    rebuild_vectors(news_db, provider)
    rebuild_vectors(news_db, provider, strategy="summary")
    question = {"id": "q", "question": "Vera Rubin", "relevant_ids": ["release"]}
    questions = [
        dict(question, relevant_passages=[{"id": "release", "quote": quote}]),
        dict(question, id="neighbor", relevant_passages=[
            {"id": "release", "quote": "相鄰段落才有的內容。"},
        ]),
    ]
    report = evaluate(news_db, questions, datetime(2026, 11, 27, tzinfo=UTC), provider,
                      compare_body=True)
    assert report["summary"]["metrics"]["recall_at_5"] == 1.0
    assert report["body"]["metrics"]["recall_at_5"] == 1.0
    assert report["summary"]["metrics"]["evidence_hit_at_5"] == 0.0
    assert report["body"]["metrics"]["evidence_hit_at_5"] == 0.5
    assert [question["passage_hit"] for question in report["body"]["questions"]] == [True, False]


def test_body_evaluation_quotes_exist_in_source_bodies():
    directory = Path("data/news")
    records = {}
    for batch in ("seed", "update"):
        items = [json.loads(line) for line in (directory / f"{batch}.jsonl").read_text(
            encoding="utf-8",
        ).splitlines()]
        assert any(item.get("body") for item in items)
        records.update((item["id"], item) for item in items)
    questions = [json.loads(line) for line in (directory / "eval-body.jsonl").read_text(
        encoding="utf-8",
    ).splitlines()]
    assert len(questions) >= 3
    for question in questions:
        for label in question["relevant_passages"]:
            item = records[label["id"]]
            assert label["quote"] in item["body"]
            assert label["quote"] not in item["summary"]


def test_comparison_uses_one_snapshot_when_body_is_backfilled(news_db, tmp_path):
    from datetime import UTC, datetime

    from test_news_import import record, write_batch
    from test_news_retrieval import Encoder

    from news_rag.embeddings import rebuild_vectors
    from news_rag.evaluate import evaluate
    from news_rag.import_news import import_jsonl

    class UpdatingEncoder(Encoder):
        changed = False

        def embed_query(self, text):
            if not self.changed:
                path = write_batch(tmp_path / "backfill.jsonl", record(body="新補錄的正文。"))
                assert import_jsonl(news_db, path).backfilled == 1
                self.changed = True
            return super().embed_query(text)

    provider = UpdatingEncoder()
    with news_db.connection() as db:
        assert db.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    rebuild_vectors(news_db, provider, strategy="summary")
    rebuild_vectors(news_db, provider, strategy="body")
    questions = [{"id": "q", "question": "Vera Rubin", "relevant_ids": ["release"]}]
    report = evaluate(news_db, questions, datetime(2026, 11, 27, tzinfo=UTC), provider,
                      compare_body=True)
    assert provider.changed
    assert report["summary"]["questions"] == report["body"]["questions"]


@pytest.fixture
def news_db(tmp_path):
    from test_news_import import record, write_batch

    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    import_jsonl(store, write_batch(tmp_path / "test.jsonl", record()))
    return store
