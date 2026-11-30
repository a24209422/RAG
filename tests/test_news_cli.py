import json
import os
import sys
from pathlib import Path

import pytest
from test_news_import import record, write_batch


def test_import_cli_returns_data_or_error(tmp_path, monkeypatch, capsys):
    from news_rag import import_news

    db, path = tmp_path / "news.sqlite3", tmp_path / "news.jsonl"
    monkeypatch.setattr(sys, "argv", ["import_news", "--db", str(db), str(path)])
    assert import_news.main() == 2
    assert "news.jsonl" in capsys.readouterr().err
    write_batch(path, record())
    assert import_news.main() == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 1


def test_eval_cli_with_fixed_snapshot(tmp_path, monkeypatch, capsys):
    from news_rag import evaluate, import_news
    from news_rag.store import NewsStore

    db, questions = tmp_path / "news.sqlite3", tmp_path / "eval.jsonl"
    import_news.import_jsonl(NewsStore(db), Path("data/news/seed.jsonl"))
    questions.write_text(
        '{"id":"one","question":"Vera Rubin","relevant_ids":["rubin-production"]}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["evaluate", "--db", str(db), "--questions",
                                    str(questions), "--snapshot-date", "2026-11-27"])
    assert evaluate.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["snapshot_date"] == "2026-11-27"
    assert output["strategies"]["filtered"]["metrics"]["recall_at_5"] == 1


def test_compare_body_cli_reports_missing_strategy(tmp_path, monkeypatch, capsys):
    from test_news_retrieval import Encoder

    from news_rag import evaluate
    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    db, questions = tmp_path / "news.sqlite3", tmp_path / "eval.jsonl"
    store = NewsStore(db)
    import_jsonl(store, write_batch(tmp_path / "seed.jsonl", record()))
    provider = Encoder()
    rebuild_vectors(store, provider, strategy="summary")
    questions.write_text('{"id":"one","question":"Vera Rubin","relevant_ids":["release"]}\n',
                         encoding="utf-8")
    monkeypatch.setattr(evaluate, "LocalEmbedding", lambda *_args, **_kwargs: provider)
    monkeypatch.setattr(sys, "argv", [
        "evaluate", "--db", str(db), "--questions", str(questions), "--snapshot-date",
        "2026-11-27", "--model-dir", str(tmp_path), "--compare-body",
    ])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 2
    assert "body 向量索引缺失或過期" in capsys.readouterr().err


@pytest.mark.skipif(not os.getenv("NEWS_TEST_E5_DIR"), reason="需要本機 E5 權重")
def test_e5_cli_rebuilds_searchable_vectors(tmp_path, monkeypatch, capsys):
    from datetime import UTC, datetime

    from news_rag import embeddings, import_news
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    directory = os.environ["NEWS_TEST_E5_DIR"]
    db = tmp_path / "news.sqlite3"
    store = NewsStore(db)
    import_news.import_jsonl(store, Path("data/news/seed.jsonl"))
    args = ["embeddings", "--db", str(db), "--model-dir", directory, "--model-family", "e5"]
    monkeypatch.setattr(sys, "argv", [*args, "--strategy", "summary"])
    assert embeddings.main() == 0
    assert '"indexed": 17' in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", args)
    assert embeddings.main() == 0
    assert json.loads(capsys.readouterr().out)["indexed"] >= 17
    provider = embeddings.LocalEmbedding(Path(directory), family="e5")
    response = retrieve(store, "Vera Rubin 涉及哪些台廠？",
                        now=datetime(2026, 11, 27, tzinfo=UTC), provider=provider)
    assert response.mode == "hybrid"
    assert "rubin-production" in {item.id for item in response.hits}
