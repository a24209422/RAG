import json
import sqlite3
from datetime import UTC, date, datetime

import pytest

from news_rag.figures.kb_store import (
    KbFigure,
    figure_profile_keys,
    nearest_figures,
    replace_source,
)
from news_rag.import_news import import_jsonl
from news_rag.retrieval import visibility_upper
from news_rag.store import NewsStore


def news(**overrides):
    return {
        "id": "tsmc-2026q3", "url": "https://example.org/tsmc-2026q3",
        "title": "台積電 2026 第三季法說", "summary": "第三季營收創新高。",
        "publisher": "TSMC", "source_kind": "company", "language": "zh",
        "topics": ["taiwan_supply_chain"], "aliases": ["台積電"],
        "published_at": "2026-10-16T14:00:00+08:00", "source_timezone": "Asia/Taipei",
        "event_id": "tsmc-2026q3", "claim_status": "confirmed", **overrides,
    }


def seeded_store(tmp_path):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    rows = [
        news(),
        news(id="tsmc-2026q4", url="https://example.org/tsmc-2026q4",
             title="台積電 2026 第四季法說", event_id="tsmc-2026q4",
             published_at="2027-01-15T14:00:00+08:00", topics=["global_ai"]),
    ]
    batch.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import_jsonl(store, batch)
    return store


def figure(figure_id, news_id="tsmc-2026q3", source_id="tsmc-q3", **overrides):
    values = dict(
        id=figure_id, news_id=news_id, kind="chart", source_id=source_id, page=3,
        period="2026Q3", sha256="0" * 64, text="營收趨勢", credit="TSMC",
        source_url="https://example.org/tsmc-q3.pdf",
    )
    return KbFigure(**(values | overrides))


UPPER = visibility_upper(date(2027, 2, 1), datetime(2027, 2, 1, tzinfo=UTC))


def test_nearest_figures_ranks_by_cosine(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [
            (figure("far"), [0.0, 1.0, 0.0]),
            (figure("near"), [1.0, 0.1, 0.0]),
            (figure("exact"), [2.0, 0.0, 0.0]),
        ], "voyage-test")
        hits = nearest_figures(db, [1.0, 0.0, 0.0], upper=UPPER, profile_key="voyage-test")
    assert [hit.figure.id for hit in hits] == ["exact", "near", "far"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[2].score == pytest.approx(0.0, abs=1e-6)
    assert hits[0].figure == figure("exact")


def test_nearest_figures_hides_figures_after_cutoff(tmp_path):
    store = seeded_store(tmp_path)
    upper = visibility_upper(date(2026, 12, 1), datetime(2027, 2, 1, tzinfo=UTC))
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [(figure("q3"), [0.0, 1.0])], "voyage-test")
        replace_source(db, "tsmc-q4", [
            (figure("q4", news_id="tsmc-2026q4", source_id="tsmc-q4", period="2026Q4"),
             [1.0, 0.0]),
        ], "voyage-test")
        hits = nearest_figures(db, [1.0, 0.0], upper=upper, profile_key="voyage-test")
        assert [hit.figure.id for hit in hits] == ["q3"]
        # topic 篩選跟文字新聞一樣看 news_topics
        later = nearest_figures(db, [1.0, 0.0], upper=UPPER, profile_key="voyage-test",
                                topic="global_ai")
        assert [hit.figure.id for hit in later] == ["q4"]


def test_nearest_figures_filters_profile_and_limit(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [
            (figure("a"), [1.0, 0.0]), (figure("b"), [0.9, 0.1]), (figure("c"), [0.5, 0.5]),
        ], "voyage-test")
        assert [hit.figure.id for hit in nearest_figures(
            db, [1.0, 0.0], upper=UPPER, profile_key="voyage-test", limit=2,
        )] == ["a", "b"]
        assert nearest_figures(db, [1.0, 0.0], upper=UPPER, profile_key="other") == []


def test_replace_source_drops_old_rows(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [(figure("old"), [1.0, 0.0])], "voyage-test")
        replace_source(db, "other", [(figure("keep", source_id="other"), [0.0, 1.0])],
                       "voyage-test")
        replace_source(db, "tsmc-q3", [(figure("new"), [1.0, 0.0])], "voyage-test")
        ids = {row["id"] for row in db.execute("SELECT id FROM figures")}
        vector_ids = {row[0] for row in db.execute("SELECT figure_id FROM figure_vectors")}
    assert ids == {"new", "keep"}
    assert vector_ids == {"new", "keep"}


def test_replace_source_rolls_back_on_failure(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [(figure("old"), [1.0, 0.0])], "voyage-test")
    with store.connection() as db:
        with pytest.raises(sqlite3.IntegrityError):
            replace_source(db, "tsmc-q3", [
                (figure("new"), [1.0, 0.0]), (figure("bad", news_id="missing"), [1.0, 0.0]),
            ], "voyage-test")
        ids = {row["id"] for row in db.execute("SELECT id FROM figures")}
    assert ids == {"old"}


def test_figure_requires_existing_news(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        with pytest.raises(sqlite3.IntegrityError):
            replace_source(db, "tsmc-q3", [(figure("x", news_id="missing"), [1.0, 0.0])],
                           "voyage-test")


def test_profile_keys_reports_what_was_built(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        assert figure_profile_keys(db) == set()
        replace_source(db, "tsmc-q3", [(figure("a"), [1.0, 0.0])], "voyage-a")
        replace_source(db, "other", [(figure("b", source_id="other"), [1.0, 0.0])], "voyage-b")
        assert figure_profile_keys(db) == {"voyage-a", "voyage-b"}


def test_kb_figure_ocr_text_round_trips(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        replace_source(db, "tsmc-q3", [(figure("a", ocr_text="59.5 12.3"), [1.0, 0.0, 0.0])],
                       "profile")
        [hit] = nearest_figures(db, [1.0, 0.0, 0.0], upper=UPPER, profile_key="profile")
    assert hit.figure.ocr_text == "59.5 12.3"


def test_old_database_gets_ocr_text_column(tmp_path):
    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE news (id TEXT PRIMARY KEY, url TEXT NOT NULL, visible_at TEXT NOT NULL,
                           record TEXT NOT NULL, UNIQUE (url, visible_at));
        CREATE TABLE figures (
            id TEXT PRIMARY KEY, news_id TEXT NOT NULL REFERENCES news(id),
            kind TEXT NOT NULL CHECK (kind IN ('photo','chart')), source_id TEXT NOT NULL,
            page INTEGER, period TEXT, sha256 TEXT NOT NULL, text TEXT NOT NULL,
            credit TEXT NOT NULL, source_url TEXT NOT NULL
        );
        INSERT INTO news VALUES ('n', 'u', 't', '{}');
        INSERT INTO figures VALUES ('f', 'n', 'chart', 's', 1, NULL, 'h', 't', 'c', 'u');
    """)
    old.commit()
    old.close()
    with NewsStore(path).connection() as db:
        columns = [row["name"] for row in db.execute("PRAGMA table_info(figures)")]
        assert "ocr_text" in columns
        assert db.execute("SELECT ocr_text FROM figures WHERE id = 'f'").fetchone()[0] == ""
