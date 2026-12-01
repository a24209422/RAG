import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from news_rag.store import NewsStore


def test_analog_question_reports_missing_snapshot(tmp_path, monkeypatch):
    db =tmp_path / "db.sqlite3"
    with NewsStore(db).connection():
        pass
    monkeypatch.setenv("NEWS_DB_PATH", str(db))
    answer = TestClient(app).post("/news/ask", json={
        "question": "AI 晶片出口限制消息出來後，接下來五天可能怎麼走？",
    }).json()
    assert answer["analog_context"]["status"] == "missing_snapshot"
    assert answer["analog_context"]["forecast_status"] == "unvalidated"


def test_market_shorthand_keeps_both_markets():
    from news_rag.ai_event_analogs import parse_analog_query

    query = parse_analog_query("AI 算力採購後，台美股供應商過去通常怎麼走？")
    assert query is not None
    assert query.market is None
    assert query.relation == "supplier"


def test_analogs_count_event_once_and_exclude_later_anchor(tmp_path: Path, monkeypatch):
    from news_rag.ai_event_analogs import AnalogQuery, find_event_analogs
    from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
    from news_rag.research_corpus import import_research_news

    path = tmp_path / "source.jsonl"
    entries = []
    for key, event, day in (("a", "one", 2), ("b", "one", 3), ("c", "two", 4)):
        url = f"https://example.com/{key}"
        instant = f"2025-01-0{day}T12:00:00Z"
        entries.append({
            "record": {
                "id": key, "event_id": event, "url": url,
                "title": "AI model price cut", "summary": "New inference prices.",
                "publisher": "Example", "source_kind": "company", "language": "en",
                "topics": ["global_ai"], "published_at": instant, "source_timezone": "UTC",
                "claim_status": "confirmed",
            },
            "available_at": instant, "event_type": "model_pricing",
            "links": [{
                "event_id": event, "news_id": key, "stock": {"market": "TW", "symbol": "2330"},
                "relation": "supplier", "verified_at": instant, "evidence_url": url,
            }],
        })
    path.write_text("\n".join(map(json.dumps, entries)), encoding="utf-8")
    prepare_research_news(ResearchCorpusConfig(
        start="2025-01-01", end="2025-01-10", sources={"test": path}, universe_version="test",
    ), output=tmp_path)
    store = NewsStore(tmp_path / "db.sqlite3")
    import_research_news(store, tmp_path / "manifest.json")
    report = find_event_analogs(
        store, AnalogQuery(event_type="model_pricing", market="TW", relation="supplier",
                           anchor_event_id="two"),
        upper=datetime(2025, 1, 8, tzinfo=UTC),
    )
    assert report.status == "insufficient"
    assert report.independent_events == 1
    assert len(report.cases) == 1
    assert report.cases[0].news_url == "https://example.com/a"
    assert report.statistics[0].missing == 1
    monkeypatch.setenv("NEWS_DB_PATH", str(store.path))
    answer = TestClient(app).post("/news/ask", json={
        "question": "截至 2025-01-02，AI 模型降價後台股供應商過去怎麼走？",
    }).json()
    assert answer["analog_context"]["independent_events"] == 1
