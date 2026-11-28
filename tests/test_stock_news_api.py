import json
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from test_market_import import market_payload
from test_news_import import record, write_batch

from api.main import app
from news_rag.import_news import import_jsonl
from news_rag.store import NewsStore


def test_news_deduplicates_edgar_index_and_primary_document():
    from news_rag.models import NewsRecord
    from news_rag.retrieval import same_story

    base = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/"
    index = NewsRecord.model_validate(record(url=base + "0001045810-26-000090-index.htm"))
    filing = NewsRecord.model_validate(record(url=base + "nvda-20261122.htm", summary="另一份摘要"))
    assert same_story(index, filing)


def test_stock_news_selection_and_historical_cutoff(tmp_path, monkeypatch):
    from news_rag.import_market import import_market_batch

    store = NewsStore(tmp_path / "news.sqlite3")
    monkeypatch.setenv("NEWS_DB_PATH", str(store.path))
    item = record(
        published_at="2026-11-16T16:00:00-05:00",
        stocks=[{"market": "US", "symbol": "NVDA"}],
    )
    updated = dict(item, id="revision", title="NVIDIA 黃仁勳復職",
                   revision_public_at="2026-11-17T17:00:00-05:00")
    second = dict(item, id="amd", url="https://example.org/amd", stocks=[
        {"market": "US", "symbol": "NVDA"}, {"market": "US", "symbol": "AMD"},
    ])
    import_jsonl(store, write_batch(tmp_path / "news.jsonl", item, updated, second))
    path = tmp_path / "market.json"
    path.write_text(json.dumps(market_payload()), encoding="utf-8")
    import_market_batch(store, path)
    client = TestClient(app)
    found = client.post("/stock-news/search", json={"query": "nvda", "as_of": "2026-11-17"})
    assert found.status_code == 200
    assert {row["news_id"] for row in found.json()["candidates"]} == {"release", "amd"}
    assert found.json()["detail"] is None
    earlier = client.post("/stock-news/search", json={
        "query": "NVIDIA 黃仁勳復職", "as_of": "2026-11-17",
    })
    assert earlier.json() == {"candidates": [], "detail": None}
    assert client.post("/stock-news/search", json={"query": "NVDA 無此新聞"}).json()[
        "candidates"
    ] == []
    selection = {"news_id": "release", "stock": {"market": "US", "symbol": "NVDA"}}
    result = client.post("/stock-news/reaction", json={**selection, "as_of": "2026-11-17"})
    assert result.json()["reaction"]["windows"][0]["stock"]["status"] == "pending"
    assert client.post("/stock-news/reaction", json=selection).status_code == 404
    result = client.post("/stock-news/reaction", json={**selection, "news_id": "revision"})
    assert datetime.fromisoformat(result.json()["public_at"]) == datetime(
        2026, 11, 17, 22, tzinfo=UTC,
    )


def test_stock_news_source_precision_and_body_without_market_data(tmp_path, monkeypatch):
    store = NewsStore(tmp_path / "news.sqlite3")
    monkeypatch.setenv("NEWS_DB_PATH", str(store.path))
    original = "Vera Rubin 平台開始量產，首批將出貨給雲端客戶。"
    import_jsonl(store, write_batch(tmp_path / "news.jsonl", record(
        published_at="2026-07-16", body=original, stocks=[{"market": "TW", "symbol": "2330"}],
    )))
    client = TestClient(app)
    for query in ("vera rubin", "輝達", "2330"):
        response = client.post("/stock-news/search", json={"query": query}).json()
        assert response["detail"]["precision"] == "date"
        assert response["detail"]["evidence"] == original
        assert response["detail"]["reaction"] is None
    assert client.post("/stock-news/search", json={"query": "23301"}).json()["candidates"] == []
