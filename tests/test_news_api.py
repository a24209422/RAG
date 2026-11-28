from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import app

NOW = datetime(2026, 11, 27, tzinfo=UTC)
QUESTION = "黃仁勳 Jensen Huang 何時離任與復職？"


@pytest.fixture
def client(tmp_path, monkeypatch):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    db = tmp_path / "news.sqlite3"
    monkeypatch.setenv("NEWS_DB_PATH", str(db))
    monkeypatch.delenv("NEWS_EMBED_MODEL_DIR", raising=False)
    monkeypatch.delenv("NEWS_CHAT_URL", raising=False)
    monkeypatch.delenv("NEWS_CHAT_MODEL", raising=False)
    for name in ("seed", "update"):
        import_jsonl(NewsStore(db), Path(f"data/news/{name}.jsonl"))
    return TestClient(app)


def test_route_exists():
    assert "/news/ask" in app.openapi()["paths"]


def test_two_nvidia_announcement_dates(client, monkeypatch):
    from api.routers import news

    monkeypatch.setattr(news, "now", lambda: NOW)
    body = client.post("/news/ask", json={"question": QUESTION}).json()
    assert body["status"] == "ok"
    assert {event["event_date"] for event in body["timeline"]} >= {"2026-11-11", "2026-11-22"}
    dates = {source["published_at"][:10] for source in body["sources"]}
    assert dates >= {"2026-11-12", "2026-11-23"}


def test_cutoff_excludes_reinstatement_everywhere(client, monkeypatch):
    from api.routers import news

    monkeypatch.setattr(news, "now", lambda: NOW)
    result = client.post("/news/ask", json={"question": QUESTION, "as_of": "2026-11-20"})
    assert result.status_code == 200
    assert "Colette Kress" in str(result.json()["statements"])
    assert "2026-11-23" not in result.text
    assert not any(event["stage"] == "復職" for event in result.json()["timeline"])


def test_empty_index_and_no_hit(client, monkeypatch, tmp_path):
    from api.routers import news

    monkeypatch.setattr(news, "now", lambda: NOW)
    def request(text):
        return client.post("/news/ask", json={"question": text}).json()
    assert request("亞馬遜雨林青蛙")["status"] == "insufficient"
    monkeypatch.setenv("NEWS_DB_PATH", str(tmp_path / "empty.sqlite3"))
    assert request(QUESTION)["sources"] == []


@pytest.mark.parametrize("citation,expected", [
    ("nvidia-ceo-resign-8k", "generated"), ("unknown-source", "evidence"), (None, "evidence"),
])
def test_generator_citations_and_timeout(client, monkeypatch, citation, expected):
    import json

    from api.routers import news
    from news_rag.answer import ChatGenerator

    monkeypatch.setattr(news, "now", lambda: NOW)

    def answer(request):
        if citation is None:
            raise httpx.ReadTimeout("timeout", request=request)
        content = json.dumps([{"text": "依現有證據，Colette Kress 為代理 CEO。",
                               "source_ids": [citation]}])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    generator = ChatGenerator("https://example.org/chat", "test", None,
                              transport=httpx.MockTransport(answer))
    monkeypatch.setattr(news, "_generator", lambda settings: generator)
    body = client.post("/news/ask", json={"question": QUESTION, "as_of": "2026-11-20"}).json()
    assert body["answer_mode"] == expected
    available = {item["id"] for item in body["sources"]}
    assert all(set(item["source_ids"]) <= available for item in body["statements"])


@pytest.mark.parametrize("query", [{"question": "  "}, {"question": "x", "as_of": "tomorrow"}])
def test_rejects_invalid_request(client, query):
    assert client.post("/news/ask", json=query).status_code == 422


def test_long_imported_summary_can_be_displayed():
    from test_news_import import record

    from news_rag.answer import build_answer
    from news_rag.models import NewsRecord
    from news_rag.retrieval import RetrievalResult

    summary = "證據" * 2001
    item = NewsRecord.model_validate(record(summary=summary))
    result = build_answer("Vera Rubin", RetrievalResult([item], "keyword"))
    assert result.statements[0].text == summary
    assert result.timeline[0].text == summary


def test_body_match_reaches_evidence_and_generator(client, monkeypatch, tmp_path):
    import json

    from test_news_import import record, write_batch
    from test_news_retrieval import Encoder

    from api.routers import news
    from news_rag.answer import ChatGenerator
    from news_rag.embeddings import rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    class BodyEncoder(Encoder):
        def embed_documents(self, texts):
            return [[0.0, 1.0] if "測試期間" in text else [1.0, 0.0] for text in texts]

    store = NewsStore(tmp_path / "body.sqlite3")
    fragment = "外部合作夥伴的測試期間為六週。"
    article = record(body=fragment, published_at="2026-11-10", event_date="2026-11-10")
    import_jsonl(store, write_batch(tmp_path / "body.jsonl", article))
    provider = BodyEncoder()
    rebuild_vectors(store, provider)
    monkeypatch.setenv("NEWS_DB_PATH", str(store.path))
    monkeypatch.setenv("NEWS_EMBED_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(news, "now", lambda: NOW)
    monkeypatch.setattr(news, "_embedding", lambda _path: provider)
    payload = {"question": "測試有多長？"}
    evidence = client.post("/news/ask", json=payload).json()
    assert evidence["statements"] == [{"text": fragment, "source_ids": ["release"]}]
    assert evidence["timeline"][0]["text"] == article["summary"]
    assert evidence["sources"][0]["id"] == "release"

    def answer(request):
        message = json.loads(request.content)["messages"][-1]
        source, = json.loads(message["content"])["evidence"]
        assert source["passage"]["match"] == fragment
        assert source["passage"]["context"] == fragment
        content = json.dumps([{"text": "六週。", "source_ids": ["release"]}])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    generator = ChatGenerator("https://example.org/chat", "test", None,
                              transport=httpx.MockTransport(answer))
    monkeypatch.setattr(news, "_generator", lambda _settings: generator)
    generated = client.post("/news/ask", json=payload).json()
    assert generated["answer_mode"] == "generated"
    assert generated["statements"][0]["source_ids"] == ["release"]


def test_timeline_keeps_distinct_claims_on_same_day():
    from test_news_import import record

    from news_rag.answer import build_answer
    from news_rag.models import NewsRecord
    from news_rag.retrieval import RetrievalResult

    first = NewsRecord.model_validate(record(event_date="2026-11-23", summary="甲廠開始量產"))
    second = NewsRecord.model_validate(record(id="other", event_date="2026-11-23",
                                              summary="乙廠預告出貨"))
    answer = build_answer("Vera Rubin", RetrievalResult([first, second], "keyword"))
    assert {item.text: item.source_ids for item in answer.timeline} == {
        "甲廠開始量產": ["release"], "乙廠預告出貨": ["other"],
    }


def test_generated_insufficiency_is_not_presented_as_answer():
    from test_news_import import record

    from news_rag.answer import build_answer
    from news_rag.models import NewsRecord
    from news_rag.retrieval import RetrievalResult

    class Insufficient:
        def generate(self, question, evidence):
            return []

    evidence = NewsRecord.model_validate(record())
    result = build_answer("Vera Rubin 的未公開售價？",
                          RetrievalResult([evidence], "keyword"), Insufficient())
    assert result.status == "insufficient"
    assert result.answer_mode == "generated"
    assert result.statements == result.timeline == []
