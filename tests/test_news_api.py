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
    # 設定會讀本機 .env；明確指定開關，測試結果才不會隨開發者自己的 .env 改變。
    monkeypatch.setenv("NEWS_CITATION_EVIDENCE", "false")
    monkeypatch.setenv("NEWS_EXACT_SEC_FILING", "false")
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
    from news_rag.store import NewsStore

    empty = tmp_path / "empty.sqlite3"
    with NewsStore(empty).connection():
        pass
    monkeypatch.setenv("NEWS_DB_PATH", str(empty))
    assert request(QUESTION)["sources"] == []


@pytest.mark.parametrize("path,body", [
    ("/news/ask", {"question": QUESTION}),
    ("/stock-news/search", {"query": "NVIDIA"}),
    ("/stock-news/reaction", {"news_id": "x", "stock": {"market": "US", "symbol": "NVDA"}}),
])
def test_missing_database_returns_503_without_creating_file(client, monkeypatch, tmp_path,
                                                            path, body):
    # 路徑打錯時要明確報錯；以前會默默建出空檔，前端只看到「資料不足」。
    missing = tmp_path / "typo" / "missing.sqlite3"
    monkeypatch.setenv("NEWS_DB_PATH", str(missing))
    response = client.post(path, json=body)
    assert response.status_code == 503
    assert str(missing) in response.json()["detail"]
    assert not missing.parent.exists()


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
    monkeypatch.setattr(news, "_embedding", lambda *_args: provider)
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
        assert source.get("primary_evidence") == ("passage" if labeled_enabled else None)
        content = json.dumps([{"text": "六週。", "source_ids": ["release"]}])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    labeled_enabled = False
    generator = ChatGenerator("https://example.org/chat", "test", None,
                              transport=httpx.MockTransport(answer))
    monkeypatch.setattr(news, "_generator", lambda _settings: generator)
    generated = client.post("/news/ask", json=payload).json()
    assert generated["answer_mode"] == "generated"
    assert generated["statements"][0]["source_ids"] == ["release"]
    rebuild_vectors(store, provider, strategy="summary")
    monkeypatch.setenv("NEWS_CITATION_EVIDENCE", "true")
    labeled = client.post("/news/ask", json={"question": "逐字引用測試期間"}).json()
    assert labeled["statements"] == [{
        "text": fragment, "source_ids": ["release"], "evidence_kind": "passage",
    }]
    labeled_enabled = True
    assert client.post("/news/ask", json=payload).json()["answer_mode"] == "generated"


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


@pytest.fixture
def stock_api(tmp_path, monkeypatch):
    import json

    from test_market_import import market_payload
    from test_news_import import record, write_batch

    from news_rag.import_market import import_market_batch
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "stock.sqlite3")
    monkeypatch.setenv("NEWS_DB_PATH", str(store.path))
    monkeypatch.delenv("NEWS_EMBED_MODEL_DIR", raising=False)
    monkeypatch.setattr("api.routers.news.now", lambda: NOW)
    for market, symbol, benchmark in [("US", "NVDA", "SPY"), ("TW", "2330", "TAIEX")]:
        payload = market_payload()
        payload.update(market=market, batch_id=market)
        if market == "TW":
            for session in payload["sessions"]:
                session["close_at"] = session["trading_day"] + "T13:30:00+08:00"
            for row in payload["series"] + payload["closes"]:
                row["symbol"] = {"NVDA": symbol, "SPY": benchmark}[row["symbol"]]
        for row in payload["closes"]:
            row["source_url"] = f"https://example.org/{market}/{row['symbol']}/{row['trading_day']}"
            if row["symbol"] == benchmark and row["trading_day"] == "2026-11-17":
                row["price"] = 102
        path = tmp_path / f"{market}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        import_market_batch(store, path)
    item = record(id="resign", title="NVIDIA 黃仁勳離任", summary="黃仁勳離職。",
                  body="董事會接受黃仁勳的辭呈，並公布代理人。", aliases=["NVIDIA", "輝達"],
                  published_at="2026-11-16T16:00:00-05:00",
                  stocks=[dict(market="US", symbol="NVDA")])
    import_jsonl(store, write_batch(tmp_path / "stock.jsonl", item,
        dict(item, id="return", url="https://example.org/return", title="黃仁勳復職 NVIDIA",
             published_at="2026-11-23T08:30:00-05:00", body="財務長將繼續留任。",
             summary="董事會宣布復職。"),
        record(id="tsmc", url="https://example.org/tsmc", title="台積電公布第三季財報",
               summary="台積電公布上季營收。", aliases=["台積電"],
               published_at="2026-11-16T13:30:00+08:00",
               source_timezone="Asia/Taipei", stocks=[dict(market="TW", symbol="2330")]),
        record(id="amd", url="https://example.org/amd", title="AMD 公布第三季財報",
               aliases=["AMD"], published_at="2026-11-16T16:00:00-05:00",
               stocks=[dict(market="US", symbol="AMD")]),
    ))
    return TestClient(app)


@pytest.mark.parametrize(("question", "news_id", "market", "benchmark"), [
    ("黃仁勳離職對 NVIDIA 股價有什麼影響？", "resign", "US", "SPY"),
    ("台積電公布第三季財報後，2330 股價怎麼走？", "tsmc", "TW", "TAIEX"),
])
def test_stock_qa_sources_and_prices(stock_api, question, news_id, market, benchmark):
    result = stock_api.post("/news/ask", json={"question": question}).json()
    assert result["status"] == "ok"
    assert [row["id"] for row in result["sources"]] == [news_id]
    assert result["statements"][0]["source_ids"] == [news_id]
    context = result["stock_context"]
    assert context["status"] == "resolved"
    assert context["evidence_kind"] == ("passage" if news_id == "resign" else "summary")
    reaction = context["detail"]["reaction"]
    assert reaction["benchmark"] == {"symbol": benchmark, "market": market}
    assert reaction["base_day"] == "2026-11-16"
    first, fifth = reaction["windows"]
    assert float(first["stock"]["return_ratio"]) == -0.05
    assert float(first["benchmark"]["return_ratio"]) == 0.02
    assert float(fifth["stock"]["return_ratio"]) == 0.05
    assert first["benchmark"]["close_source_url"] == (
        f"https://example.org/{market}/{benchmark}/2026-11-17"
    )


def test_stock_qa_keeps_the_cutoff_when_selecting(stock_api):
    question = "NVIDIA 股價怎麼走？"
    result = stock_api.post("/news/ask", json={"question": question}).json()["stock_context"]
    assert result["status"] == "ambiguous"
    assert {row["news_id"] for row in result["candidates"]} == {"resign", "return"}
    selection = {"news_id": "return", "stock": {"market": "US", "symbol": "NVDA"}}
    result = stock_api.post("/news/ask", json={
        "question": question, "stock_selection": selection,
    }).json()
    assert result["stock_context"]["detail"]["news_id"] == "return"
    incorrect_stock = {**selection, "stock": {"market": "US", "symbol": "AMD"}}
    result = stock_api.post("/news/ask", json={
        "question": question, "stock_selection": incorrect_stock,
    }).json()
    assert result["stock_context"]["status"] == "insufficient"
    result = stock_api.post("/news/ask", json={
        "question": "截至 2026-11-17，" + question, "stock_selection": selection,
    }).json()
    assert result["stock_context"]["status"] == "insufficient"
    result = stock_api.post("/news/ask", json={
        "question": "截至 2026-11-17，黃仁勳離職後股價怎麼走？",
    }).json()
    assert [source["id"] for source in result["sources"]] == ["resign"]
    windows = result["stock_context"]["detail"]["reaction"]["windows"]
    assert [window["stock"]["status"] for window in windows] == ["pending", "pending"]


@pytest.mark.parametrize("cutoff", ["2026-11-20", "2026年11月20日"])
def test_stock_qa_uses_earlier_ceiling_when_inline_and_form_dates_differ(stock_api, cutoff):
    result = stock_api.post("/news/ask", json={
        "question": f"截至 {cutoff}，黃仁勳復職後 NVDA 股價怎麼走？", "as_of": "2026-11-27",
    }).json()
    assert result["stock_context"]["status"] == "insufficient"


def test_stock_qa_keeps_evidence_without_stock_closes(stock_api):
    result = stock_api.post("/news/ask", json={"question": "AMD 第三季財報後股價走勢？"}).json()
    assert result["stock_context"]["status"] == "resolved"
    assert result["sources"][0]["id"] == "amd"
    detail = result["stock_context"]["detail"]
    assert all(row["stock"]["status"] == "missing_close" for row in detail["reaction"]["windows"])


def test_stock_qa_does_not_cite_unrelated_board_detail(stock_api):
    result = stock_api.post("/news/ask", json={
        "question": "黃仁勳復職後，NVIDIA 股價怎麼走？",
    }).json()
    assert result["stock_context"]["detail"]["evidence"] is None
    assert result["stock_context"]["evidence_kind"] == "summary"
    assert result["statements"][0]["text"] == "董事會宣布復職。"
