from datetime import UTC, datetime

from test_news_import import record, write_batch

from news_rag.import_news import import_jsonl
from news_rag.store import NewsStore


def test_evaluation_separates_recall_selection_evidence_and_unrelated_questions(tmp_path):
    from news_rag.evaluate_stock_qa import StockQuestion, evaluate_stock_qa

    store = NewsStore(tmp_path / "news.sqlite3")
    first = record(id="q2", title="輝達第二季財報", aliases=["輝達"],
                   body="資料中心營收增加。", published_at="2026-11-16",
                   stocks=[dict(market="US", symbol="NVDA")])
    second = dict(first, id="q3", url="https://example.org/q3", title="輝達第三季財報",
                  published_at="2026-11-25")
    import_jsonl(store, write_batch(tmp_path / "stock.jsonl", first, second))
    labels = [{"news_id": key, "stock": {"market": "US", "symbol": "NVDA"}} for key in ("q2", "q3")]
    questions = [StockQuestion.model_validate(question) for question in [
        dict(id="unique", question="輝達第二季財報後股價怎麼走？", expected="resolved",
             targets=labels[:1], quotes=[dict(news_id="q2", quote="資料中心營收增加")]),
        dict(id="ambiguous", question="輝達財報後股價怎麼走？", expected="ambiguous",
             targets=labels),
        dict(id="wrong_version", question="輝達第二季財報後股價怎麼走？", expected="resolved",
             targets=labels[1:]),
        dict(id="future", question="輝達第三季財報後股價怎麼走？", expected="insufficient",
             as_of="2026-11-20"),
    ]]
    report = evaluate_stock_qa(store, questions, datetime(2026, 11, 28, tzinfo=UTC))
    keyword = report["keyword"]
    assert keyword["metrics"]["recall_questions"] == 3
    assert keyword["metrics"]["recall_at_5"] == 2 / 3
    assert keyword["metrics"]["selected_correct"] == 1
    assert keyword["metrics"]["selection_questions"] == 2
    assert keyword["metrics"]["evidence_correct"] == 1
    assert keyword["metrics"]["ambiguous_correct"] == 1
    assert keyword["metrics"]["insufficient_correct"] == 1
    assert keyword["metrics"]["future_news_hits"] == 0
    assert keyword["metrics"]["future_price_legs"] == 0
