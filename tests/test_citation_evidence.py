from datetime import UTC, date, datetime
from math import sqrt

import pytest
from test_news_import import record, write_batch

from news_rag.embeddings import rebuild_vectors
from news_rag.import_news import import_jsonl
from news_rag.retrieval import retrieve
from news_rag.store import NewsStore

NOW = datetime(2026, 11, 27, tzinfo=UTC)


class Encoder:
    profile_key = "citation-test"
    queries = 0

    def count_tokens(self, text):
        return len(text)

    def embed_documents(self, texts):
        scores = {"引文甲": 0.81, "引文乙": 0.89, "摘要甲": 0.71, "摘要乙": 0.96}
        return [
            [s, sqrt(1 - s * s)]
            for text in texts
            if (s := next((v for k, v in scores.items() if k in text), 0.9))
        ]

    def embed_query(self, text):
        self.queries += 1
        return [1, 0]


@pytest.mark.parametrize("summary_index", ["valid", "missing", "stale", "damaged"])
def test_citation_selection_preserves_article_order(tmp_path, summary_index):
    store = NewsStore(tmp_path / "news.sqlite3")
    rows = [
        record(
            id=str(i),
            url=f"https://example.org/{i}",
            event_id=str(i),
            title="Example",
            summary=summary,
            body=body,
            published_at="2026-11-01",
        )
        for i, (summary, body) in enumerate(
            [("摘要甲", "引文甲"), ("摘要乙", "引文乙"), ("只有摘要", None)]
        )
    ]
    import_jsonl(store, write_batch(tmp_path / "news.jsonl", *rows))
    model = Encoder()
    rebuild_vectors(store, model)
    if summary_index != "missing":
        rebuild_vectors(store, model, strategy="summary")
    with store.connection() as db:
        if summary_index == "stale":
            db.execute(
                "UPDATE news_passage_meta SET digest = 'stale' WHERE strategy = 'summary-v1'"
            )
        if summary_index == "damaged":
            db.execute("DELETE FROM news_passage_vectors WHERE strategy = 'summary-v1'")
    baseline = retrieve(store, "Example", provider=model, now=NOW)
    result = retrieve(store, "Example", provider=model, now=NOW, select_citation_evidence=True)
    assert result.hits == baseline.hits
    assert model.queries == 2
    if summary_index == "valid":
        assert list(result.passages) == ["0"]
        chosen = result.passages["0"]
        assert (chosen.match, chosen.start, chosen.end) == ("引文甲", 0, 3)
    else:
        assert result.passages == baseline.passages


def test_exact_sec_filing_preserves_cutoff(tmp_path):
    store = NewsStore(tmp_path / "news.sqlite3")
    rows = [
        record(
            id=f"sec-0001193125-26-00000{i}",
            event_id=f"event-{i}",
            url=f"https://www.sec.gov/Archives/edgar/data/789019/00011931252600000{i}/form.htm",
            title=f"Microsoft {form} 2026-07-29",
            publisher="Microsoft",
            source_kind="filing",
            aliases=["微軟", "MSFT"],
            published_at="2026-07-29T19:00:00Z",
        )
        for i, form in enumerate(("8-K", "10-K"))
    ]
    import_jsonl(store, write_batch(tmp_path / "filings.jsonl", *rows))
    for query in ("Microsoft 10-K filed 2026-07-29", "微軟在 2026 年 7 月 29 日申報的 10-K"):
        hits = retrieve(store, query, now=NOW, exact_sec_filing=True).hits
        assert [hit.id for hit in hits] == [rows[1]["id"]]
        assert not retrieve(
            store, query, now=NOW, as_of=date(2026, 7, 29), exact_sec_filing=True
        ).hits
    assert not retrieve(
        store, "Microsoft 10-K filed 2026-07-30", now=NOW, exact_sec_filing=True
    ).hits
    for ambiguous in (
        "Microsoft 10-K/A filed 2026-07-29",
        "Microsoft 10-K / A filed 2026-07-29",
        "Microsoft 10-K and S-1 filed 2026-07-29",
        "Microsoft 10-K filed 2026-07-290",
        "Microsoft 10-K filed 2026-07-29 and 2026-07-30",
    ):
        assert (
            retrieve(store, ambiguous, now=NOW, exact_sec_filing=True).hits
            == retrieve(store, ambiguous, now=NOW).hits
        )
    role_question = "Who is the acting CEO named in Microsoft 10-K filed 2026-07-29?"
    assert [
        hit.id for hit in retrieve(store, role_question, now=NOW, exact_sec_filing=True).hits
    ] == [rows[1]["id"]]


def test_evaluation_distinguishes_displayed_summary_and_context():
    from news_rag.evaluate_stock_qa import ResearchQuestion, _research_citations
    from news_rag.models import NewsRecord
    from news_rag.retrieval import PassageEvidence, RetrievalResult

    article = NewsRecord.model_validate(record(summary="正確營收", body="主要正文。相鄰引文。"))
    query = ResearchQuestion(
        id="quote",
        group="evidence",
        question="營收",
        expected_ids=[article.id],
        quotes=[
            {"news_id": article.id, "quote": "正確營收", "kind": "summary"},
            {"news_id": article.id, "quote": "相鄰引文", "kind": "passage"},
        ],
    )
    selected = PassageEvidence("主要正文。", article.body, 0, 5)
    metrics = _research_citations(
        query, RetrievalResult([article], "hybrid", {article.id: selected})
    )
    assert metrics["summary_hit"] is True
    assert metrics["displayed_summary_hit"] is False
    assert metrics["passage_hit"] is False


def test_cross_language_experiment_promotes_only_a_matching_issuer():
    from news_rag.citation_evidence import cross_language_order
    from news_rag.embeddings import VectorHit
    from news_rag.models import NewsRecord

    articles = [
        NewsRecord.model_validate(
            record(
                id=str(i),
                aliases=["TSMC", "離任"],
                stocks=[{"market": "TW", "symbol": "2330"}],
                language="en" if i < 5 else "zh",
            )
        )
        for i in range(6)
    ]
    chunks = {"5": (VectorHit("5", 0, 0.81, 0, 3),)}
    assert cross_language_order("TSMC Q3 results", articles, chunks)[0].id == "5"
    assert cross_language_order("Conference schedule", articles, chunks) == articles
    assert cross_language_order("離任", articles, chunks) == articles
    assert cross_language_order("TSMC and NVIDIA Q3 results", articles, chunks) == articles


def test_citation_evidence_labels_and_verbatim_only():
    from news_rag.answer import build_answer
    from news_rag.models import NewsRecord
    from news_rag.retrieval import PassageEvidence, RetrievalResult

    first = NewsRecord.model_validate(record(body="引用的句子。"))
    second = NewsRecord.model_validate(record(id="summary-only", summary="只有摘要"))
    span = PassageEvidence(first.body, first.body, 0, len(first.body))
    result = RetrievalResult([first, second], "hybrid", {first.id: span})
    response = build_answer("兩篇報告", result, label_citation_evidence=True)
    assert [statement.evidence_kind for statement in response.statements] == ["passage", "summary"]
    response = build_answer("逐字引用報告", result, label_citation_evidence=True)
    assert [statement.text for statement in response.statements] == ["引用的句子。"]
    assert [source.id for source in response.sources] == [first.id]
    assert (
        build_answer(
            "quote verbatim", RetrievalResult([second], "keyword"), label_citation_evidence=True
        ).status
        == "insufficient"
    )
    assert (
        build_answer(
            "找出 10-Q 原文", RetrievalResult([second], "keyword"), label_citation_evidence=True
        )
        .sources[0]
        .url
        == second.url
    )


def test_evaluation_does_not_count_summary_as_displayed_for_verbatim(tmp_path, monkeypatch):
    from news_rag import evaluate_stock_qa as evaluation
    from news_rag.models import NewsRecord
    from news_rag.retrieval import RetrievalResult

    article = NewsRecord.model_validate(record(summary="Correct summary"))
    query = evaluation.ResearchQuestion(
        id="verbatim",
        question="quote verbatim",
        group="evidence",
        expected_ids=[article.id],
        quotes=[{"news_id": article.id, "quote": article.summary, "kind": "summary"}],
    )
    result = RetrievalResult([article], "hybrid", citation_candidates={})
    monkeypatch.setattr(evaluation, "_visible_research_ids", lambda *args: {article.id})
    row = evaluation._citation_row(
        NewsStore(tmp_path / "news.sqlite3"), query, NOW, "fixed", result, result, 0
    )
    assert row["recall_at_5"] == 1
    assert row["displayed_summary_hit"] is False
    assert row["primary_evidence"] == {}


def test_evidence_comparison_requires_both_indices(tmp_path):
    import json

    from news_rag.evaluate_stock_qa import ResearchQuestion, evaluate_news_citations
    from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
    from news_rag.research_corpus import import_research_news

    article = record(title="Example", summary="摘要甲", body="引文甲", published_at="2026-11-01")
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"record": article, "rights": "body"}) + "\n", encoding="utf8")
    config = ResearchCorpusConfig(start="2026-11-01", end="2026-11-27", universe_version="test",
                                  sources={"test": source})
    output = tmp_path / "corpus"
    manifest = prepare_research_news(config, output=output)
    store = NewsStore(tmp_path / "research.sqlite3")
    import_research_news(store, output / "manifest.json")
    provider = Encoder()
    rebuild_vectors(store, provider)
    questions = [ResearchQuestion(
        id="q", question="Example", group="citation", expected_ids=[article["id"]],
        quotes=[{"news_id": article["id"], "quote": article["body"], "kind": "passage"}],
    )]
    options = (store, questions, NOW, manifest.snapshot_id, provider)
    with pytest.raises(ValueError, match="摘要向量索引"):
        evaluate_news_citations(*options, compare_evidence=True)
    rebuild_vectors(store, provider, strategy="summary")
    report = evaluate_news_citations(*options, compare_evidence=True)
    assert report["hybrid"]["metrics"]["passage_hit"] == 0
    assert report["hybrid_evidence"]["metrics"]["passage_hit"] == 1
    assert report["hybrid_cross_language"]["questions"][0]["hits"] == [article["id"]]
