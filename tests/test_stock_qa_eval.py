from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_news_import import record, write_batch

from news_rag.embeddings import INDEX_SQL, VectorHit
from news_rag.import_news import import_jsonl
from news_rag.models import NewsRecord
from news_rag.retrieval import PassageEvidence, RetrievalResult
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
    assert keyword["metrics"]["routed_consistent"] == 4


def test_evaluation_flags_question_the_api_routes_elsewhere(tmp_path):
    from news_rag.evaluate_stock_qa import StockQuestion, evaluate_stock_qa

    store = NewsStore(tmp_path / "news.sqlite3")
    with store.connection():
        pass
    # 同時符合股價題與類例題時，API 先走類例分支；直接測元件的評測看不出這個差異。
    question = StockQuestion(
        id="both", question="AI 晶片出口限制消息出來後，輝達股價接下來五天可能怎麼走？",
        expected="insufficient",
    )
    row, = evaluate_stock_qa(store, [question], datetime(2026, 11, 28, tzinfo=UTC))[
        "keyword"]["questions"]
    assert row["routed_consistent"] is False


@pytest.mark.parametrize("rerank", [False, True])
def test_news_citations_separates_candidate_and_passage_misses(tmp_path, monkeypatch, rerank):
    from news_rag import evaluate_stock_qa as evaluation
    from news_rag.prepare_research_news import ResearchCorpusConfig, prepare_research_news
    from news_rag.research_corpus import import_research_news

    rows = [
        NewsRecord.model_validate(record(id=f"hit-{i}", url=f"https://example.org/{i}"))
        for i in range(6)
    ]
    source = write_batch(tmp_path / "research.jsonl", *[
        {"record": row.model_dump(mode="json"), "rights": "link"} for row in rows
    ])
    output = tmp_path / "research"
    manifest = prepare_research_news(
        ResearchCorpusConfig(start="2026-11-20", end="2026-11-27",
                             universe_version="test", sources={"test": source}),
        output=output,
    )
    passage = PassageEvidence("相鄰句", "相鄰句，核對引文。", 0, 3)

    def retrieve(store, query, *, limit, provider, **kwargs):
        mode = "hybrid" if provider else "keyword"
        hits = [] if query == "沒有證據" else rows[:limit]
        if kwargs.get("reranker") and hits:
            assert kwargs["strict_rerank"]
            hits = [rows[-1], *hits[:4]]
        return RetrievalResult(hits, mode, {rows[0].id: passage} if hits else {})

    monkeypatch.setattr(evaluation, "retrieve", retrieve)
    store = NewsStore(tmp_path / "research.sqlite3")
    import_research_news(store, output / "manifest.json")
    questions = [
        evaluation.ResearchQuestion(
            id="candidate", question="候選排名", group="test", expected_ids=["hit-0", "hit-5"],
            quotes=[dict(news_id="hit-0", quote="核對引文", kind="passage")],
        ),
        evaluation.ResearchQuestion(id="empty", question="沒有證據", group="negative"),
        evaluation.ResearchQuestion(id="unrelated", question="誤召回", group="negative"),
    ]
    options = {"reranker": object()} if rerank else {}
    report = evaluation.evaluate_news_citations(
        store, questions, datetime(2026, 11, 28, tzinfo=UTC), manifest.snapshot_id, object(),
        **options,
    )
    data = report["hybrid"]
    assert data["questions"][0]["in_candidates_below_five"] == ["hit-5"]
    assert data["questions"][0]["passage_hit"] is False
    assert data["questions"][0]["candidate_passage_hit"] is False
    assert data["metrics"]["candidate_recall_at_20"] == 1
    assert data["metrics"]["candidate_passage_hit"] == 0
    assert data["metrics"]["recall_at_5"] == 0.5
    assert data["metrics"]["empty_correct"] == 1
    assert data["metrics"]["empty_questions"] == 2
    assert data["metrics"]["future_news_hits"] == 0
    if rerank:
        reranked = report["hybrid_rerank"]
        assert reranked["questions"][0]["candidates"] == data["questions"][0]["candidates"]
        assert reranked["questions"][0]["hits"][0] == "hit-5"
        assert reranked["metrics"]["recall_at_5"] == 1


def test_news_citation_cli_reports_both_question_digests(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from hashlib import sha256

    from news_rag import evaluate_stock_qa as evaluation

    positives = tmp_path / "questions.jsonl"
    negatives = tmp_path / "negatives.jsonl"
    positives.write_bytes(b'{"id":"found","question":"Q","group":"test","expected_ids":["A"]}\n')
    negatives.write_bytes(b'{"id":"empty","question":"Q2","group":"test"}\n')

    def evaluate(store, questions, now, snapshot_id, model, *, reranker):
        assert [row.id for row in questions] == ["found", "empty"]
        assert snapshot_id == "fixed"
        return {"corpus_id": snapshot_id}

    monkeypatch.setattr(evaluation, "evaluate_news_citations", evaluate)
    monkeypatch.setattr(evaluation, "LocalEmbedding",
                        lambda *_args, **_kwargs: SimpleNamespace(profile_key="e5"))
    monkeypatch.setattr(evaluation, "LocalReranker",
                        lambda _: SimpleNamespace(profile_key="bge", device="cpu"))
    monkeypatch.setattr(sys, "argv", [
        "evaluate_stock_qa", "--db", str(tmp_path / "test.sqlite3"),
        "--questions", str(positives), "--citation-negative-questions", str(negatives),
        "--research-snapshot", "fixed", "--model-dir", "e5", "--rerank-model-dir", "bge",
        "--news-citations",
    ])
    assert evaluation.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["questions_digest"] == sha256(positives.read_bytes()).hexdigest()
    assert report["negative_questions_digest"] == sha256(negatives.read_bytes()).hexdigest()
    assert report["model_profile"] == "e5"
    assert report["reranker_profile"] == "bge"


def _passage_result(count=6):
    articles = [SimpleNamespace(id=str(i), body=f"甲{i}引文 乙{i}引文", summary="摘要")
                for i in range(count)]
    spans = {"0": PassageEvidence("甲0引文", "甲0引文 乙0引文", 0, 4)} if count else {}
    return RetrievalResult(articles, "hybrid", spans, {
        item.id: (VectorHit(item.id, 0, .99 - i / 100, 0, 4),
                  VectorHit(item.id, 1, .89 - i / 100, 5, 9))
        for i, item in enumerate(articles)
    })


def test_passage_candidate_coverage_separates_article_and_quote_misses():
    from news_rag.evaluate_stock_qa import ResearchQuestion, passage_candidate_diagnostics

    question = ResearchQuestion(id="cases", question="引文", group="test", quotes=[
        dict(news_id="5", quote="甲5引文"), dict(news_id="0", quote="甲0引文 乙0引文"),
        dict(news_id="0", quote="乙0引文"),
    ])
    twenty = _passage_result()
    five = RetrievalResult(twenty.hits[:5], "hybrid", twenty.passages, twenty.citation_candidates)
    outside, adjacent, unselected = passage_candidate_diagnostics(question, five, twenty)
    assert outside["article_rank"] == 6
    assert outside["in_top20_pool"] and not outside["in_top5_pool"]
    assert adjacent["article_rank"] == 1 and not adjacent["in_top20_pool"]
    assert unselected["in_top5_pool"] and not unselected["baseline_selected"]


def test_passage_candidate_settings_keep_threshold_inclusive_and_cap_per_article():
    from news_rag.citation_evidence import citation_candidates

    articles = [SimpleNamespace(id="a"), SimpleNamespace(id="b")]
    scores = [VectorHit("a", i, score, i, i + 1)
              for i, score in enumerate([.91, .89, .82, .80, .79, .78])]
    scores.insert(1, VectorHit("b", 0, .90, 0, 1))
    options = [(3, .80, [0, 1, 2]), (5, .80, [0, 1, 2, 3]),
               (3, .78, [0, 1, 2]), (8, .78, [0, 1, 2, 3, 4, 5])]
    for cap, threshold, expected in options:
        result = citation_candidates(articles, scores, max_per_article=cap, min_score=threshold)
        assert [hit.ordinal for hit in result["a"]] == expected
        assert [hit.ordinal for hit in result["b"]] == [0]


def test_passage_pool_digest_binds_order_and_original_text():
    from news_rag import evaluate_stock_qa as evaluation
    from news_rag.passage_reranking import ChunkCandidate

    a = ChunkCandidate("a", 0, 0, 1, "甲", .83)
    b = ChunkCandidate("b", 0, 0, 1, "乙", .82)
    q = evaluation.ResearchQuestion(id="q", question="問題", group="test")
    digest = evaluation.passage_pool_digest([(q, ["a", "b"], [a, b])])
    assert digest == evaluation.passage_pool_digest([(q, ["a", "b"], [a, b])])
    assert digest != evaluation.passage_pool_digest([(q, ["a", "b"], [b, a])])
    changed = ChunkCandidate("a", 0, 0, 1, "丙", .83)
    assert digest != evaluation.passage_pool_digest([(q, ["a", "b"], [changed, b])])


def test_indexed_passage_scores_explain_each_exclusion(tmp_path, monkeypatch):
    from news_rag import evaluate_stock_qa as evaluation
    from news_rag.passage_reranking import ChunkCandidate

    hits = [VectorHit("a", i, score, i, i + 1)
            for i, score in enumerate([.91, .89, .82, .80, .79])]
    hits.append(VectorHit("b", 0, .95, 0, 1))
    monkeypatch.setattr(evaluation, "vector_rank", lambda *_, **__: hits)
    q = evaluation.ResearchQuestion(id="q", question="問題", group="test")
    store = NewsStore(tmp_path / "news.sqlite3")
    labels = [
        dict(news_id="a", article_rank=1, indexed_ordinals=[0, 3, 4]),
        dict(news_id="b", article_rank=6, indexed_ordinals=[0]),
    ]
    chunks = [ChunkCandidate("a", 0, 0, 1, "甲", .91)]
    evaluation._indexed_scores(store, q, object(), labels, chunks, 3, .80)
    assert [(item["article_chunk_rank"], item["reason"], item["in_pool"])
            for item in labels[0]["indexed_chunks"]] == [
                (1, "in_pool", True), (4, "above_article_cap", False),
                (5, "below_threshold", False),
            ]
    assert labels[1]["candidate_miss"] == "outside_top5_articles"
    assert labels[1]["indexed_chunks"][0]["reason"] == "outside_top5_articles"


def test_passage_rerank_comparison_uses_one_fixed_article_list(tmp_path, monkeypatch):
    from news_rag import evaluate_stock_qa as evaluation

    calls = []

    def retrieve(store, query, *, limit, **options):
        calls.append((query, limit))
        assert options["select_citation_evidence"] and options["exact_sec_filing"]
        assert options["research_only"] and options["as_of"].day == 27
        return _passage_result(0 if query == "empty" else 4)

    seen = []

    def score(query, texts):
        assert query != "empty"
        seen.append(query)
        return [float(chunk == "甲3引文") - float(chunk == "甲0引文") for chunk in texts]

    monkeypatch.setattr(evaluation, "retrieve", retrieve)
    monkeypatch.setattr(evaluation, "_visible_research_ids", lambda *_: set("0123"))
    questions = [evaluation.ResearchQuestion(
        id=query, question=query, group="test", as_of="2026-11-27",
        quotes=[dict(news_id=key, quote=f"甲{key}引文")] if key else [],
    ) for query, key in [("up", "3"), ("down", "0"), ("empty", "")]]
    store = NewsStore(tmp_path / "test.sqlite3")
    with store.connection() as db:
        db.executescript(INDEX_SQL)
        _set_current_snapshot(db, "fixed")
    report = evaluation.evaluate_news_citations(
        store, questions, datetime(2026, 11, 28, tzinfo=UTC), "fixed",
        SimpleNamespace(profile_key="e5"), passage_reranker=SimpleNamespace(score=score),
    )
    before, after = (report[key]["questions"] for key in
                     ("hybrid_evidence_exact", "hybrid_passage_rerank"))
    assert [row["chunk_hit_at_3"] for row in before] == [False, True, None]
    assert [row["chunk_hit_at_3"] for row in after] == [True, False, None]
    assert report["comparison"]["chunk_hit_at_3"]["gained"] == ["up"]
    assert report["comparison"]["chunk_hit_at_3"]["lost"] == ["down"]
    assert calls.count(("up", 5)) == 2  # 首題另供暖機
    assert calls.count(("down", 5)) == 1
    assert seen == ["up", "up", "down"]
    for left, right in zip(before, after, strict=True):
        assert left["hits"] == right["hits"]
        assert {tuple(row[k] for k in ("news_id", "ordinal", "start", "end"))
                for row in left["chunks"]} == {
                    tuple(row[k] for k in ("news_id", "ordinal", "start", "end"))
                    for row in right["chunks"]
                }
        assert right["future_news_hits"] == 0
    assert after[-1]["bge_pairs"] == 0
    assert after[0]["first_matching_chunk_rank"] == 1
    assert len(report["passage_pool_digest"]) == 64
    assert after[0]["cpu_seconds"] >= after[0]["bge_cpu_seconds"] >= 0
    assert report["hybrid_evidence_exact"]["metrics"]["valid_chunk_count"] == 2
    assert before[0]["labels"][0]["indexed_chunks"] == []
    assert before[0]["labels"][0]["candidate_miss"] == "no_complete_indexed_chunk"
    with pytest.raises(ValueError, match="候選雜湊"):
        evaluation.evaluate_news_citations(
            store, questions, datetime(2026, 11, 28, tzinfo=UTC), "fixed",
            SimpleNamespace(profile_key="e5"), passage_reranker=SimpleNamespace(score=score),
            expected_passage_pool_digest="0" * 64,
        )

    from news_rag.cloud_passage_reranking import CloudRanking, CloudRerankError

    def rank(query, texts):
        if query == "down":
            raise CloudRerankError("http_429")
        scores = score(query, texts) if texts else []
        order = sorted(range(len(texts)), key=scores.__getitem__, reverse=True)
        return CloudRanking(order, {"total_tokens": 5, "cost": 0.001} if texts else {})

    cloud = evaluation._cloud_passage_round(
        store, questions, datetime(2026, 11, 28, tzinfo=UTC), "fixed",
        SimpleNamespace(profile_key="e5"), SimpleNamespace(rank=rank), {}, report,
        report["passage_pool_digest"],
    )
    rows = cloud["hybrid_passage_cloud"]["questions"]
    assert [row["chunk_hit_at_3"] for row in rows] == [True, None, None]
    assert [row["cloud_error"] for row in rows] == [None, "http_429", None]
    assert cloud["cloud_round"]["failures"] == 1
    assert cloud["cloud_round"]["lost"] == []
    assert not rows[-1]["cloud_requested"]
    combined = evaluation._cloud_report([cloud] * 3, report, "cohere/rerank-5-fast", True)
    assert combined["cloud_summary"]["decision"] == "incomplete"
    assert combined["cloud_summary"]["requests"] == 9
    assert combined["cloud_summary"]["reported_total_tokens"] == 30
    assert combined["cloud_summary"]["reported_cost_usd"] == pytest.approx(0.006)


@pytest.mark.parametrize("mode,candidates", [("keyword", {}), ("hybrid", None)])
def test_passage_rerank_requires_current_indexes(tmp_path, monkeypatch, mode, candidates):
    from news_rag import evaluate_stock_qa as evaluation

    monkeypatch.setattr(evaluation, "retrieve",
                        lambda *_, **__: RetrievalResult([], mode, {}, candidates))
    question = evaluation.ResearchQuestion(id="q", question="Q", group="test")
    store = NewsStore(tmp_path / "test.sqlite3")
    with store.connection() as db:
        _set_current_snapshot(db, "fixed")
    with pytest.raises(ValueError, match="向量索引"):
        evaluation.evaluate_news_citations(
            store, [question], datetime(2026, 11, 28, tzinfo=UTC),
            "fixed", object(), passage_candidate_report=True,
        )


def _set_current_snapshot(db, snapshot_id):
    db.execute("INSERT INTO research_snapshots VALUES (?, '{}')", (snapshot_id,))
    db.execute("INSERT INTO current_research_snapshot VALUES (1, ?)", (snapshot_id,))


def test_passage_rerank_rejects_a_retained_snapshot(tmp_path, monkeypatch):
    from news_rag import evaluate_stock_qa as evaluation

    store = NewsStore(tmp_path / "test.sqlite3")
    with store.connection() as db:
        _set_current_snapshot(db, "current")
        db.execute("INSERT INTO research_snapshots VALUES ('old', '{}')")
    monkeypatch.setattr(evaluation, "retrieve", lambda *_, **__: pytest.fail("retrieval started"))
    question = evaluation.ResearchQuestion(id="q", question="Q", group="test")
    with pytest.raises(ValueError, match="目前研究快照"):
        evaluation.evaluate_news_citations(
            store, [question], datetime(2026, 11, 28, tzinfo=UTC),
            "old", object(), passage_candidate_report=True,
        )


def test_passage_candidate_coverage_checks_indexed_quote_bounds(tmp_path):
    from news_rag.evaluate_stock_qa import _indexed_quote_details

    store = NewsStore(tmp_path / "test.sqlite3")
    with store.connection() as db:
        _set_current_snapshot(db, "fixed")
        db.executescript(INDEX_SQL)
        db.execute(
            "INSERT INTO research_documents VALUES ('fixed', 'a', '2026-11-27', ?)",
            ('{"record":{"language":"en","body":"Revenue next"}}',),
        )
        db.executemany(
            "INSERT INTO news_passage_vectors VALUES ('e5', 'paragraph-v1', 'a', ?, ?, ?, '[]')",
            [(0, 0, 7), (1, 8, 12), (2, 0, 900)],
        )
    labels = [{"news_id": "a", "quote": quote} for quote in ("Revenue", "next")]
    assert _indexed_quote_details(store, "fixed", "e5", labels) == ["a"]
    assert [label["indexed_ordinals"] for label in labels] == [[0], [1]]
    assert [label["source_language"] for label in labels] == ["en", "en"]


@pytest.mark.parametrize("flags", [
    ["--passage-candidate-report"],
    ["--passage-rerank-model-dir", "bge"],
    ["--news-citations", "--passage-candidate-report", "--compare-citation-evidence"],
    ["--news-citations", "--passage-rerank-model-dir", "bge", "--rerank-model-dir", "bge"],
    ["--news-citations", "--passage-rerank-model-dir", "bge", "--passage-candidate-report"],
])
def test_passage_rerank_rejects_incompatible_flags(monkeypatch, capsys, flags):
    import sys

    from news_rag import evaluate_stock_qa as evaluation

    monkeypatch.setattr(sys, "argv", ["evaluate_stock_qa", "--db", "db", "--questions", "q",
                                     "--model-dir", "e5", "--research-snapshot", "fixed",
                                     *flags, *(["--citation-negative-questions", "n"]
                                               if "--news-citations" in flags else [])])
    with pytest.raises(SystemExit, match="2"):
        evaluation._evaluation_args()
    assert "unrecognized arguments" not in capsys.readouterr().err


@pytest.mark.parametrize("rank", [False, True])
def test_passage_rerank_cli_routes_offline_modes(tmp_path, monkeypatch, capsys, rank):
    import json
    import sys

    from news_rag import evaluate_stock_qa as evaluation

    positive = tmp_path / "positive.jsonl"
    negative = tmp_path / "negative.jsonl"
    positive.write_bytes(b'{"id":"positive","question":"Q","group":"test"}\n')
    negative.write_bytes(b'{"id":"negative","question":"Q2","group":"test"}\n')
    scorer = SimpleNamespace(profile_key="bge", device="cpu")
    provider = SimpleNamespace(profile_key="e5")

    def evaluate(store, questions, now, snapshot_id, model, *, reranker, **options):
        assert [q.id for q in questions] == ["positive", "negative"]
        assert snapshot_id == "fixed" and model is provider and reranker is None
        assert options == (
            {"passage_reranker": scorer} if rank else {"passage_candidate_report": True}
        )
        return {"corpus_id": snapshot_id}

    monkeypatch.setattr(evaluation, "evaluate_news_citations", evaluate)
    monkeypatch.setattr(evaluation, "LocalEmbedding", lambda *_args, **_kwargs: provider)
    monkeypatch.setattr(evaluation, "LocalReranker", lambda _: scorer)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(get_num_threads=lambda: 4))
    flags = ["--passage-rerank-model-dir", "bge"] if rank else ["--passage-candidate-report"]
    monkeypatch.setattr(sys, "argv", [
        "evaluate_stock_qa", "--db", str(tmp_path / "test.sqlite3"),
        "--questions", str(positive), "--citation-negative-questions", str(negative),
        "--research-snapshot", "fixed", "--model-dir", "e5", "--news-citations", *flags,
    ])
    assert evaluation.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model_profile"] == "e5"
    assert report["torch_num_threads"] == 4
    if rank:
        assert report["reranker_profile"] == "bge"
        assert report["reranker_device"] == "cpu"
    else:
        assert "reranker_profile" not in report
