import json
from datetime import date
from threading import Lock
from types import SimpleNamespace

import httpx
import pytest

from news_rag import embeddings
from news_rag import evaluate_embeddings as evaluation
from news_rag.research_corpus import ResearchDocument, _utc
from news_rag.store import NewsStore


def test_freeze_embeddings_preserves_offsets_and_visible_history(tmp_path):
    store = NewsStore(tmp_path / "news.db")
    rows = [("body", "Title", "", "A sentence."), ("summary", "Title", "Abstract", None)]
    plan = embeddings.freeze_passages("digest", rows, len)
    first, second = plan.passages
    assert first.text.endswith(rows[0][3][first.start:first.end])
    assert (second.ordinal, second.start, second.text) == (-1, None, "Title\nAbstract")
    with pytest.raises(ValueError, match="語料"):
        embeddings.rebuild_vectors(store, None, passage_plan=plan)


def test_cloud_embedding_restores_batch_order_and_rejects_corruption():
    def handler(request):
        data = json.loads(request.content)
        assert data["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
        assert data["input"] == ["first", "second"]
        return httpx.Response(200, json={"model": "qwen/test", "provider": "DeepInfra", "data": [
            {"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]},
        ]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = evaluation.OpenRouterEmbedding(
            client, "test", model="qwen/test", provider="deepinfra", dimension=2,
        )
        assert model.embed_documents(["first", "second"]) == [[1, 0], [0, 1]]
    for embedding in ([1], [0, 0], [float("nan"), 1], ["1", 0]):
        with pytest.raises(ValueError):
            evaluation.response_vectors({"data": [{"index": 0, "embedding": embedding}]}, 1, 2)
    with pytest.raises(ValueError, match="index"):
        evaluation.response_vectors({"data": []}, 1, 2)


def test_embedding_gate_uses_paired_cross_language_passages():
    baseline = dict(cross_hits=4, cross_total=10, recall=0.9, future_hits=0)
    assert evaluation.passes_gate(dict(baseline, cross_hits=5), baseline)
    assert not evaluation.passes_gate(baseline, baseline)
    assert not evaluation.passes_gate(dict(baseline, cross_hits=5, future_hits=1), baseline)
    assert not evaluation.passes_gate(dict(baseline, cross_hits=5, recall=0.8), baseline)


def test_holdout_is_not_used_for_threshold_calibration():
    def run(threshold):
        return [dict(split="calibration", cross=True, hit=threshold == 0.4,
                     recall=1.0, future=0, evidence=False)]

    assert evaluation.calibrate(run)["threshold"] == 0.4
    assert evaluation.calibrate(lambda _: [
        dict(split="formal", cross=True, hit=True, recall=1.0, future=0, evidence=False),
    ])["threshold"] is None


def test_cloud_query_retries_with_fixed_qwen_instruction(monkeypatch):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={
            "model": "Qwen/Qwen3-Embedding-8B", "provider": "DeepInfra",
            "usage": {"total_tokens": 42, "cost": 0.001},
            "data": [{"index": 0, "embedding": [0, 2]}],
        })

    monkeypatch.setattr(evaluation, "sleep", lambda delay: None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = evaluation.OpenRouterEmbedding(
            client, "test", model="qwen/qwen3-embedding-8b", provider="deepinfra", dimension=2,
        )
        assert model.embed_query("問題") == [0.0, 1.0]
    assert requests[0] == requests[1]
    assert requests[0]["input"] == [evaluation.QWEN_QUERY + "問題"]


@pytest.mark.parametrize(("model", "provider"), [
    ("bad-model", "DeepInfra"), ("Qwen/Qwen3-Embedding-8B", None),
    ("Qwen/Qwen3-Embedding-8B", "Another provider"),
])
def test_cloud_rejects_unverified_route(model, provider):
    def handler(_):
        return httpx.Response(200, json={
            "model": model, "provider": provider,
            "data": [{"index": 0, "embedding": [1, 0]}],
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = evaluation.OpenRouterEmbedding(
            client, "test", model="qwen/qwen3-embedding-8b", provider="deepinfra", dimension=2,
        )
        with pytest.raises(ValueError, match="路由"):
            embedder.embed_query("question")


def test_permanent_batch_error_stops_new_cloud_requests(tmp_path):
    lock = Lock()
    sent = []

    def handler(request):
        with lock:
            sent.append(request)
        return httpx.Response(400)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = evaluation.OpenRouterEmbedding(
            client, "test", model="qwen/qwen3-embedding-8b", provider="deepinfra", dimension=2,
        )
        cached = evaluation.CachedEmbedding(embedder, tmp_path, "hash")
        with pytest.raises(httpx.HTTPStatusError):
            cached.embed_documents([str(i) for i in range(160)])
    assert 1 <= len(sent) <= 4


def _write_documents(store):
    initial = {
        "event_id": "change", "url": "https://example.com/release",
        "title": "Model price change", "summary": "New price", "publisher": "Example",
        "source_kind": "company", "language": "en", "topics": ["global_ai"],
        "published_at": "2025-01-02", "source_timezone": "America/New_York",
        "claim_status": "confirmed", "body": "The model costs two dollars.",
    }
    with store.connection() as db:
        db.execute("INSERT INTO research_snapshots VALUES ('test', '{}')")
        db.execute("INSERT INTO current_research_snapshot VALUES (1, 'test')")
        for key, available, rights in [
            ("initial", "2025-01-03T05:00:00Z", "body"),
            ("revision", "2025-01-04T05:00:00Z", "summary"),
        ]:
            document = ResearchDocument.model_validate({
                "record": initial | {"id": key}, "available_at": available, "rights": rights,
            })
            db.execute("INSERT INTO research_documents VALUES ('test', ?, ?, ?)",
                       (key, _utc(document.visible_at), document.model_dump_json()))


class _Encoder:
    profile_key = "test"

    def embed_documents(self, texts):
        return [[1, 0] if "two dollars" in text else [0, 1] for text in texts]

    def embed_query(self, text):
        return [1, 0]


def test_historical_score_rejects_fallback_and_preserves_working_index(tmp_path):
    source, target = tmp_path / "source.db", tmp_path / "frozen.db"
    _write_documents(NewsStore(source))
    evaluation._copy_source(source, target, "test", date(2025, 1, 5))
    store = NewsStore(target)
    case = evaluation.EmbeddingQuestion.model_validate({
        "id": "old", "split": "formal", "question": "模型價格多少？", "as_of": "2025-01-03",
        "query_language": "zh", "expected_ids": ["initial"], "expected_evidence_language": "en",
        "quotes": [{"news_id": "initial", "kind": "passage", "quote": "two dollars"}],
    })
    frozen = evaluation.prepare_embedding_run(
        store, snapshot_id="test", snapshot_date=date(2025, 1, 5),
        count_tokens=len, questions=[case],
    )
    plans = {strategy: evaluation._deserialize_plan(plan)
             for strategy, plan in frozen["passages"].items()}
    assert [(p.id, p.ordinal) for p in plans["body"].passages] == [
        ("initial", 0), ("revision", -1),
    ]
    encoder = _Encoder()
    for strategy, plan in plans.items():
        embeddings.rebuild_vectors(store, encoder, strategy=strategy, passage_plan=plan)
    with pytest.raises(ValueError, match="不可見"):
        evaluation.prepare_embedding_run(
            store, snapshot_id="test", snapshot_date=date(2025, 1, 5), count_tokens=len,
            questions=[case.model_copy(update={"as_of": None})],
        )

    class BrokenEncoder(_Encoder):
        def embed_documents(self, texts):
            return [[0, 0] for _ in texts]

    with pytest.raises(ValueError, match="正數"):
        embeddings.rebuild_vectors(store, BrokenEncoder(), passage_plan=plans["body"])
    options = (store, frozen["cases"][0], "test", date(2025, 1, 5), encoder)
    with store.connection() as db:
        available = dict(db.execute("SELECT news_id, available_at FROM research_documents"))
    ranker = evaluation.OfflineRankings()
    score = evaluation._score_case(*options, available, -1.0, ranker)
    assert score["hit"] and score["future"] == 0
    assert [row["id"] for row in score["articles"]] == ["initial"]
    assert score["dense"]["labels"][0]["passage_ranks"] == [1]
    cutoff_score = evaluation._score_case(*options, available, 0.9, ranker)
    assert cutoff_score["selected"] == score["selected"]
    with store.connection() as db:
        db.execute("DELETE FROM news_passage_vectors WHERE strategy = 'summary-v1'")
    with pytest.raises(RuntimeError, match="索引不可用"):
        evaluation._score_case(*options, available, -1.0)


def test_benchmark_replays_cached_indexes_and_records_shared_quotes(tmp_path, monkeypatch):
    incoming, run = tmp_path / "input.db", tmp_path / "run"
    source = NewsStore(incoming)
    _write_documents(source)
    with source.connection() as db:
        row = db.execute("SELECT payload FROM research_documents WHERE news_id = 'initial'")
        original = ResearchDocument.model_validate_json(row.fetchone()[0])
        second = original.model_copy(update={
            "record": original.record.model_copy(update={
                "id": "second", "url": "https://example.com/second", "title": "Second model",
            }),
        })
        db.execute("INSERT INTO research_documents VALUES ('test', 'second', ?, ?)",
                   (_utc(second.visible_at), second.model_dump_json()))

    questions = tmp_path / "questions.jsonl"
    questions.write_text("\n".join(json.dumps({
        "id": key, "split": split, "question": question, "as_of": "2025-01-03",
        "query_language": "zh", "expected_ids": [key], "expected_evidence_language": "en",
        "quotes": [{"news_id": key, "kind": "passage", "quote": "two dollars"}],
    }) for key, split, question in (
        ("initial", "formal", "第一個模型的價格？"), ("second", "calibration", "第二個價格？"),
    )), encoding="utf-8")
    monkeypatch.setattr(evaluation, "_token_counter", lambda _: len)
    evaluation._prepare(SimpleNamespace(
        db=incoming, chunk_model_dir=tmp_path, snapshot_date=date(2025, 1, 5),
        research_snapshot="test", questions=questions, run_dir=run,
    ))
    specs = {"cloud": ("vendor/encoder", "provider", 2, 0.01)}
    monkeypatch.setattr(evaluation, "CLOUD", specs)
    frozen = evaluation._load_manifest(run)
    sent = []

    def handler(request):
        inputs = json.loads(request.content)["input"]
        sent.extend(inputs)
        return httpx.Response(200, json={
            "model": "vendor/encoder", "provider": "Provider",
            "usage": {"total_tokens": len(inputs), "cost": 0.01},
            "data": [
                {"index": i, "embedding": [1, 0] if "two dollars" in t or "？" in t else [0, 1]}
                for i, t in enumerate(inputs)
            ],
        })

    baseline = SimpleNamespace(
        profile_key="local-test", dimension=2, query_prefix="",
        request=lambda texts, stage: {
            "vectors": [[1, 0] if "two dollars" in t or "？" in t else [0, 1] for t in texts],
            "model": "local", "provider": "cpu", "stage": stage, "seconds": 0.01,
            "requests": 1, "cost": 0, "tokens": len(texts),
        },
    )
    local_dir = run / evaluation.BASELINE
    local_dir.mkdir()
    evaluation._build_index(run, local_dir, frozen, baseline)
    cloud_dir = run / "cloud"
    cloud_dir.mkdir()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cloud = evaluation.OpenRouterEmbedding(
            client, "test", model="vendor/encoder", provider="provider", dimension=2,
        )
        evaluation._build_index(run, cloud_dir, frozen, cloud)
        requests = len(sent)
        evaluation._build_index(run, cloud_dir, frozen, cloud)
        assert len(sent) == requests
    evaluation._score(SimpleNamespace(run_dir=run))
    report = evaluation._read_json(run / "report.json")
    assert report["recommended"] == evaluation.BASELINE
    assert report["models"]["cloud"]["metrics"]["cross_hits"] == 1
    assert report["models"]["cloud"]["without_shared_quotes"]["cross_total"] == 0
    assert report["formal_quotes_reused_in_calibration_documents"] == {"initial": ["second"]}
