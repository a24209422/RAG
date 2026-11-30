import json
from types import SimpleNamespace

import httpx
import pytest

from news_rag import evaluate_stock_qa as evaluation


@pytest.mark.parametrize("mode", ["ok", "duplicate", "429", "timeout"])
def test_openrouter_rerank_request_and_response(mode):
    from news_rag.cloud_passage_reranking import CloudRerankError, OpenRouterReranker

    calls = []

    def send(request):
        calls.append(request)
        assert str(request.url) == "https://openrouter.ai/api/v1/rerank"
        assert request.headers["authorization"] == "Bearer fake"
        assert json.loads(request.content) == {
            "model": "cohere/rerank-5-fast", "query": "問題", "documents": ["甲", "乙"],
            "top_n": 2,
        }
        if mode == "timeout":
            raise httpx.ReadTimeout("fake", request=request)
        if mode == "429":
            return httpx.Response(429)
        return httpx.Response(200, json={
            "results": [{"index": 1}, {"index": 1 if mode == "duplicate" else 0}],
            "usage": {"total_tokens": 13, "cost": 0.000001},
        })

    with httpx.Client(transport=httpx.MockTransport(send)) as client:
        reranker = OpenRouterReranker(client, "fake", "cohere/rerank-5-fast")
        assert reranker.rank("問題", ["甲"]).order == [0]
        if mode == "ok":
            result = reranker.rank("問題", ["甲", "乙"])
            assert result.order == [1, 0]
            assert result.billed_units == {"total_tokens": 13, "cost": 0.000001}
        else:
            error = {"timeout": "timeout", "429": "http_429",
                     "duplicate": "invalid_response"}[mode]
            with pytest.raises(CloudRerankError, match=error):
                reranker.rank("問題", ["甲", "乙"])
    assert len(calls) == 1


def test_cloud_frozen_digest_rejects_before_request(monkeypatch):
    def evaluate(*args, **kwargs):
        raise ValueError("候選雜湊不符")

    def rank(*args):
        pytest.fail("雜湊未通過就送出請求")

    monkeypatch.setattr(evaluation, "_evaluate_passage_ranking", evaluate)
    with pytest.raises(ValueError, match="候選雜湊"):
        evaluation._cloud_passage_round(
            None, [], None, "fixed", None, SimpleNamespace(rank=rank), {}, {}, "0" * 64,
        )


def test_cloud_summary_applies_budget_and_failure():
    from news_rag.cloud_passage_reranking import summarize_rounds

    rounds = [{"baseline_p95": 0.5, "cloud_p95": p95, "gained": ["a", "b"],
               "lost": [], "new_evidence_gains": ["a"], "failures": 0}
              for p95 in [2.2, 2.3, 3.0]]
    assert summarize_rounds(rounds, primary=True)["decision"] == "pass"
    for row, hit in zip(rounds, [True, False, True], strict=True):
        row["top3"] = {"a": hit}
    assert summarize_rounds(rounds, primary=True)["top3_unstable_ids"] == ["a"]
    rounds[0]["failures"] = 1
    assert summarize_rounds(rounds, primary=True)["decision"] == "incomplete"


def test_cloud_rejects_reference_label_changes_before_processing(tmp_path, monkeypatch):
    from datetime import date
    from hashlib import sha256

    reference = tmp_path / "bge.json"
    reference.write_text(json.dumps({"snapshot_date": "2026-11-27",
                                    "questions_digest": sha256(b"old labels").hexdigest(),
                                    "negative_questions_digest": sha256(b"controls").hexdigest()}))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    args = SimpleNamespace(passage_bge_reference=reference, snapshot_date=date(2026, 11, 27))
    with pytest.raises(ValueError, match="題組指紋"):
        evaluation._cloud_cli_report(args, None, [], None, None, b"new labels", b"controls")
