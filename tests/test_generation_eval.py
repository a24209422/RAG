import json
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace

import httpx
import pytest


def test_prepare_cases_preserves_prompt_and_visibility():
    from news_rag.answer import ChatGenerator, build_chat_messages

    def capture(request):
        assert json.loads(request.content)["messages"] == build_chat_messages("問題", [])
        return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

    generator = ChatGenerator("https://example.test", "model", None,
                              transport=httpx.MockTransport(capture))
    assert generator.generate("問題", []) == []


def test_prepare_cases_distinguishes_empty_and_partial_evidence(monkeypatch):
    from news_rag import evaluate_generation as evaluation
    from news_rag.answer import ChatGenerator
    from news_rag.retrieval import PassageEvidence, RetrievalResult

    record = SimpleNamespace(id="a", title="季報", summary="證據", event_date=None,
                             published_at="2026-11-10", claim_status="confirmed")
    passage = PassageEvidence(match="3%", context="分母與 3%", start=0, end=2)
    cases = [evaluation.GenerationCase(
        id=key, question="佔比是多少？", as_of=day, expected_status="ok",
        points=[evaluation.Point(id="p", expected="3%", source_ids=["a"])],
    ) for key, day in (("partial", date(2026, 11, 20)), ("empty", date(2026, 11, 9)))]

    def retrieve(store, question, **options):
        assert options["research_snapshot_id"] == "snapshot"
        assert options["select_citation_evidence"]
        hits = [record] if options["as_of"] >= date(2026, 11, 10) else []
        return RetrievalResult(hits, "hybrid", {"a": passage} if hits else {}, {})

    monkeypatch.setattr(evaluation, "_snapshot_store", nullcontext)
    monkeypatch.setattr(evaluation, "current_corpus_id", lambda _: "snapshot")
    monkeypatch.setattr(evaluation, "retrieve", retrieve)
    frozen = evaluation.prepare_cases(
        object(), cases, snapshot_id="snapshot", snapshot_date=date(2026, 11, 27),
        provider=SimpleNamespace(profile_key="test"),
    )
    partial, empty = frozen["cases"]
    assert partial["source_ids"] == ["a"]
    evidence = evaluation.AnswerEvidence([record], {"a": passage}, labeled=True)

    def capture(request):
        assert json.loads(request.content)["messages"] == partial["messages"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

    generator = ChatGenerator("https://example.test", "model", None,
                              transport=httpx.MockTransport(capture))
    assert generator.generate(cases[0].question, evidence) == []
    assert empty["source_ids"] == []
    assert empty["messages"] is None


@pytest.mark.parametrize(("http_status", "status"), [(429, "http_error"), (None, "timeout")])
def test_attempt_retains_sanitized_http_error(http_status, status):
    from news_rag.evaluate_generation import _attempt

    def respond(request):
        if http_status is None:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(http_status, json={"error": {"code": 429, "message": "key sk-test"}})

    row = {"id": "q", "messages": [], "messages_sha256": "hash", "source_ids": []}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = _attempt(row, "model", client, "sk-test")
    assert result["status"] == status
    assert result["http_status"] == http_status
    assert "sk-test" not in str(result)


@pytest.mark.parametrize(("content", "finish", "expected"), [
    ("[]", "stop", "insufficient"),
    ("{}", "stop", "invalid_json"),
    ("", "length", "truncated"),
    ("[]", [], "invalid_response"),
    ('[{"text":"內容","source_ids":["unknown"]}]', "stop", "invalid_citation"),
])
def test_run_comparison_classifies_failures(content, finish, expected):
    from news_rag.evaluate_generation import classify_response

    result = classify_response(
        {"choices": [{"finish_reason": finish, "message": {"content": content}}]}, ["a"],
    )
    assert result["status"] == expected
    assert "usage" in result and result["usage"] is None
    if expected == "invalid_citation":
        assert result["json_valid"]
        assert result["statements"][0]["source_ids"] == ["unknown"]


def test_run_comparison_replays_identical_messages():
    from news_rag.evaluate_generation import _digest, run_comparison, summarize_comparison

    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

    messages = [{"role": "system", "content": "instructions"},
                {"role": "user", "content": '{"evidence":[{"id":"a"}]}'}]
    rows = [{"id": "first", "messages": messages, "source_ids": ["a"],
             "messages_sha256": _digest(messages), "expected_status": "insufficient",
             "evidence_review": "現有證據不足"},
            {"id": "empty", "messages": None, "source_ids": [], "messages_sha256": None,
             "expected_status": "insufficient", "evidence_review": "查無來源"}]
    frozen = {"cases": rows}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        attempts = list(run_comparison(frozen, client, api_key="fake"))
    assert len(attempts) == 2
    assert len(calls) == 2
    models = [call.pop("model") for call in calls]
    assert len(set(models)) == 2
    assert calls[0] == calls[1]
    report = summarize_comparison(frozen, attempts, [])
    assert report["models"][models[0]]["abstention"] == {"hits": 1, "total": 1}


def test_summarize_comparison_keeps_failure_denominators():
    from news_rag.evaluate_generation import model_metrics

    cases = [{"id": "full", "expected_status": "ok", "evidence_review": {"p": ["a"]}},
             {"id": "partial", "expected_status": "ok", "evidence_review": {"p": []}},
             {"id": "negative", "expected_status": "insufficient", "messages": []}]
    results = {"full": {"status": "timeout"}, "negative": {"status": "insufficient"}}
    summary = model_metrics(cases, results, {})
    assert summary["complete"] == {"hits": 0, "total": 1}
    assert summary["end_to_end_complete"] == {"hits": 0, "total": 2}
    assert summary["abstention"] == {"hits": 1, "total": 1}


@pytest.mark.parametrize(("review", "supported", "expected"), [
    ({"p": ["a"]}, False, 0),
    ({"p": []}, True, 0),
    ({"p": ["a"]}, True, 1),
])
def test_complete_requires_available_evidence_and_supported_citations(review, supported, expected):
    from news_rag.evaluate_generation import AnswerGrade, model_metrics

    cases = [{"id": "q", "expected_status": "ok", "evidence_review": review,
              "messages": [{"role": "user", "content": "題目"}]}]
    grades = {"q": AnswerGrade(grade_id="g", points={"p": True}, citation_supported=[supported],
                               material_errors=[], rationale="核對原文")}
    results = {"q": {"status": "ok"}}
    summary = model_metrics(cases, results, grades)
    assert summary["end_to_end_complete"] == {"hits": expected, "total": 1}
