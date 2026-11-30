import argparse
import hashlib
import json
import os
import statistics
from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, model_validator

from news_rag.ai_event_analogs import parse_analog_query
from news_rag.answer import (
    AnswerEvidence,
    build_chat_messages,
    parse_chat_statements,
    validate_statement_sources,
    verbatim_evidence,
)
from news_rag.embeddings import EmbeddingProvider, LocalEmbedding, add_model_family_argument
from news_rag.evaluate import _snapshot_store
from news_rag.research_corpus import current_corpus_id
from news_rag.retrieval import retrieve
from news_rag.stock_answer import is_stock_reaction_question
from news_rag.store import NewsStore

MODELS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna")
URL = "https://openrouter.ai/api/v1/chat/completions"
SETTINGS = {"reasoning": {"enabled": False}, "max_completion_tokens": 512}
TIMEOUT = 15.0


class Point(BaseModel):
    id: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class GenerationCase(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    as_of: date | None = None
    expected_status: Literal["ok", "insufficient"]
    points: list[Point] = Field(default_factory=list)
    insufficient_reason: str | None = None

    @model_validator(mode="after")
    def check_labels(self):
        if self.expected_status == "ok" and (not self.points or self.insufficient_reason):
            raise ValueError("可答題須提供答題要點")
        if self.expected_status == "insufficient" and (self.points or not self.insufficient_reason):
            raise ValueError("無答案題須說明資料缺口")
        if len({point.id for point in self.points}) != len(self.points):
            raise ValueError("同一題的要點 ID 不可重複")
        return self


class AnswerGrade(BaseModel):
    grade_id: str
    points: dict[str, bool]
    citation_supported: list[bool]
    material_errors: list[str]
    rationale: str = Field(min_length=1)


def _digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prepare_case(store, case, now, snapshot_date, snapshot_id, provider) -> dict:
    as_of = min(case.as_of or snapshot_date, snapshot_date)
    if is_stock_reaction_question(case.question) or parse_analog_query(case.question) is not None:
        raise ValueError(f"{case.id} 使用行情或類例路徑")
    result = retrieve(
        store, case.question, limit=5, as_of=as_of, now=now, provider=provider,
        research_snapshot_id=snapshot_id, research_only=True,
        select_citation_evidence=True, exact_sec_filing=True,
    )
    if result.mode != "hybrid" or result.citation_candidates is None:
        raise ValueError("正文或摘要索引缺失或過期")
    if verbatim_evidence(case.question, result) is not None:
        raise ValueError(f"{case.id} 使用逐字引用路徑")
    messages = None
    if result.hits:
        evidence = AnswerEvidence(result.hits, result.passages, labeled=True)
        messages = build_chat_messages(case.question, evidence)
    return {
        **case.model_dump(mode="json"),
        "as_of": as_of.isoformat(),
        "source_ids": [item.id for item in result.hits],
        "messages": messages,
        "messages_sha256": _digest(messages) if messages else None,
        "evidence_review": None,
    }


def prepare_cases(
    store: NewsStore, cases: list[GenerationCase], *, snapshot_id: str,
    snapshot_date: date, provider: EmbeddingProvider,
) -> dict:
    if not cases or len(cases) > 12 or len({case.id for case in cases}) != len(cases):
        raise ValueError("題組需有 1 至 12 個不重複的題目")
    now = datetime.combine(snapshot_date + timedelta(days=1), time(), UTC)
    with _snapshot_store(store) as snapshot:
        if current_corpus_id(snapshot) != snapshot_id:
            raise ValueError("指定的研究快照與資料庫目前快照不同")
        rows = [_prepare_case(snapshot, case, now, snapshot_date, snapshot_id, provider)
                for case in cases]
    return {"snapshot_id": snapshot_id, "snapshot_date": snapshot_date.isoformat(),
            "profile": provider.profile_key, "cases": rows}


def _validate_case_review(row: dict) -> None:
    messages = row["messages"]
    actual_hash = _digest(messages) if messages else None
    if row["messages_sha256"] != actual_hash:
        raise ValueError(f"{row['id']} 的輸入雜湊不符")
    evidence = json.loads(messages[1]["content"])["evidence"] if messages else []
    if row["source_ids"] != [source["id"] for source in evidence]:
        raise ValueError(f"{row['id']} 的來源清單與訊息不符")
    _validate_review_labels(row)


def _validate_review_labels(row: dict) -> None:
    review = row["evidence_review"]
    if row["expected_status"] == "insufficient":
        if not isinstance(review, str) or not review.strip():
            raise ValueError(f"{row['id']} 缺少無答案證據審閱")
        return
    point_ids = {point["id"] for point in row["points"]}
    if not isinstance(review, dict) or set(review) != point_ids:
        raise ValueError(f"{row['id']} 的證據審閱缺少要點")
    for sources in review.values():
        if not isinstance(sources, list) or not set(sources) <= set(row["source_ids"]):
            raise ValueError(f"{row['id']} 的審閱引用未送出的來源")


def classify_response(payload: dict, source_ids: list[str]) -> dict:
    result = {"response_id": payload.get("id"), "response_model": payload.get("model"),
              "provider": payload.get("provider"), "usage": payload.get("usage"),
              "content": None, "finish_reason": None, "json_valid": False}
    try:
        choice = payload["choices"][0]
        finish = choice.get("finish_reason")
        content = choice["message"].get("content")
    except (AttributeError, KeyError, IndexError, TypeError):
        return {**result, "status": "invalid_response"}
    result.update(content=content, finish_reason=finish)
    if finish == "length":
        return {**result, "status": "truncated"}
    rejected = finish is not None and (
        not isinstance(finish, str) or finish in {"content_filter", "error", "tool_calls"}
    )
    if not isinstance(content, str) or rejected:
        return {**result, "status": "invalid_response"}
    try:
        statements = parse_chat_statements(content)
    except ValueError:
        return {**result, "status": "invalid_json"}
    result.update(json_valid=True, statements=[statement.model_dump() for statement in statements])
    try:
        validate_statement_sources(statements, source_ids)
    except ValueError:
        return {**result, "status": "invalid_citation"}
    return {**result, "status": "ok" if statements else "insufficient"}


def _http_failure(response: httpx.Response, api_key: str) -> dict:
    result = {"status": "http_error"}
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return result
    if isinstance(error, dict):
        for field in ("code", "message"):
            value = error.get(field)
            if isinstance(value, (str, int)):
                result[f"error_{field}"] = str(value).replace(api_key, "[redacted]")[:400]
    return result


def _attempt(row: dict, model: str, client: httpx.Client, api_key: str) -> dict:
    start = perf_counter()
    base = {"case_id": row["id"], "model": model, "grade_id": uuid4().hex,
            "messages_sha256": row["messages_sha256"], "http_status": None,
            "json_valid": False, "usage": None}
    try:
        response = client.post(URL, headers={"Authorization": f"Bearer {api_key}"},
                               json={"model": model, "messages": row["messages"], **SETTINGS})
        base["http_status"] = response.status_code
        response.raise_for_status()
        payload = response.json()
        result = classify_response(payload, row["source_ids"]) if isinstance(payload, dict) else {
            "status": "invalid_response",
        }
    except httpx.TimeoutException:
        result = {"status": "timeout"}
    except httpx.HTTPStatusError as exc:
        result = _http_failure(exc.response, api_key)
    except httpx.RequestError:
        result = {"status": "transport_error"}
    except ValueError:
        result = {"status": "invalid_response"}
    return {**base, **result, "elapsed_seconds": perf_counter() - start}


def _smoke_cases(rows: list[dict]) -> list[dict]:
    positive = next((row for row in rows if row["expected_status"] == "ok"
                     and all(row["evidence_review"].values())), None)
    negative = next((row for row in rows if row["expected_status"] == "insufficient"), None)
    if positive is None or negative is None:
        raise ValueError("試跑須有證據充足的可答題以及有證據的無答案題")
    return [positive, negative]


def run_comparison(
    frozen: dict, client: httpx.Client, *, api_key: str, smoke: bool = False,
) -> Iterator[dict]:
    cases = frozen["cases"]
    if not 1 <= len(cases) <= 12 or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("凍結題組需有 1 至 12 個不重複的題目")
    for row in cases:
        _validate_case_review(row)
    metadata = {"frozen_sha256": _digest(frozen), "smoke": smoke,
                "run_id": uuid4().hex, "settings": SETTINGS}
    rows = [row for row in frozen["cases"] if row["messages"] is not None]
    if smoke:
        rows = _smoke_cases(rows)
    for index, row in enumerate(rows):
        models = MODELS if index % 2 == 0 else MODELS[::-1]
        for model in models:
            attempt = _attempt(row, model, client, api_key)
            yield {**attempt, **metadata}
            if attempt["http_status"] in {401, 403}:
                return


def _rate(hits: int, total: int) -> dict:
    return {"hits": hits, "total": total}


def _full_grade(grade: AnswerGrade | None) -> bool:
    return bool(grade and grade.points and all(grade.points.values())
                and all(grade.citation_supported) and not grade.material_errors)


def _latency(results: dict) -> dict:
    values = sorted(row["elapsed_seconds"] for row in results.values()
                    if 200 <= (row.get("http_status") or 0) < 300)
    return {"samples": len(values), "p50": statistics.median(values) if values else None,
            "p95": values[(95 * len(values) + 99) // 100 - 1] if values else None,
            "max": values[-1] if values else None}


def _answer_metrics(cases: list[dict], statuses: dict, grades: dict) -> dict:
    positives = [row for row in cases if row["expected_status"] == "ok"]
    covered = [row for row in positives if all(row["evidence_review"].values())]
    full = [row["id"] for row in covered if statuses.get(row["id"]) == "ok"]
    complete = sum(_full_grade(grades.get(case)) for case in full)
    return {
        "evidence_coverage": _rate(len(covered), len(positives)),
        "complete": _rate(complete, len(covered)),
        "end_to_end_complete": _rate(complete, len(positives)),
        "points": _point_coverage(positives, grades),
        "false_abstention": sum(statuses.get(row["id"]) == "insufficient" for row in positives),
    }


def _point_coverage(positives: list[dict], grades: dict) -> dict:
    supported = [(row["id"], point) for row in positives
                 for point, sources in row["evidence_review"].items() if sources]
    correct = sum(case in grades and grades[case].points[point] for case, point in supported)
    return _rate(correct, len(supported))


def _abstention_metrics(cases: list[dict], statuses: dict) -> dict:
    negatives = [row for row in cases if row["expected_status"] == "insufficient"]
    sent = [row["id"] for row in negatives if row["messages"] is not None]
    return {
        "abstention": _rate(sum(statuses.get(case) == "insufficient" for case in sent), len(sent)),
        "empty_retrieval_negatives": len(negatives) - len(sent),
    }


def _request_metrics(cases: list[dict], results: dict, statuses: dict) -> dict:
    costs = [(row.get("usage") or {}).get("cost") for row in results.values()]
    return {
        "json": _rate(sum(row.get("json_valid", False) for row in results.values()), len(results)),
        "timeout": _rate(list(statuses.values()).count("timeout"), len(results)),
        "missing_attempts": sum(row.get("messages") is not None for row in cases) - len(results),
        "latency_seconds": _latency(results),
        "reported_cost_usd": sum(cost for cost in costs if cost is not None),
        "missing_cost": costs.count(None),
        "missing_usage": sum(row.get("usage") is None for row in results.values()),
    }


def model_metrics(cases: list[dict], results: dict, grades: dict) -> dict:
    statuses = {key: row["status"] for key, row in results.items()}
    citations = [supported for grade in grades.values() for supported in grade.citation_supported]
    return {
        **_answer_metrics(cases, statuses, grades),
        **_abstention_metrics(cases, statuses),
        **_request_metrics(cases, results, statuses),
        "citation_support": _rate(sum(citations), len(citations)),
        "invalid_citation": list(statuses.values()).count("invalid_citation"),
    }


def _index_attempts(frozen: dict, attempts: list[dict]) -> dict:
    cases = {row["id"]: row for row in frozen["cases"]}
    digest = _digest(frozen)
    if len({row.get("run_id") for row in attempts}) > 1:
        raise ValueError("作答來自不同執行批次")
    index = {}
    for row in attempts:
        case = cases.get(row["case_id"])
        if (case is None or case["messages"] is None or row["model"] not in MODELS
                or row["messages_sha256"] != case["messages_sha256"]
                or row.get("frozen_sha256") != digest or row.get("smoke")):
            raise ValueError("作答與凍結資料不符，或混入試跑結果")
        key = row["case_id"], row["model"]
        if key in index:
            raise ValueError("同一模型與題目有重複作答")
        index[key] = row
    if len({row["grade_id"] for row in attempts}) != len(attempts):
        raise ValueError("作答的匿名 ID 重複")
    return index


def _blind_rows(frozen: dict, index: dict) -> list[dict]:
    cases = {row["id"]: row for row in frozen["cases"]}
    rows = []
    for (case_id, _), attempt in index.items():
        if attempt["status"] not in {"ok", "invalid_citation"}:
            continue
        case = cases[case_id]
        statements = attempt.get("statements")
        if statements is None:
            statements = [stmt.model_dump() for stmt in parse_chat_statements(attempt["content"])]
        rows.append({"grade_id": attempt["grade_id"], "question": case["question"],
                     "messages": case["messages"], "points": case["points"],
                     "evidence_review": case["evidence_review"],
                     "statements": statements})
    return sorted(rows, key=lambda row: row["grade_id"])


def _validated_grades(frozen: dict, index: dict, grades: list[AnswerGrade]) -> dict:
    expected = {row["grade_id"]: row for row in _blind_rows(frozen, index)}
    entered = {grade.grade_id: grade for grade in grades}
    if len(entered) != len(grades) or entered.keys() != expected.keys():
        raise ValueError("盲評有缺漏、重複或未知評分 ID")
    for key, grade in entered.items():
        row = expected[key]
        if grade.points.keys() != {point["id"] for point in row["points"]}:
            raise ValueError(f"{key} 的要點標註不符")
        if len(grade.citation_supported) != len(row["statements"]):
            raise ValueError(f"{key} 的引用標註數與陳述數不符")
    return entered


def summarize_comparison(frozen: dict, attempts: list[dict], grades: list[AnswerGrade]) -> dict:
    index = _index_attempts(frozen, attempts)
    entered = _validated_grades(frozen, index, grades)
    by_model = {}
    for model in MODELS:
        results = {case: row for (case, name), row in index.items() if name == model}
        graded = {case: entered[row["grade_id"]] for case, row in results.items()
                  if row["grade_id"] in entered}
        by_model[model] = model_metrics(frozen["cases"], results, graded)
    comparisons = []
    for row in frozen["cases"]:
        results = {}
        for model in MODELS:
            attempt = index.get((row["id"], model))
            results[model] = _comparison_row(row, attempt, entered)
        complete = [entry["complete"] for entry in results.values()]
        winner = None
        if row["expected_status"] == "ok" and all(row["evidence_review"].values()):
            winner = "tie" if complete[0] == complete[1] else MODELS[complete.index(True)]
        comparisons.append({"id": row["id"], "expected_status": row["expected_status"],
                            "winner": winner, "results": results})
    return {"models": by_model, "comparisons": comparisons, "frozen_sha256": _digest(frozen)}


def _comparison_row(row: dict, attempt: dict | None, grades: dict) -> dict:
    if attempt is None:
        status = "no_evidence" if row["messages"] is None else "not_run"
        return {"status": status, "complete": False, "grade": None}
    grade = grades.get(attempt["grade_id"])
    complete = (attempt["status"] == "ok" and row["expected_status"] == "ok"
                and all(row["evidence_review"].values()) and _full_grade(grade))
    return {"status": attempt["status"], "complete": complete,
            "grade": grade.model_dump() if grade else None}


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _write_row(output, row: dict) -> None:
    output.write(json.dumps(row, ensure_ascii=False) + "\n")
    output.flush()


def _prepare_cli(args) -> int:
    if not args.db.is_file():
        raise ValueError("找不到研究資料庫")
    cases = [GenerationCase.model_validate(row) for row in _read_rows(args.questions)]
    frozen = prepare_cases(
        NewsStore(args.db), cases, snapshot_id=args.research_snapshot,
        snapshot_date=args.snapshot_date,
        provider=LocalEmbedding(args.model_dir, family=args.model_family),
    )
    frozen["questions_sha256"] = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    _write_json(args.output, frozen)
    return 0


def _run_cli(args, frozen: dict) -> int:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("缺少 OPENROUTER_API_KEY")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output, httpx.Client(timeout=TIMEOUT) as client:
        for row in run_comparison(frozen, client, api_key=api_key, smoke=args.smoke):
            _write_row(output, row)
            if row["http_status"] in {401, 403}:
                return 1
    return 0


def _summarize_cli(args, frozen: dict) -> int:
    attempts = _read_rows(args.attempts)
    if args.blind_output:
        rows = _blind_rows(frozen, _index_attempts(frozen, attempts))
        args.blind_output.parent.mkdir(parents=True, exist_ok=True)
        with args.blind_output.open("x", encoding="utf-8") as output:
            for row in rows:
                _write_row(output, row)
    else:
        grades = [AnswerGrade.model_validate(row) for row in _read_rows(args.grades)]
        _write_json(args.output, summarize_comparison(frozen, attempts, grades))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="比較 Haiku 與 Luna 的新聞問答")
    modes = parser.add_subparsers(dest="command", required=True)
    prepare = modes.add_parser("prepare")
    for option in ("db", "model-dir", "questions", "output"):
        prepare.add_argument(f"--{option}", type=Path, required=True)
    prepare.add_argument("--snapshot-date", type=date.fromisoformat, required=True)
    prepare.add_argument("--research-snapshot", required=True)
    add_model_family_argument(prepare)
    run = modes.add_parser("run")
    run.add_argument("--frozen", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    summarize = modes.add_parser("summarize")
    summarize.add_argument("--frozen", type=Path, required=True)
    summarize.add_argument("--attempts", type=Path, required=True)
    summarize.add_argument("--grades", type=Path)
    summary_output = summarize.add_mutually_exclusive_group(required=True)
    summary_output.add_argument("--blind-output", type=Path)
    summary_output.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            return _prepare_cli(args)
        frozen = json.loads(args.frozen.read_text(encoding="utf-8-sig"))
        if args.command == "run":
            return _run_cli(args, frozen)
        if args.output and not args.grades:
            parser.error("--output 需要 --grades")
        return _summarize_cli(args, frozen)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
