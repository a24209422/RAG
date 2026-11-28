import argparse
import json
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from news_rag.ai_event_analogs import AnalogQuery, find_event_analogs
from news_rag.embeddings import EmbeddingProvider, LocalEmbedding
from news_rag.evaluate import _corpus_hash, _snapshot_store
from news_rag.market_data import MarketSnapshot, read_market_snapshot
from news_rag.research_corpus import read_research_news
from news_rag.retrieval import TAIPEI, retrieve, visibility_upper
from news_rag.stock_answer import (
    StockAnswerContext,
    StockSelection,
    build_stock_context,
    is_stock_reaction_question,
    rank_stock_events,
    stock_question_as_of,
)
from news_rag.store import NewsStore


class QuoteLabel(BaseModel):
    news_id: str
    quote: str = Field(min_length=1)
    kind: Literal["passage", "summary"] = "passage"


class StockQuestion(BaseModel):
    id: str
    question: str
    as_of: date | None = None
    expected: Literal["resolved", "ambiguous", "insufficient"]
    targets: list[StockSelection] = Field(default_factory=list)
    quotes: list[QuoteLabel] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_labels(self):
        if (self.expected == "insufficient") != (not self.targets):
            raise ValueError("只有資料不足題可以沒有標註事件")
        if not {quote.news_id for quote in self.quotes} <= {item.news_id for item in self.targets}:
            raise ValueError("原文標註必須對應事件標註")
        return self


def _pair(item) -> tuple[str, str, str]:
    return item.news_id, item.stock.market, item.stock.symbol


def _future_price_legs(
    context: StockAnswerContext, upper: datetime, markets: dict[str, MarketSnapshot],
) -> int:
    reaction = context.detail.reaction if context.detail else None
    if reaction is None:
        return 0
    sessions = {session.trading_day: session.close_at
                for session in markets[reaction.stock.market].sessions}
    return sum(leg.status == "available" and sessions[window.trading_day] >= upper
               for window in reaction.windows if window.trading_day in sessions
               for leg in (window.stock, window.benchmark))


def _quote_hit(
    context: StockAnswerContext, quotes: list[QuoteLabel], kind: Literal["passage", "summary"],
) -> bool | None:
    labels = [item for item in quotes if item.kind == kind]
    if not labels:
        return None
    if context.detail is None or context.evidence_kind != kind:
        return False
    detail = context.detail
    evidence = " ".join((detail.evidence or detail.summary).split())
    return any(detail.news_id == item.news_id and " ".join(item.quote.split()) in evidence
               for item in labels)


def _evaluate_question(
    store: NewsStore, label: StockQuestion, now: datetime, provider: EmbeddingProvider | None,
    markets: dict[str, MarketSnapshot],
) -> dict:
    if not is_stock_reaction_question(label.question):
        raise ValueError(f"{label.id} 未進入股價問答路徑")
    cutoff = stock_question_as_of(label.question, label.as_of)
    upper = visibility_upper(cutoff, now)
    ranked = rank_stock_events(store, label.question, topic=None, as_of=cutoff,
                               provider=provider, now=now)
    expected_ids = {item.news_id for item in label.targets}
    if provider is not None and ranked.mode != "hybrid" and expected_ids:
        raise ValueError("正文向量索引缺失或過期，請重建後再執行評估")
    context = build_stock_context(store, label.question, ranked, upper=upper)
    hits = {item.id for item in ranked.hits}
    pairs = {_pair(item) for item in label.targets}
    actual = _pair(context.detail) if context.detail else None
    return {
        "id": label.id, "hits": [item.id for item in ranked.hits], "expected": label.expected,
        "status": context.status, "selected": actual,
        "recall": len(expected_ids & hits) / len(expected_ids) if expected_ids else None,
        "selected_correct": context.status == "resolved" and actual in pairs,
        "ambiguous_correct": (context.status == "ambiguous"
                              and {_pair(item) for item in context.candidates} == pairs),
        "evidence_hit": _quote_hit(context, label.quotes, "passage"),
        "summary_hit": _quote_hit(context, label.quotes, "summary"),
        "future_news_hits": sum(item.visible_at >= upper for item in ranked.hits),
        "future_price_legs": _future_price_legs(context, upper, markets),
    }


def _metrics(rows: list[dict]) -> dict:
    recalls = [row["recall"] for row in rows if row["recall"] is not None]
    evidence = [row["evidence_hit"] for row in rows if row["evidence_hit"] is not None]
    summaries = [row["summary_hit"] for row in rows if row["summary_hit"] is not None]
    return {
        "questions": len(rows), "recall_questions": len(recalls),
        "recall_at_5": sum(recalls) / len(recalls) if recalls else None,
        "evidence_questions": len(evidence), "evidence_correct": sum(evidence),
        "summary_questions": len(summaries), "summary_correct": sum(summaries),
        "selection_questions": sum(row["expected"] == "resolved" for row in rows),
        "selected_correct": sum(row["expected"] == "resolved" and row["selected_correct"]
                                for row in rows),
        "ambiguous_questions": sum(row["expected"] == "ambiguous" for row in rows),
        "ambiguous_correct": sum(row["expected"] == "ambiguous" and row["ambiguous_correct"]
                                 for row in rows),
        "insufficient_questions": sum(row["expected"] == "insufficient" for row in rows),
        "insufficient_correct": sum(row["expected"] == row["status"] == "insufficient"
                                    for row in rows),
        "future_news_hits": sum(row["future_news_hits"] for row in rows),
        "future_price_legs": sum(row["future_price_legs"] for row in rows),
    }


def evaluate_stock_qa(
    store: NewsStore, questions: list[StockQuestion], now: datetime,
    provider: EmbeddingProvider | None = None,
) -> dict:
    variants = {"keyword": None} if provider is None else {"keyword": None, "hybrid": provider}
    with _snapshot_store(store) as snapshot:
        with snapshot.connection() as db:
            markets = {market: item for market in ("TW", "US")
                       if (item := read_market_snapshot(db, market)) is not None}
        report = {"corpus_digest": _corpus_hash(snapshot), "market_batches": {
            market: {"id": item.batch_id, "cutoff": item.cutoff.isoformat()}
            for market, item in markets.items()
        }}
        for name, model in variants.items():
            rows = [_evaluate_question(snapshot, label, now, model, markets) for label in questions]
            report[name] = {"metrics": _metrics(rows), "questions": rows}
    return report


class ResearchQuestion(BaseModel):
    id: str
    question: str
    group: str
    as_of: date | None = None
    expected_ids: list[str] = Field(default_factory=list)
    quotes: list[QuoteLabel] = Field(default_factory=list)
    analog: AnalogQuery | None = None
    expected_events: list[str] = Field(default_factory=list)
    expected_status: str | None = None
    expected_symbols: list[str] = Field(default_factory=list)


def _research_row(store, question, snapshot_id, batches, now, provider):
    upper = visibility_upper(question.as_of, now)
    visible = read_research_news(store, snapshot_id, upper=upper, include_history=True)
    ids = {doc.record.id for doc in visible.documents}
    began = perf_counter()
    result = retrieve(
        store, question.question, as_of=question.as_of, now=now, provider=provider,
        research_snapshot_id=snapshot_id, research_only=True,
    )
    retrieval_seconds = perf_counter() - began
    if provider is not None and result.mode != "hybrid" and result.hits:
        raise ValueError("正文向量索引缺失或過期，請重建後再執行評估")
    hits = {row.id: row for row in result.hits}
    evidence = {key: span.match for key, span in result.passages.items()}
    quotes = {"summary": [], "passage": []}
    for item in question.quotes:
        text = (evidence.get(item.news_id, "") if item.kind == "passage"
                else hits[item.news_id].summary if item.news_id in hits else "")
        quotes[item.kind].append(" ".join(item.quote.split()) in " ".join(text.split()))
    assessed = {
        "id": question.id, "group": question.group, "mode": result.mode, "hits": list(hits),
        "retrieval_seconds": retrieval_seconds,
        "recall_at_5": (len(set(question.expected_ids) & hits.keys()) / len(question.expected_ids)
                        if question.expected_ids else None),
        "summary_hit": all(quotes["summary"]) if quotes["summary"] else None,
        "passage_hit": all(quotes["passage"]) if quotes["passage"] else None,
        "events_correct": None, "stocks_correct": None, "status_correct": None,
        "future_news_hits": len(hits.keys() - ids), "future_price_legs": 0,
    }
    if question.analog is None:
        return assessed
    analog = question.analog.model_copy(update={"text": question.question})
    report = find_event_analogs(store, analog, upper=upper, provider=provider,
                                snapshot_id=snapshot_id, market_batch_ids=batches)
    assessed.update(
        events_correct={row.event_id for row in report.cases} == set(question.expected_events),
        stocks_correct={row.stock.symbol for row in report.cases} == set(question.expected_symbols),
        status_correct=(report.status == question.expected_status
                        if question.expected_status else None),
        future_price_legs=_future_analog_legs(store, report, batches, upper),
    )
    return assessed


def _future_analog_legs(store, report, batches, upper):
    with store.connection() as db:
        calendars = {
            market: {row.trading_day: row.close_at for row in batch.sessions}
            for market, key in batches.items()
            if (batch := read_market_snapshot(db, market, key)) is not None
        }
    return sum(
        leg.status == "available" and calendars[case.stock.market][window.trading_day] >= upper
        for case in report.cases if case.stock.market in calendars
        for window in case.windows if window.trading_day in calendars[case.stock.market]
        for leg in (window.stock, window.benchmark)
    )


def _research_metrics(rows):
    keys = (
        "recall_at_5", "summary_hit", "passage_hit", "events_correct", "stocks_correct",
        "status_correct",
    )
    metrics = {"questions": len(rows)}
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        metrics[key] = mean(values) if values else None
        metrics[f"{key}_questions"] = len(values)
    for key in ("future_news_hits", "future_price_legs"):
        metrics[key] = sum(row[key] for row in rows)
    elapsed = sorted(row["retrieval_seconds"] for row in rows)
    if elapsed:
        metrics["retrieval_p50_seconds"] = median(elapsed)
        metrics["retrieval_p95_seconds"] = elapsed[(95 * len(elapsed) - 1) // 100]
    return metrics


def evaluate_research_qa(store, questions, now, snapshot_id, provider=None):
    variants = {"keyword": None} if provider is None else {"keyword": None, "hybrid": provider}
    with _snapshot_store(store) as fixed:
        with fixed.connection() as db:
            batches = dict(db.execute("SELECT market, batch_id FROM current_market_batches"))
        report = {"corpus_id": snapshot_id, "market_batches": batches}
        for name, model in variants.items():
            rows = [_research_row(fixed, item, snapshot_id, batches, now, model)
                    for item in questions]
            report[name] = {
                "metrics": _research_metrics(rows), "questions": rows,
                "groups": {
                    group: _research_metrics([row for row in rows if row["group"] == group])
                    for group in sorted({item.group for item in questions})
                },
            }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="評估台美股新聞問答與行情引用")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, default=date(2026, 11, 27))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--research-snapshot", help="使用固定研究快照與研究題組")
    args = parser.parse_args()
    data = args.questions.read_bytes()
    now = datetime.combine(args.snapshot_date, time.max, TAIPEI).astimezone(UTC)
    try:
        provider = LocalEmbedding(args.model_dir) if args.model_dir else None
        store = NewsStore(args.db)
        if args.research_snapshot:
            questions = [ResearchQuestion.model_validate_json(line)
                         for line in data.splitlines() if line.strip()]
            report = evaluate_research_qa(store, questions, now, args.research_snapshot, provider)
        else:
            questions = [StockQuestion.model_validate_json(line)
                         for line in data.splitlines() if line.strip()]
            report = evaluate_stock_qa(store, questions, now, provider)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"snapshot_date": args.snapshot_date.isoformat(),
                      "questions_digest": sha256(data).hexdigest(),
                      "model_profile": provider.profile_key if provider else None,
                      **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
