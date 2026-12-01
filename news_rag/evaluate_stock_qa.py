import argparse
import json
import os
import platform
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter, process_time
from typing import Literal

import httpx
from pydantic import BaseModel, Field, model_validator

from news_rag.ai_event_analogs import AnalogQuery, find_event_analogs
from news_rag.answer import verbatim_evidence
from news_rag.ask import answer_question
from news_rag.citation_evidence import cross_language_order
from news_rag.cloud_passage_reranking import (
    MODEL_PRICES,
    CloudRerankError,
    OpenRouterReranker,
    summarize_rounds,
)
from news_rag.embeddings import (
    EmbeddingProvider,
    LocalEmbedding,
    _snapshot,
    add_model_family_argument,
    vector_rank,
)
from news_rag.evaluate import _corpus_hash, _snapshot_store
from news_rag.market_data import MarketSnapshot, read_market_snapshot
from news_rag.passage_reranking import ChunkCandidate, rerank_chunks, selected_chunks
from news_rag.reranking import RERANK_CANDIDATES, LocalReranker, Reranker
from news_rag.research_corpus import current_corpus_id, read_research_news
from news_rag.retrieval import (
    TAIPEI,
    EvidenceTuning,
    RetrievalResult,
    retrieve,
    visibility_upper,
)
from news_rag.sec_filing import parse_sec_filing_query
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
    # 上面直接測股價元件；再走一次 API 的問答入口，分流若把題目送往別的分支就會在這裡現形。
    served = answer_question(store, label.question, now=now, as_of=label.as_of,
                             provider=provider).stock_context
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
        "routed_consistent": served == context,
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
        "routed_consistent": sum(row["routed_consistent"] for row in rows),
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


def _research_citations(question: ResearchQuestion, result: RetrievalResult) -> dict:
    hits = {row.id: row for row in result.hits}
    evidence = {key: span.match for key, span in result.passages.items()}
    quotes = {"summary": [], "passage": [], "displayed_summary": []}
    for item in question.quotes:
        text = (evidence.get(item.news_id, "") if item.kind == "passage"
                else hits[item.news_id].summary if item.news_id in hits else "")
        matched = " ".join(item.quote.split()) in " ".join(text.split())
        quotes[item.kind].append(matched)
        if item.kind == "summary":
            quotes["displayed_summary"].append(matched and item.news_id not in evidence)
    expected = set(question.expected_ids)
    return {
        "id": question.id, "group": question.group, "mode": result.mode, "hits": list(hits),
        "recall_at_5": len(expected & hits.keys()) / len(expected) if expected else None,
        "summary_hit": all(quotes["summary"]) if quotes["summary"] else None,
        "displayed_summary_hit": (all(quotes["displayed_summary"])
                                  if quotes["displayed_summary"] else None),
        "passage_hit": all(quotes["passage"]) if quotes["passage"] else None,
    }


def _visible_research_ids(store: NewsStore, snapshot_id: str, upper: datetime) -> set[str]:
    visible = read_research_news(store, snapshot_id, upper=upper, include_history=True)
    return {doc.record.id for doc in visible.documents}


def _research_row(store, question, snapshot_id, batches, now, provider):
    upper = visibility_upper(question.as_of, now)
    ids = _visible_research_ids(store, snapshot_id, upper)
    began = perf_counter()
    result = retrieve(
        store, question.question, as_of=question.as_of, now=now, provider=provider,
        research_snapshot_id=snapshot_id, research_only=True,
    )
    retrieval_seconds = perf_counter() - began
    if provider is not None and result.mode != "hybrid" and result.hits:
        raise ValueError("正文向量索引缺失或過期，請重建後再執行評估")
    assessed = {
        **_research_citations(question, result),
        "retrieval_seconds": retrieval_seconds,
        "events_correct": None, "stocks_correct": None, "status_correct": None,
        "future_news_hits": len({item.id for item in result.hits} - ids),
        "future_price_legs": 0,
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


def _citation_queries(
    store: NewsStore, question: ResearchQuestion, now: datetime, snapshot_id: str,
    provider: EmbeddingProvider | None, reranker: Reranker | None, *,
    select_evidence: bool = False, exact_filing: bool = False,
) -> dict:
    options = dict(as_of=question.as_of, now=now, research_snapshot_id=snapshot_id,
                   research_only=True, provider=provider)
    if select_evidence:
        options.update(select_citation_evidence=True, exact_sec_filing=exact_filing)
    began = perf_counter()
    result = retrieve(store, question.question, limit=5, reranker=reranker,
                      strict_rerank=reranker is not None, **options)
    elapsed = perf_counter() - began
    candidate_start = perf_counter()
    candidates = retrieve(store, question.question, limit=RERANK_CANDIDATES, **options)
    candidate_elapsed = perf_counter() - candidate_start
    if provider is not None and (result.mode != "hybrid" or candidates.mode != "hybrid"):
        raise ValueError("正文向量索引缺失或過期，請重建後再執行評估")
    if select_evidence and (
        result.citation_candidates is None or candidates.citation_candidates is None
    ):
        raise ValueError("摘要向量索引缺失或過期，請重建後再執行評估")

    row = _citation_row(store, question, now, snapshot_id, result, candidates, elapsed)
    if exact_filing:
        began = perf_counter()
        expanded = _cross_language_result(question.question, result, candidates)
        cross_elapsed = candidate_elapsed + perf_counter() - began
        row["cross_language"] = _citation_row(
            store, question, now, snapshot_id, expanded, candidates, cross_elapsed,
        )
    return row


def _cross_language_result(
    question: str, original: RetrievalResult, candidates: RetrievalResult,
) -> RetrievalResult:
    if parse_sec_filing_query(question, candidates.hits) is not None:
        return original
    chunks = candidates.citation_candidates or {}
    hits = cross_language_order(question, candidates.hits, chunks)[:5]
    return RetrievalResult(hits, candidates.mode, {
        item.id: candidates.passages[item.id] for item in hits if item.id in candidates.passages
    }, chunks)


def _citation_row(
    store: NewsStore, question: ResearchQuestion, now: datetime, snapshot_id: str,
    result: RetrievalResult, candidates: RetrievalResult, elapsed: float,
) -> dict:
    visible = _visible_research_ids(store, snapshot_id, visibility_upper(question.as_of, now))
    expected = set(question.expected_ids)
    candidate_ids = [hit.id for hit in candidates.hits]
    found = expected.intersection(candidate_ids)
    hits = {hit.id for hit in result.hits}
    candidate_citations = _research_citations(question, candidates)
    displayed = result
    if result.citation_candidates is not None:
        displayed = verbatim_evidence(question.question, result) or result
    candidate_chunks = candidates.citation_candidates or {}
    body_candidates = [
        any(" ".join(label.quote.split()) in " ".join(record.body[chunk.start:chunk.end].split())
            for record in candidates.hits if record.id == label.news_id and record.body is not None
            for chunk in candidate_chunks.get(record.id, ()))
        for label in question.quotes if label.kind == "passage"
    ]
    return {
        **_research_citations(question, result),
        "displayed_summary_hit": _research_citations(question, displayed)["displayed_summary_hit"],
        "displayed_empty": not displayed.hits,
        "candidates": candidate_ids,
        "missing_from_candidates": sorted(expected - found),
        "in_candidates_below_five": [key for key in candidate_ids[5:] if key in expected],
        "candidate_recall_at_20": len(found) / len(expected) if expected else None,
        "candidate_summary_hit": candidate_citations["summary_hit"],
        "candidate_passage_hit": candidate_citations["passage_hit"],
        "candidate_chunk_hit": (
            all(body_candidates) if body_candidates and candidates.citation_candidates is not None
            else None
        ),
        "primary_evidence": {
            item.id: ({"kind": "passage", "start": span.start, "end": span.end, "text": span.match}
                      if (span := result.passages.get(item.id)) else
                      {"kind": "summary", "text": item.summary})
            for item in displayed.hits
        },
        "empty_correct": None if expected else not hits,
        "future_news_hits": len((hits | set(candidate_ids)) - visible),
        "retrieval_seconds": elapsed,
    }


def _citation_metrics(rows: list[dict]) -> dict:
    metrics = {
        "questions": len(rows), "future_news_hits": sum(row["future_news_hits"] for row in rows),
    }
    for key in ("candidate_recall_at_20", "candidate_summary_hit", "candidate_passage_hit",
                "candidate_chunk_hit", "recall_at_5", "summary_hit", "passage_hit",
                "displayed_summary_hit"):
        values = [row[key] for row in rows if row[key] is not None]
        metrics[key] = mean(values) if values else None
        metrics[f"{key}_questions"] = len(values)
    negatives = [row["empty_correct"] for row in rows if row["empty_correct"] is not None]
    elapsed = sorted(row["retrieval_seconds"] for row in rows)
    return {
        **metrics, "empty_correct": sum(negatives), "empty_questions": len(negatives),
        "retrieval_p50_seconds": median(elapsed),
        "retrieval_p95_seconds": elapsed[(95 * len(elapsed) - 1) // 100],
    }


def _contains_quote(text: str, quote: str) -> bool:
    return " ".join(quote.split()) in " ".join(text.split())


def _quote_ranks(labels: list[QuoteLabel], chunks: list[ChunkCandidate]) -> list[int | None]:
    return [
        next((rank for rank, chunk in enumerate(chunks, 1)
              if chunk.news_id == label.news_id and _contains_quote(chunk.text, label.quote)), None)
        for label in labels
    ]


def passage_candidate_diagnostics(
    question: ResearchQuestion, top_five: RetrievalResult, top_twenty: RetrievalResult,
) -> list[dict]:
    labels = [label for label in question.quotes if label.kind == "passage"]
    article_ranks = {hit.id: rank for rank, hit in enumerate(top_twenty.hits, 1)}
    five_ranks = _quote_ranks(labels, selected_chunks(top_five))
    twenty_ranks = _quote_ranks(labels, selected_chunks(top_twenty))
    return [
        {"news_id": label.news_id, "quote": label.quote,
         "article_rank": article_ranks.get(label.news_id), "in_top5_pool": five is not None,
         "in_top20_pool": twenty is not None,
         "baseline_selected": label.news_id in top_five.passages
         and _contains_quote(top_five.passages[label.news_id].match, label.quote)}
        for label, five, twenty in zip(labels, five_ranks, twenty_ranks, strict=True)
    ]


def _passage_query(store, question, now, snapshot_id, provider, limit,
                   tuning=None):
    result = retrieve(
        store, question.question, limit=limit, as_of=question.as_of, now=now,
        research_snapshot_id=snapshot_id, research_only=True, provider=provider,
        select_citation_evidence=True, exact_sec_filing=True, tuning=tuning,
    )
    if result.mode != "hybrid" or result.citation_candidates is None:
        raise ValueError("正文或摘要向量索引缺失或過期，請重建後再執行段落評估")
    return result


def _indexed_quote_details(store, snapshot_id, profile_key, diagnostics):
    if not diagnostics:
        return []
    ids = sorted({label["news_id"] for label in diagnostics})
    by_id = defaultdict(list)
    with store.connection() as db:
        rows = db.execute("""
            SELECT d.news_id, json_extract(d.payload, '$.record.language'),
                   json_extract(d.payload, '$.record.body'), v.ordinal, v.start, v.end
            FROM research_documents AS d
            LEFT JOIN news_passage_vectors AS v
              ON v.id = d.news_id AND v.profile = ? AND v.strategy = ? AND v.ordinal >= 0
            WHERE d.snapshot_id = ? AND d.news_id IN (SELECT value FROM json_each(?))
            ORDER BY d.news_id, v.ordinal
        """, (*_snapshot(profile_key, "body"), snapshot_id, json.dumps(ids)))
        for news_id, language, body, ordinal, start, end in rows:
            text = ""
            if body and start is not None and end is not None and 0 <= start < end <= len(body):
                text = body[start:end]
            by_id[news_id].append((language, ordinal, text))
    for label in diagnostics:
        spans = by_id[label["news_id"]]
        label["source_language"] = spans[0][0] if spans else None
        label["indexed_ordinals"] = [
            ordinal for _, ordinal, text in spans
            if ordinal is not None and _contains_quote(text, label["quote"])
        ]
    return [
        news_id for news_id in ids
        if len(sets := [set(label["indexed_ordinals"]) for label in diagnostics
                        if label["news_id"] == news_id]) > 1 and not set.intersection(*sets)
    ]


_CHUNK_CUTOFFS = {f"chunk_hit_at_{k}": k for k in (1, 3, 5)}


def _chunk_key(chunk: ChunkCandidate) -> tuple[str, int, int, int]:
    return chunk.news_id, chunk.ordinal, chunk.start, chunk.end


def passage_pool_digest(
    pools: list[tuple[ResearchQuestion, list[str], list[ChunkCandidate]]],
) -> str:
    payload = [
        [question.id, question.question, question.as_of.isoformat() if question.as_of else None,
         articles,
         [(*_chunk_key(chunk), sha256(chunk.text.encode()).hexdigest()) for chunk in chunks]]
        for question, articles, chunks in sorted(pools, key=lambda pool: pool[0].id)
    ]
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _passage_row(common, labels, chunks, elapsed, cpu, bge_timing=(0, 0.0, 0.0)):
    pairs, bge_seconds, bge_cpu = bge_timing
    ranks = _quote_ranks(labels, chunks)
    first_rank = min((rank for rank in ranks if rank is not None), default=None)
    return {
        **common, "chunks": [{k: v for k, v in asdict(chunk).items() if k != "text"}
                             for chunk in chunks],
        "first_matching_chunk_ranks": ranks,
        "first_matching_chunk_rank": first_rank,
        "valid_chunks": [_chunk_key(chunk) for chunk in chunks if any(
            chunk.news_id == label.news_id and _contains_quote(chunk.text, label.quote)
            for label in labels
        )],
        **{key: all(rank is not None and rank <= k for rank in ranks)
           if ranks else None for key, k in _CHUNK_CUTOFFS.items()},
        "retrieval_seconds": elapsed, "bge_pairs": pairs, "bge_seconds": bge_seconds,
        "cpu_seconds": cpu, "bge_cpu_seconds": bge_cpu,
    }


def _passage_hits(rows: list[dict]) -> dict:
    return {"questions": len(rows), **{
        key: sum(bool(row[key]) for row in rows) for key in _CHUNK_CUTOFFS
    }}


def _passage_variant(rows: list[dict], warmup_seconds: float | None) -> dict:
    labelled = [row for row in rows if row["first_matching_chunk_ranks"]]
    in_pool = [row for row in labelled if all(label["in_top5_pool"] for label in row["labels"])]
    metrics = _citation_metrics(rows)
    metrics.update(
        passage_questions=_passage_hits(labelled),
        complete_candidate_pool=_passage_hits(in_pool),
        by_language={language: _passage_hits([row for row in labelled if row[key] == language])
                     for key, language in (("query_language", "zh"), ("query_language", "en"),
                                           ("language_pair", "cross_language"))},
        bge_pairs=sum(row["bge_pairs"] for row in rows),
        bge_seconds=sum(row["bge_seconds"] for row in rows),
        cpu_seconds=sum(row["cpu_seconds"] for row in rows),
        bge_cpu_seconds=sum(row["bge_cpu_seconds"] for row in rows),
        valid_chunk_count=sum(len(row["valid_chunks"]) for row in rows),
        covered_labels=sum(sum(rank is not None for rank in row["first_matching_chunk_ranks"])
                           for row in labelled),
        projected_bge_pairs=sum(len(row["chunks"]) for row in rows if len(row["chunks"]) > 1),
    )
    for name, values in (
        ("candidate_count", [len(row["chunks"]) for row in rows]),
        ("cpu", [row["cpu_seconds"] for row in rows]),
    ):
        metrics[f"{name}_p50"], metrics[f"{name}_p95"] = median(values), _p95(values)
    bge_times = sorted(row["bge_seconds"] for row in rows if row["bge_pairs"])
    if bge_times:
        metrics["bge_p50_seconds"] = median(bge_times)
        metrics["bge_p95_seconds"] = bge_times[(95 * len(bge_times) - 1) // 100]
    return {"metrics": metrics, "questions": rows, "warmup_seconds": warmup_seconds}


def _p95(values):
    return sorted(values)[(95 * len(values) - 1) // 100]


def _indexed_scores(store, question, provider, labels, chunks, cap, threshold):
    for label in labels:
        label["indexed_chunks"] = []
        label["candidate_miss"] = _label_candidate_miss(label)
    ids = {label["news_id"] for label in labels if label["indexed_ordinals"]}
    if not ids:
        return
    with store.connection() as db:
        scores = vector_rank(db, ids, provider, question.question, min_score=-1.01)
    if scores is None:
        raise ValueError("無法取得已索引引文的 E5 分數")
    by_id = defaultdict(list)
    for score in scores:
        if score.ordinal is not None:
            by_id[score.id].append(score)
    in_pool = {_chunk_key(chunk) for chunk in chunks}
    for label in labels:
        label["indexed_chunks"] = _describe_indexed_chunks(
            label, by_id[label["news_id"]], in_pool, cap, threshold,
        )


def _label_candidate_miss(label):
    rank = label["article_rank"]
    if rank is None or rank > 5:
        return "outside_top5_articles"
    if not label["indexed_ordinals"]:
        return "no_complete_indexed_chunk"
    return None


def _describe_indexed_chunks(label, scores, in_pool, cap, threshold):
    return [
        dict(ordinal=hit.ordinal, start=hit.start, end=hit.end, e5_score=hit.score,
             article_chunk_rank=rank, in_pool=(hit.id, hit.ordinal, hit.start, hit.end) in in_pool,
             reason=_candidate_reason(label["article_rank"], hit.score, rank, cap, threshold))
        for rank, hit in enumerate(scores, 1) if hit.ordinal in label["indexed_ordinals"]
    ]


def _candidate_reason(article_rank, score, rank, cap, threshold):
    if article_rank is None or article_rank > 5:
        return "outside_top5_articles"
    if score < threshold:
        return "below_threshold"
    if rank > cap:
        return "above_article_cap"
    return "in_pool"


def _passage_diagnostics(store, question, now, snapshot_id, provider, five, twenty, elapsed):
    common = _citation_row(store, question, now, snapshot_id, five, twenty, elapsed)
    labels = passage_candidate_diagnostics(question, five, twenty)
    split = _indexed_quote_details(store, snapshot_id, provider.profile_key, labels)
    language = "zh" if re.search(r"[\u3400-\u9fff]", question.question) else "en"
    sources = {label["source_language"] for label in labels} - {None}
    common.update(labels=labels, split_label_documents=split, query_language=language,
                  language_pair="cross_language" if sources - {language} else language)
    return common


def _passage_comparison(before: list[dict], after: list[dict]) -> dict:
    pairs = list(zip(before, after, strict=True))
    return {
        key: {
            "gained": [left["id"] for left, right in pairs if left[key] is False and right[key]],
            "lost": [left["id"] for left, right in pairs if left[key] and right[key] is False],
        }
        for key in _CHUNK_CUTOFFS
    }


def _evaluate_passage_ranking(
    store, questions, now, snapshot_id, provider, reranker, *,
    cap=3, threshold=0.80, expected_digest=None, frozen_pools=None,
):
    baseline, reranked = [], []
    pools = []
    e5_warmup = bge_warmup = None
    tuning = EvidenceTuning(candidate_max_per_article=cap, candidate_min_score=threshold)
    candidate_config = dict(citation_candidate_max_per_article=cap,
                            citation_candidate_min_score=threshold)
    for question in questions:
        if e5_warmup is None:
            began = perf_counter()
            warm = _passage_query(store, question, now, snapshot_id, provider, 5, tuning)
            selected_chunks(warm)
            e5_warmup = perf_counter() - began
        began, cpu_began = perf_counter(), process_time()
        five = _passage_query(store, question, now, snapshot_id, provider, 5, tuning)
        chunks = selected_chunks(five)
        elapsed, cpu = perf_counter() - began, process_time() - cpu_began
        pools.append((question, [hit.id for hit in five.hits], chunks))
        pairs = len(chunks) if len(chunks) > 1 else 0
        if reranker is not None and pairs and bge_warmup is None:
            began = perf_counter()
            rerank_chunks(question.question, chunks, reranker)
            bge_warmup = perf_counter() - began
        if reranker is not None:
            began, cpu_began = perf_counter(), process_time()
            reordered = rerank_chunks(question.question, chunks, reranker)
            bge_seconds = perf_counter() - began if pairs else 0.0
            bge_cpu = process_time() - cpu_began if pairs else 0.0
            if sorted(map(_chunk_key, chunks)) != sorted(map(_chunk_key, reordered)):
                raise ValueError("E5 與 BGE 的候選不同")
        twenty = _passage_query(store, question, now, snapshot_id, provider, RERANK_CANDIDATES)
        common = _passage_diagnostics(
            store, question, now, snapshot_id, provider, five, twenty, elapsed,
        )
        labels = [label for label in question.quotes if label.kind == "passage"]
        _indexed_scores(store, question, provider, common["labels"], chunks, cap, threshold)
        if common["future_news_hits"]:
            raise ValueError("段落評測含晚於截止日的來源")
        baseline.append(_passage_row(common, labels, chunks, elapsed, cpu))
        if reranker is not None:
            reranked.append(_passage_row(common, labels, reordered, elapsed + bge_seconds,
                                         cpu + bge_cpu, (pairs, bge_seconds, bge_cpu)))
    digest = passage_pool_digest(pools)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("段落候選雜湊與第一階段不同")
    if frozen_pools is not None:
        frozen_pools.extend(pools)
    report = {"corpus_id": snapshot_id, "index_strategies": ["body", "summary"],
              "passage_pool_digest": digest, "passage_candidate_config": candidate_config,
              "index_keys": [list(_snapshot(provider.profile_key, s)) for s in ("body", "summary")],
              "hybrid_evidence_exact": _passage_variant(baseline, e5_warmup)}
    if reranked:
        report["hybrid_passage_rerank"] = _passage_variant(reranked, bge_warmup)
        report["comparison"] = _passage_comparison(baseline, reranked)
    return report


def _cloud_passage_row(ranker, question, chunks, baseline):
    started, cpu = perf_counter(), process_time()
    error, billed, ordered = None, {}, []
    try:
        ranking = ranker.rank(question.question, [chunk.text for chunk in chunks])
        ordered = [chunks[index] for index in ranking.order]
        billed = ranking.billed_units
    except CloudRerankError as exc:
        error = str(exc)
    elapsed = perf_counter() - started if len(chunks) > 1 else 0.0
    labels = [label for label in question.quotes if label.kind == "passage"]
    row = _passage_row(baseline, labels, ordered, baseline["retrieval_seconds"] + elapsed,
                       baseline["cpu_seconds"] + process_time() - cpu)
    if error:
        row.update(dict.fromkeys(_CHUNK_CUTOFFS))
    row.update(cloud_seconds=elapsed, cloud_requested=len(chunks) > 1,
               cloud_error=error, billed_units=billed)
    return row


def _cloud_round_metrics(before, after, baseline_p95):
    top3 = _passage_comparison(before, after)["chunk_hit_at_3"]
    newly_found = [row["id"] for row in before if any(
        label["in_top5_pool"] and not any(
            chunk["in_pool"] and (chunk["article_chunk_rank"] or 0) in (1, 2, 3)
            for chunk in label["indexed_chunks"]
        ) for label in row["labels"]
    )]
    return {**top3, "net_gain": len(top3["gained"]) - len(top3["lost"]),
            "new_evidence_gains": [key for key in top3["gained"] if key in newly_found],
            "top3": {row["id"]: row["chunk_hit_at_3"] for row in after},
            "baseline_p95": baseline_p95,
            "cloud_p95": _p95([row["retrieval_seconds"] for row in after]),
            "extra_query_p95": _p95([row["cloud_seconds"] for row in after]),
            "failures": sum(bool(row["cloud_error"]) for row in after)}


def _cloud_passage_round(store, questions, now, snapshot_id, provider, ranker,
                         options, reference, expected_digest):
    pools = []
    report = _evaluate_passage_ranking(
        store, questions, now, snapshot_id, provider, None,
        expected_digest=expected_digest, frozen_pools=pools, **options,
    )
    _check_cloud_reference(report, reference)
    warmup = next(((question, chunks) for question, _, chunks in pools if len(chunks) > 1), None)
    baseline = report["hybrid_evidence_exact"]
    warmup_row = None
    if warmup is not None:
        question, chunks = warmup
        row = next(row for row in baseline["questions"] if row["id"] == question.id)
        warmup_row = _cloud_passage_row(ranker, question, chunks, row)
    after = [_cloud_passage_row(ranker, question, chunks, row)
             for (question, _, chunks), row in zip(pools, baseline["questions"], strict=True)]
    report["hybrid_passage_cloud"] = _passage_variant(
        after, warmup_row["cloud_seconds"] if warmup_row else None,
    )
    report["cloud_warmup"] = {key: warmup_row[key] for key in
                              ("id", "cloud_error", "billed_units")} if warmup_row else None
    report["comparison"] = _passage_comparison(baseline["questions"], after)
    report["cloud_round"] = _cloud_round_metrics(
        baseline["questions"], after, baseline["metrics"]["retrieval_p95_seconds"],
    )
    if warmup_row and warmup_row["cloud_error"]:
        report["cloud_round"]["failures"] += 1
    return report


def _check_cloud_reference(report, reference):
    keys = ("corpus_id", "passage_pool_digest", "passage_candidate_config", "index_keys")
    if any(report[key] != reference.get(key) for key in keys):
        raise ValueError("BGE 參照的快照、索引或候選雜湊不符")
    before = report["hybrid_evidence_exact"]["questions"]
    bge = reference.get("hybrid_passage_rerank", {}).get("questions", [])
    if [row["id"] for row in before] != [row["id"] for row in bge]:
        raise ValueError("BGE 參照的題目或順序不符")


def _cloud_report(rounds, reference, model, primary):
    rows = [row for result in rounds for row in result["hybrid_passage_cloud"]["questions"]
            if row["cloud_requested"]]
    rows.extend(result["cloud_warmup"] for result in rounds if result["cloud_warmup"])
    summary = summarize_rounds([result["cloud_round"] for result in rounds], primary=primary)
    billed = [row["billed_units"].get("total_tokens") for row in rows]
    costs = [row["billed_units"].get("cost") for row in rows]
    total = sum(value for value in billed if value is not None)
    summary.update(
        requests=len(rows), requests_with_billed_tokens=sum(x is not None for x in billed),
        errors=dict(Counter(row["cloud_error"] for row in rows if row["cloud_error"])),
        reported_total_tokens=total, requests_with_reported_cost=sum(x is not None for x in costs),
        reported_cost_usd=sum(value for value in costs if value is not None),
        estimated_reported_token_cost_usd=total * MODEL_PRICES[model] / 1e6,
    )
    return {"cloud_model": model, "cloud_summary": summary, "cloud_rounds": rounds,
            "bge_reference": reference["hybrid_passage_rerank"],
            "passage_pool_digest": rounds[0]["passage_pool_digest"]}


def evaluate_news_citations(
    store: NewsStore, questions: list[ResearchQuestion], now: datetime, snapshot_id: str,
    provider: EmbeddingProvider, *, reranker: Reranker | None = None,
    compare_evidence: bool = False, passage_reranker: Reranker | None = None,
    passage_candidate_report: bool = False,
    passage_candidate_max_per_article: int = 3, passage_candidate_min_score: float = 0.80,
    expected_passage_pool_digest: str | None = None,
) -> dict:
    questions = [question for question in questions
                 if question.analog is None and not is_stock_reaction_question(question.question)]
    if not questions:
        raise ValueError("題組沒有可評估的新聞內容問題")
    if passage_reranker is not None or passage_candidate_report:
        if reranker is not None or compare_evidence or (
            passage_reranker is not None and passage_candidate_report
        ):
            raise ValueError("請單獨執行段落候選診斷或重排 A/B 評估")
        with _snapshot_store(store) as fixed:
            if current_corpus_id(fixed) != snapshot_id:
                raise ValueError("段落評估的快照 ID 必須和目前研究快照一致")
            return _evaluate_passage_ranking(fixed, questions, now, snapshot_id, provider,
                                             passage_reranker,
                                             cap=passage_candidate_max_per_article,
                                             threshold=passage_candidate_min_score,
                                             expected_digest=expected_passage_pool_digest)
    variants = [("keyword", None, None, {}), ("hybrid", provider, None, {})]
    if reranker is not None:
        variants.append(("hybrid_rerank", provider, reranker, {}))
    if compare_evidence:
        variants.extend([
            ("hybrid_evidence", provider, None, {"select_evidence": True}),
            ("hybrid_evidence_exact", provider, None,
             {"select_evidence": True, "exact_filing": True}),
        ])
    with _snapshot_store(store) as fixed:
        report = {"corpus_id": snapshot_id}
        for name, model, scorer, options in variants:
            warmup = _citation_queries(
                fixed, questions[0], now, snapshot_id, model, scorer, **options,
            )["retrieval_seconds"]
            rows = [_citation_queries(fixed, question, now, snapshot_id, model, scorer, **options)
                    for question in questions]
            report[name] = {"metrics": _citation_metrics(rows), "questions": rows,
                            "warmup_seconds": warmup}
            if name == "hybrid_evidence_exact":
                cross = [row.pop("cross_language") for row in rows]
                report["hybrid_cross_language"] = {
                    "metrics": _citation_metrics(cross), "questions": cross,
                }
        if compare_evidence:
            _check_evidence_order(report)
    return report


def _check_evidence_order(report: dict) -> None:
    baseline, evidence = (report[name]["questions"] for name in ("hybrid", "hybrid_evidence"))
    if any(before[key] != after[key] for before, after in zip(baseline, evidence, strict=True)
           for key in ("hits", "candidates")):
        raise ValueError("引文比較改變了 RRF 的文章順序")
    report["index_strategies"] = ["body", "summary"]


def _evaluation_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="評估台美股新聞問答與行情引用")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, default=date(2026, 11, 27))
    parser.add_argument("--model-dir", type=Path)
    add_model_family_argument(parser)
    parser.add_argument("--research-snapshot", help="使用固定研究快照與研究題組")
    parser.add_argument("--news-citations", action="store_true", help="比較新聞內容候選與引文")
    parser.add_argument("--citation-negative-questions", type=Path, help="新聞引用無答案題組")
    parser.add_argument("--rerank-model-dir", type=Path, help="本機新聞重排模型目錄")
    parser.add_argument("--compare-citation-evidence", action="store_true", help="比較引文品質")
    passage = parser.add_mutually_exclusive_group()
    passage.add_argument("--passage-candidate-report", action="store_true", help="檢查正文候選")
    passage.add_argument("--passage-rerank-model-dir", type=Path, help="本機正文段落重排模型目錄")
    passage.add_argument("--passage-cloud-model", choices=MODEL_PRICES, help="OpenRouter 段落重排")
    parser.add_argument("--passage-bge-reference", type=Path, help="相同候選池的 BGE 評測 JSON")
    parser.add_argument("--passage-cloud-primary", action="store_true", help="套用主題組品質門檻")
    parser.add_argument("--passage-candidate-max-per-article", type=int, choices=(3, 5, 8))
    parser.add_argument("--passage-candidate-min-score", type=float, choices=(0.80, 0.78, 0.76))
    parser.add_argument("--expected-passage-pool-digest")
    args = parser.parse_args()
    passage_rank = args.passage_rerank_model_dir or args.passage_cloud_model
    if args.passage_cloud_model:
        if not args.passage_bge_reference or not args.expected_passage_pool_digest:
            parser.error("雲端評估需要 --passage-bge-reference 和 --expected-passage-pool-digest")
        if (args.passage_candidate_max_per_article not in (None, 8)
                or args.passage_candidate_min_score not in (None, 0.80)):
            parser.error("雲端評估使用每篇 8 段及 0.80 門檻")
    elif args.passage_bge_reference or args.passage_cloud_primary:
        parser.error("BGE 對照及主題組門檻需要 --passage-cloud-model")
    if args.expected_passage_pool_digest is not None and (
        not passage_rank or not re.fullmatch(
            r"[0-9a-f]{64}", args.expected_passage_pool_digest,
        )
    ):
        parser.error("候選雜湊需要正文重排模式與 64 位小寫 SHA-256")
    if (args.passage_candidate_max_per_article or args.passage_candidate_min_score) and not (
        args.passage_candidate_report or passage_rank
    ):
        parser.error("正文候選設定需要段落評估")
    if args.passage_candidate_report or passage_rank:
        if not args.news_citations:
            parser.error("段落評估需要 --news-citations")
        if args.rerank_model_dir or args.compare_citation_evidence:
            parser.error("請單獨執行段落評估")
    if args.news_citations and not (
        args.research_snapshot and args.model_dir and args.citation_negative_questions
    ):
        parser.error("--news-citations 需要 --research-snapshot、--model-dir "
                     "和 --citation-negative-questions")
    if args.citation_negative_questions and not args.news_citations:
        parser.error("--citation-negative-questions 需要 --news-citations")
    if args.rerank_model_dir and not args.news_citations:
        parser.error("--rerank-model-dir 需要 --news-citations")
    if args.compare_citation_evidence and not args.news_citations:
        parser.error("--compare-citation-evidence 需要 --news-citations")
    return parser, args


def _cloud_cli_report(args, store, questions, now, provider, data, negatives):
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise ValueError("雲端評估需要環境變數 OPENROUTER_API_KEY")
    reference = json.loads(args.passage_bge_reference.read_text(encoding="utf-8-sig"))
    if not isinstance(reference, dict):
        raise ValueError("BGE 參照必須是評測 JSON 物件")
    identity = {"questions_digest": sha256(data).hexdigest(),
                "negative_questions_digest": sha256(negatives).hexdigest(),
                "snapshot_date": args.snapshot_date.isoformat()}
    if any(reference.get(name) != value for name, value in identity.items()):
        raise ValueError("BGE 參照的題組指紋或快照日期不符")
    questions = [question for question in questions
                 if question.analog is None and not is_stock_reaction_question(question.question)]
    if not questions:
        raise ValueError("題組沒有可評估的新聞內容問題")
    with _snapshot_store(store) as fixed, httpx.Client(timeout=10.0) as client:
        if current_corpus_id(fixed) != args.research_snapshot:
            raise ValueError("段落評估的快照 ID 必須和目前研究快照一致")
        ranker = OpenRouterReranker(client, key, args.passage_cloud_model)
        rounds = [_cloud_passage_round(
            fixed, questions, now, args.research_snapshot, provider, ranker,
            {"cap": 8, "threshold": 0.80}, reference, args.expected_passage_pool_digest,
        ) for _ in range(3)]
    return _cloud_report(rounds, reference, args.passage_cloud_model, args.passage_cloud_primary)


def _citation_cli_report(
    args: argparse.Namespace, store: NewsStore, data: bytes, now: datetime,
    provider: EmbeddingProvider,
) -> dict:
    negatives = args.citation_negative_questions.read_bytes()
    reranker = LocalReranker(args.rerank_model_dir) if args.rerank_model_dir else None
    questions = [ResearchQuestion.model_validate_json(line)
                 for line in data.splitlines() + negatives.splitlines() if line.strip()]
    options = {"compare_evidence": True} if args.compare_citation_evidence else {}
    for name in ("passage_candidate_max_per_article", "passage_candidate_min_score",
                 "expected_passage_pool_digest"):
        if (value := getattr(args, name)) is not None:
            options[name] = value
    if args.passage_candidate_report:
        options["passage_candidate_report"] = True
    if args.passage_rerank_model_dir:
        began = perf_counter()
        reranker_for_passages = LocalReranker(args.passage_rerank_model_dir)
        bge_load = perf_counter() - began
        options["passage_reranker"] = reranker_for_passages
    if args.passage_cloud_model:
        report = _cloud_cli_report(args, store, questions, now, provider, data, negatives)
    else:
        report = evaluate_news_citations(store, questions, now, args.research_snapshot, provider,
                                         reranker=reranker, **options)
    report["negative_questions_digest"] = sha256(negatives).hexdigest()
    if args.passage_candidate_report or args.passage_rerank_model_dir or args.passage_cloud_model:
        import torch

        report["negative_control_ids"] = [
            json.loads(line)["id"] for line in negatives.splitlines() if line.strip()
        ]
        report["cpu_model"] = platform.processor()
        report["embedding_device"] = str(getattr(getattr(provider, "model", None), "device", None))
        report["torch_num_threads"] = torch.get_num_threads()
    if reranker is not None:
        report["reranker_profile"] = reranker.profile_key
        report["reranker_device"] = reranker.device
    if args.passage_rerank_model_dir:
        report.update(reranker_profile=reranker_for_passages.profile_key,
                      reranker_device=reranker_for_passages.device,
                      bge_model_load_seconds=bge_load,
                      bge_batch_size=8, bge_max_tokens=512)
    return report


def main() -> int:
    parser, args = _evaluation_args()
    now = datetime.combine(args.snapshot_date, time.max, TAIPEI).astimezone(UTC)
    try:
        data = args.questions.read_bytes()
        began = perf_counter()
        provider = (LocalEmbedding(args.model_dir, family=args.model_family)
                    if args.model_dir else None)
        embedding_load = perf_counter() - began
        store = NewsStore(args.db)
        if args.news_citations:
            report = _citation_cli_report(args, store, data, now, provider)
            if (args.passage_candidate_report or args.passage_rerank_model_dir
                    or args.passage_cloud_model):
                report["embedding_model_load_seconds"] = embedding_load
        elif args.research_snapshot:
            questions = [ResearchQuestion.model_validate_json(line)
                         for line in data.splitlines() if line.strip()]
            report = evaluate_research_qa(store, questions, now, args.research_snapshot, provider)
        else:
            questions = [StockQuestion.model_validate_json(line)
                         for line in data.splitlines() if line.strip()]
            report = evaluate_stock_qa(store, questions, now, provider)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"snapshot_date": args.snapshot_date.isoformat(),
                      "questions_digest": sha256(data).hexdigest(),
                      "model_profile": provider.profile_key if provider else None,
                      **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
