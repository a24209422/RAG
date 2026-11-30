"""以同一份凍結研究語料比較本機與雲端 embedding。"""

import argparse
import gzip
import json
import math
import os
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import partial
from itertools import batched
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter, sleep
from typing import Literal

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel

from news_rag.chunking import CHUNK_RULES
from news_rag.embeddings import (
    IndexStrategy,
    PassagePlan,
    _corpus,
    _Passage,
    freeze_passages,
    rebuild_vectors,
    unit_vector,
    vector_rank,
)
from news_rag.evaluate_generation import _digest, _read_rows
from news_rag.evaluate_stock_qa import _contains_quote
from news_rag.research_corpus import (
    ResearchDocument,
    _utc,
    visible_research_records,
)
from news_rag.retrieval import EvidenceTuning, retrieve, visibility_upper
from news_rag.store import NewsStore

BASELINE = "bge-m3"
CLOUD = {
    "pplx-embed-v1-0.6b": ("perplexity/pplx-embed-v1-0.6b", "perplexity", 1024, 0.004),
    "qwen3-embedding-8b": ("qwen/qwen3-embedding-8b", "deepinfra", 4096, 0.01),
}
CLOUD_ALIASES = {"perplexity/pplx-embed-v1-0.6b": "pplx-embed-v1-0.6b"}
STRATEGIES: tuple[IndexStrategy, ...] = ("body", "summary")
QWEN_QUERY = (
    "Instruct: Given a news research question, retrieve relevant passages from news and company "
    "filings that answer the question.\nQuery:"
)
THRESHOLDS = (0.25, 0.40, 0.55, 0.65, 0.75, 0.82, 0.90)
NOW = datetime.max.replace(tzinfo=UTC, microsecond=0)


class Quote(BaseModel):
    news_id: str
    kind: Literal["passage"]
    quote: str


class EmbeddingQuestion(BaseModel):
    id: str
    split: Literal["calibration", "formal"]
    question: str
    as_of: date | None = None
    query_language: Literal["zh", "en"]
    expected_ids: list[str]
    quotes: list[Quote]
    expected_evidence_language: Literal["zh", "en"] | None


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_gzip(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _write_gzip(path: Path, payload) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _cutoff(case: EmbeddingQuestion, snapshot_date: date) -> datetime:
    return visibility_upper(min(case.as_of or snapshot_date, snapshot_date), NOW)


def _copy_source(source: Path, target: Path, snapshot_id: str, snapshot_date: date) -> None:
    with (
        closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as incoming,
        NewsStore(target).connection() as db,
    ):
        snapshot = incoming.execute(
            "SELECT id, manifest FROM research_snapshots WHERE id = ?", (snapshot_id,),
        ).fetchone()
        if snapshot is None:
            raise ValueError("查無指定研究快照")
        db.execute("INSERT INTO research_snapshots VALUES (?, ?)", snapshot)
        db.execute("INSERT INTO current_research_snapshot VALUES (1, ?)", (snapshot_id,))
        rows = incoming.execute(
            "SELECT * FROM research_documents WHERE snapshot_id = ? AND available_at < ?",
            (snapshot_id, _utc(visibility_upper(snapshot_date, NOW))),
        )
        for key, news_id, available, payload in rows:
            document = ResearchDocument.model_validate_json(payload).restricted()
            db.execute(
                "INSERT INTO research_documents VALUES (?, ?, ?, ?)",
                (key, news_id, available, document.model_dump_json()),
            )


def _case_coverage(db, case, snapshot_id, snapshot_date, indexed) -> dict:
    visible = {r.id: r for r in visible_research_records(
        db, _cutoff(case, snapshot_date), snapshot_id,
    )}
    if set(case.expected_ids) - visible.keys():
        raise ValueError(f"{case.id} 標註來源在題目截止日不可見")
    covered = []
    for quote in case.quotes:
        record = visible[quote.news_id]
        if not record.language.startswith(case.expected_evidence_language):
            raise ValueError(f"{case.id} 標註語言與來源不一致")
        body = record.body or ""
        if not _contains_quote(body, quote.quote):
            raise ValueError(f"{case.id} 標註未出現在可見正文")
        covered.append([
            p.ordinal for p in indexed[quote.news_id]
            if p.start is not None and _contains_quote(body[p.start:p.end], quote.quote)
        ])
    return {"quote_ordinals": covered, "covered": bool(covered) and all(covered)}


def _validate_questions(questions: list[EmbeddingQuestion]) -> None:
    if len({q.id for q in questions}) != len(questions) or len(
        {q.question.strip().casefold() for q in questions}
    ) != len(questions):
        raise ValueError("題組含重複題目")
    sources: dict[str, set[str]] = defaultdict(set)
    for case in questions:
        ids = set(case.expected_ids)
        if (ids != {quote.news_id for quote in case.quotes}
            or bool(ids) != bool(case.expected_evidence_language)
            or any(not quote.quote.strip() for quote in case.quotes)):
            raise ValueError(f"{case.id} 標註與來源不一致")
        sources[case.split].update(ids)
    if sources["calibration"] & sources["formal"]:
        raise ValueError("校準與正式題引用同一文件")


def _token_counter(model_dir: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return lambda text: len(tokenizer.encode(text, truncation=False, verbose=False))


def prepare_embedding_run(
    store: NewsStore, *, snapshot_id: str, snapshot_date: date, count_tokens,
    questions: list[EmbeddingQuestion],
) -> dict:
    _validate_questions(questions)
    with store.connection() as db:
        plans = {
            strategy: freeze_passages(*_corpus(db, strategy), count_tokens)
            for strategy in STRATEGIES
        }
        indexed = defaultdict(list)
        for passage in plans["body"].passages:
            indexed[passage.id].append(passage)
        cases = [
            q.model_dump(mode="json") | _case_coverage(db, q, snapshot_id, snapshot_date, indexed)
            for q in questions
        ]
    passages = {key: _serialize_plan(plan) for key, plan in plans.items()}
    return {
        "snapshot": snapshot_id, "snapshot_date": snapshot_date.isoformat(),
        "chunk_rules": CHUNK_RULES, "question_hash": _digest(cases), "cases": cases,
        "passages": passages, "passage_hash": _digest(passages),
    }


def _serialize_plan(plan: PassagePlan) -> dict:
    return {
        "digest": plan.digest, "counts": plan.counts, "passages": [
            asdict(passage) | {"text_sha256": _digest(passage.text)} for passage in plan.passages
        ],
    }


def _deserialize_plan(payload: dict) -> PassagePlan:
    passages = []
    for item in payload["passages"]:
        fields = item.copy()
        if fields.pop("text_sha256") != _digest(fields["text"]):
            raise ValueError("凍結段落文字已變更")
        passages.append(_Passage(**fields))
    return PassagePlan(payload["digest"], passages, payload["counts"])


def response_vectors(payload: dict, size: int, dimension: int) -> list[list[float]]:
    rows = sorted(payload["data"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(size)):
        raise ValueError("API 回傳缺漏或重複 index")
    return _validate_vectors([row["embedding"] for row in rows], size, dimension)


def _validate_vectors(vectors, size: int, dimension: int) -> list[list[float]]:
    if len(vectors) != size or any(
        len(vector) != dimension or any(type(value) not in (int, float) for value in vector)
        for vector in vectors
    ):
        raise ValueError("向量筆數、維度或數值型別不符")
    return [unit_vector(vector) for vector in vectors]


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    try:
        return min(15, max(0, float(response.headers["Retry-After"])))
    except (KeyError, ValueError):
        return 2 ** attempt


def _validate_route(model, provider, expected_model, expected_provider) -> None:
    allowed_models = {expected_model, CLOUD_ALIASES.get(expected_model, expected_model)}
    if str(model).casefold() not in allowed_models or str(provider).casefold() != expected_provider:
        raise ValueError("OpenRouter 回傳的模型或提供者與指定路由不符")


class OpenRouterEmbedding:
    def __init__(self, client: httpx.Client, api_key: str, *, model: str, provider: str,
                 dimension: int):
        self.client = client
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.dimension = dimension
        self.query_prefix = QWEN_QUERY if model.startswith("qwen/") else ""
        self.profile_key = f"{model}:{provider}:{dimension}:{_digest(self.query_prefix)}"

    def request(self, texts, *, stage: str):
        start = perf_counter()
        body = {
            "model": self.model, "input": list(texts), "encoding_format": "float",
            "provider": {"only": [self.provider], "allow_fallbacks": False},
        }
        for attempt in range(3):
            response = self.client.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"}, json=body,
            )
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < 2:
                sleep(_retry_delay(response, attempt))
        response.raise_for_status()
        payload = response.json()
        _validate_route(payload.get("model"), payload.get("provider"), self.model, self.provider)
        usage = payload.get("usage", {})
        return {
            "vectors": response_vectors(payload, len(texts), self.dimension),
            "stage": stage, "seconds": perf_counter() - start,
            "model": payload.get("model"), "provider": payload.get("provider"),
            "tokens": usage.get("total_tokens"), "cost": usage.get("cost"),
            "requests": attempt + 1,
        }

    def embed_documents(self, texts):
        return self.request(texts, stage="index")["vectors"]

    def embed_query(self, text):
        return self.request([self.query_prefix + text], stage="query")["vectors"][0]


class BgeM3Embedding:
    def __init__(self, model_dir: Path, *, device: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.dimension = 1024
        self.query_prefix = ""
        self.profile_key = f"BAAI/bge-m3:{model_dir.resolve().name}:cls:1024"
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
        self.model.eval()

    def request(self, texts, *, stage: str):
        start = perf_counter()
        tokens = self.tokenizer(list(texts), padding=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            vectors = self.model(**tokens).last_hidden_state[:, 0].tolist()
        return {
            "vectors": _validate_vectors(vectors, len(texts), self.dimension),
            "stage": stage, "seconds": perf_counter() - start, "model": self.profile_key,
            "provider": self.device, "tokens": int(tokens.attention_mask.sum()),
            "cost": 0, "requests": 1,
        }


class CachedEmbedding:
    def __init__(self, backend, directory: Path, passage_hash: str):
        self.backend = backend
        self.profile_key = f"{backend.profile_key}:{passage_hash}"
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.used_batches: set[Path] = set()
        self._lock = Lock()

    def _batch(self, texts, *, stage: str):
        key = _digest([self.profile_key, stage, list(texts)])
        path = self.directory / f"{stage}-{key}.json.gz"
        with self._lock:
            self.used_batches.add(path)
        if path.is_file():
            row = _read_gzip(path)
            if isinstance(self.backend, OpenRouterEmbedding):
                _validate_route(row["model"], row["provider"], self.backend.model,
                                self.backend.provider)
            row["vectors"] = _validate_vectors(
                row["vectors"], len(texts), self.backend.dimension,
            )
            return row
        row = self.backend.request(texts, stage=stage)
        _write_gzip(path, row)
        return row

    def embed_documents(self, texts):
        # 依字數分批可減少 CPU 用於 padding 的時間，還原後仍等於凍結順序。
        ordered = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        groups = list(batched(ordered, 16, strict=False))
        batches = [tuple(texts[i] for i in group) for group in groups]
        run = partial(self._batch, stage="index")
        workers = 4 if isinstance(self.backend, OpenRouterEmbedding) else 1
        results = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # 只排入一個工作視窗，避免路由出錯後繼續送出其餘付費批次。
            for window in batched(dict.fromkeys(batches), workers, strict=False):
                results.update(zip(window, executor.map(run, window), strict=True))
        vectors: dict[int, list[float]] = {}
        for group, batch in zip(groups, batches, strict=True):
            vectors.update(zip(group, results[batch]["vectors"], strict=True))
        return [vectors[i] for i in range(len(texts))]

    def query(self, text, *, stage="query"):
        return self._batch([self.backend.query_prefix + text], stage=stage)

    def embed_query(self, text):
        return self.query(text)["vectors"][0]


def _load_manifest(run: Path) -> dict:
    frozen = _read_gzip(run / "manifest.json.gz")
    if frozen["passage_hash"] != _digest(frozen["passages"]) or frozen[
        "question_hash"
    ] != _digest(frozen["cases"]):
        raise ValueError("凍結評測指紋不符")
    return frozen


def _prepare(args) -> None:
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    source = run / "source.sqlite3"
    if source.exists():
        raise ValueError("評測副本已存在，請指定新的 run-dir")
    with NamedTemporaryFile(dir=run, suffix=".sqlite3", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        _copy_source(args.db, temporary, args.research_snapshot, args.snapshot_date)
        frozen = prepare_embedding_run(
            NewsStore(temporary), snapshot_id=args.research_snapshot,
            snapshot_date=args.snapshot_date, count_tokens=_token_counter(args.chunk_model_dir),
            questions=[EmbeddingQuestion.model_validate(row) for row in _read_rows(args.questions)],
        )
        _write_gzip(run / "manifest.json.gz", frozen)
        temporary.replace(source)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({
        "passages": {key: len(p["passages"]) for key, p in frozen["passages"].items()},
        "questions": len(frozen["cases"]), "passage_hash": frozen["passage_hash"],
        "uncovered": [q["id"] for q in frozen["cases"] if q["expected_ids"] and not q["covered"]],
        "cross_covered": sum(_cross(q) for q in frozen["cases"] if q["split"] == "formal"),
    }, ensure_ascii=False))


def _api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY") or dotenv_values(".env").get("OPENROUTER_API_KEY")
    if not key or not key.strip():
        raise ValueError("缺少 OPENROUTER_API_KEY")
    return key.strip()


def _index(args) -> None:
    frozen = _load_manifest(args.run_dir)
    directory = args.run_dir / args.model
    directory.mkdir(exist_ok=True)
    with httpx.Client(timeout=60) as client:
        if args.model == BASELINE:
            if args.model_dir is None:
                raise ValueError("BGE-M3 需要本機模型路徑")
            backend = BgeM3Embedding(args.model_dir, device=args.device)
        else:
            model, provider, dimension, _ = CLOUD[args.model]
            backend = OpenRouterEmbedding(
                client, _api_key(), model=model, provider=provider, dimension=dimension,
            )
        _build_index(args.run_dir, directory, frozen, backend)


def _build_index(run: Path, directory: Path, frozen: dict, backend) -> None:
    cache_dir = directory / "batches"
    provider = CachedEmbedding(backend, cache_dir, frozen["passage_hash"])
    with NamedTemporaryFile(dir=directory, suffix=".sqlite3", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        store = NewsStore(temporary)
        uri = (run / "source.sqlite3").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as source, store.connection() as target:
            source.backup(target)
        metadata, queries = _encode_index(directory, frozen, provider, store)
        temporary.replace(directory / "index.sqlite3")
        _write_gzip(directory / "queries.json.gz", queries)
        _write_json(directory / "index.json", metadata)
        print(json.dumps(metadata, ensure_ascii=False), flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def _encode_index(directory, frozen, provider, store) -> tuple[dict, dict]:
    start = perf_counter()
    counts = {}
    for strategy in STRATEGIES:
        plan = _deserialize_plan(frozen["passages"][strategy])
        counts[strategy] = rebuild_vectors(store, provider, strategy=strategy, passage_plan=plan)
        print(f"{directory.name} {strategy}: {counts[strategy]}", flush=True)
    index_seconds = perf_counter() - start
    queries = {case["question"]: provider.embed_query(case["question"]) for case in frozen["cases"]}
    requests = [provider.query(case["question"], stage="latency") for case in frozen["cases"][:5]]
    metadata = {
        "profile": provider.profile_key, "dimension": provider.backend.dimension, "counts": counts,
        "passage_hash": frozen["passage_hash"], "question_hash": frozen["question_hash"],
        "index_seconds": index_seconds, "stages": _usage(provider.used_batches),
        "query_latency": _latency([row["seconds"] for row in requests]),
        "query_sample_cost": _mean_usage(requests, "cost"),
    }
    return metadata, queries


def _usage(paths: set[Path]) -> dict:
    by_stage = defaultdict(list)
    for path in sorted(paths):
        row = _read_gzip(path)
        by_stage[row["stage"]].append({key: row[key] for key in (
            "seconds", "tokens", "cost", "requests", "provider", "model",
        )})
    return {
        stage: {
            "requests": sum(row["requests"] for row in rows),
            "tokens": _actual_total(rows, "tokens"),
            "cost": _actual_total(rows, "cost"),
            "seconds": sum(row["seconds"] for row in rows),
            "models": sorted({str(row["model"]) for row in rows}),
            "providers": sorted({str(row["provider"]) for row in rows}),
        }
        for stage, rows in by_stage.items()
    }


def _actual_total(rows, key):
    return sum(row[key] for row in rows) if all(row[key] is not None for row in rows) else None


def _mean_usage(rows, key):
    total = _actual_total(rows, key)
    return total / len(rows) if total is not None else None


def _latency(seconds: list[float]) -> dict:
    return {
        "n": len(seconds), "p50": median(seconds),
        "p95": sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1],
    }


def _cross(case: dict) -> bool:
    return (
        case["query_language"] == "zh" and case["expected_evidence_language"] == "en"
        and case["covered"]
    )


def _quote_result(label, ordinals, result, articles) -> dict:
    news_id, quote = label["news_id"], label["quote"]
    passage = result.passages.get(news_id)
    candidates = result.citation_candidates.get(news_id, ())
    rank = next((i for i, hit in enumerate(candidates, 1) if hit.ordinal in ordinals), None)
    context = bool(passage and _contains_quote(passage.context, quote))
    if not ordinals:
        reason = "not_chunked"
    elif news_id not in articles:
        reason = "article_outside_top5"
    elif passage and _contains_quote(passage.match, quote):
        reason = "main_passage"
    elif rank is None:
        reason = "passage_outside_candidates"
    else:
        reason = "candidate_not_selected"
    return {
        "news_id": news_id, "ordinals": ordinals, "candidate_rank": rank,
        "context_hit": context, "reason": reason,
    }


def _dense_diagnostic(result, labels) -> dict:
    article_ranks: dict[str, int] = {}
    passage_ranks = {}
    for rank, hit in enumerate(result.dense_hits, 1):
        article_ranks.setdefault(hit.id, len(article_ranks) + 1)
        passage_ranks[hit.id, hit.ordinal] = rank
    return {
        "top_articles": list(article_ranks)[:5],
        "labels": [{
            "news_id": row["news_id"], "article_rank": article_ranks.get(row["news_id"]),
            "passage_ranks": [passage_ranks.get((row["news_id"], i)) for i in row["ordinals"]],
        } for row in labels],
    }


class OfflineQueries:
    def __init__(self, profile_key: str, queries: dict):
        self.profile_key = profile_key
        self.queries = queries

    def embed_query(self, text):
        return self.queries[text]


class OfflineRankings:
    def __init__(self):
        self.body_scores = {}

    def __call__(self, db, allowed, provider, query, *, strategy, min_score, query_vector):
        options = {"strategy": strategy, "query_vector": query_vector}
        if strategy != "body":
            return vector_rank(db, allowed, provider, query, min_score=min_score, **options)
        # 同一題的資格與向量固定，校準各格點共用無門檻的餘弦排名。
        key = (provider.profile_key, query, frozenset(allowed))
        if key not in self.body_scores:
            self.body_scores[key] = vector_rank(
                db, allowed, provider, query, min_score=-math.inf, **options,
            )
        hits = self.body_scores[key]
        return None if hits is None else [hit for hit in hits if hit.score >= min_score]


def _score_case(store, case, snapshot, snapshot_date, provider, available, threshold, ranker=None):
    query = EmbeddingQuestion.model_validate(case)
    upper = _cutoff(query, snapshot_date)
    start = perf_counter()
    result = retrieve(
        store, query.question, now=NOW, research_upper=upper, provider=provider, limit=5,
        research_snapshot_id=snapshot, research_only=True, exact_sec_filing=True,
        select_citation_evidence=True,
        tuning=EvidenceTuning(
            vector_min_score=threshold, selection_min_score=threshold,
            candidate_min_score=threshold, include_dense_hits=threshold == -1.0,
            vector_ranker=ranker,
        ),
    )
    elapsed = perf_counter() - start
    if result.mode != "hybrid" or result.citation_candidates is None:
        raise RuntimeError(f"{query.id} 的正文或摘要向量索引不可用")
    articles = [hit.id for hit in result.hits]
    evidence_ids = set(articles) | result.passages.keys() | result.citation_candidates.keys()
    cutoff = _utc(upper)
    quotes = [_quote_result(label, ordinals, result, articles) for label, ordinals in zip(
        case["quotes"], case["quote_ordinals"], strict=True,
    )]
    return {
        "id": query.id, "split": query.split, "cross": _cross(case),
        "hit": bool(quotes) and all(row["reason"] == "main_passage" for row in quotes),
        "recall": (len(set(articles) & set(query.expected_ids)) / len(query.expected_ids)
                   if query.expected_ids else None),
        "future": sum(available[key] >= cutoff for key in evidence_ids),
        "evidence": bool(articles), "quotes": quotes, "seconds": elapsed, "cutoff": cutoff,
        "expected_evidence_language": query.expected_evidence_language,
        "articles": [{"id": key, "available_at": available[key]} for key in articles],
        "selected": {key: {"start": p.start, "end": p.end} for key, p in result.passages.items()},
        "candidates": {
            key: [asdict(hit) for hit in rows] for key, rows in result.citation_candidates.items()
        },
        "dense": _dense_diagnostic(result, quotes) if result.dense_hits is not None else None,
    }


def _metrics(rows: list[dict]) -> dict:
    positive = [row for row in rows if row["recall"] is not None]
    negative = [row for row in rows if row["recall"] is None]
    cross = [row for row in positive if row["cross"]]
    return {
        "cross_hits": sum(row["hit"] for row in cross), "cross_total": len(cross),
        "recall": mean(row["recall"] for row in positive) if positive else 0.0,
        "positive_total": len(positive),
        "future_hits": sum(row["future"] for row in rows),
        "negative_hits": sum(row["evidence"] for row in negative),
        "negative_total": len(negative),
    }


def calibrate(evaluate) -> dict:
    grid = {}
    for threshold in THRESHOLDS:
        rows = [row for row in evaluate(threshold) if row["split"] == "calibration"]
        grid[threshold] = _metrics(rows)
    eligible = [
        (stats["cross_hits"], stats["recall"], -stats["negative_hits"], threshold)
        for threshold, stats in grid.items()
        if stats["positive_total"] and stats["negative_hits"] <= 1 and not stats["future_hits"]
    ]
    return {"threshold": max(eligible)[-1] if eligible else None, "grid": grid}


def passes_gate(candidate: dict, baseline: dict) -> bool:
    return (
        candidate["cross_total"] == baseline["cross_total"] > 0
        and candidate["cross_hits"] > baseline["cross_hits"]
        and candidate["recall"] >= baseline["recall"]
        and candidate["future_hits"] == baseline["future_hits"] == 0
    )


def _scorer(directory: Path, frozen: dict):
    metadata = _read_json(directory / "index.json")
    for key in ("passage_hash", "question_hash"):
        if metadata[key] != frozen[key]:
            raise ValueError(f"{directory.name} 評測指紋不符")
    if directory.name in CLOUD:
        model, provider, dimension, _ = CLOUD[directory.name]
        if metadata["dimension"] != dimension:
            raise ValueError(f"{directory.name} 評測維度不符")
        for stage in ("index", "query", "latency"):
            usage = metadata["stages"][stage]
            if len(usage["providers"]) != 1 or not usage["models"]:
                raise ValueError(f"{directory.name} 缺少單一供應商路由")
            for alias in usage["models"]:
                _validate_route(alias, usage["providers"][0], model, provider)
    store = NewsStore(directory / "index.sqlite3")
    queries = _read_gzip(directory / "queries.json.gz")
    provider = OfflineQueries(metadata["profile"], queries)
    with store.connection() as db:
        available = dict(db.execute(
            "SELECT news_id, available_at FROM research_documents WHERE snapshot_id = ?",
            (frozen["snapshot"],),
        ))
    snapshot_date = date.fromisoformat(frozen["snapshot_date"])
    ranker = OfflineRankings()

    def run(threshold, split):
        return [
            _score_case(store, case, frozen["snapshot"], snapshot_date, provider,
                        available, threshold, ranker)
            for case in frozen["cases"] if case["split"] == split
        ]

    return metadata, run


def _paired(candidate, baseline) -> dict:
    new = {row["id"]: row for row in candidate if row["cross"]}
    old = {row["id"]: row for row in baseline if row["cross"]}
    if new.keys() != old.keys():
        raise ValueError("跨語言題組不一致")
    new_hits = {key for key, row in new.items() if row["hit"]}
    old_hits = {key for key, row in old.items() if row["hit"]}
    added = new_hits - old_hits
    return {
        "added": sorted(added),
        "lost": sorted(old_hits - new_hits),
        "added_documents": sorted({
            point["news_id"] for key in added for point in new[key]["quotes"]
        }),
    }


def _shared_calibration_quotes(run: Path, frozen: dict) -> dict:
    calibration_ids = {
        key for case in frozen["cases"] if case["split"] == "calibration"
        for key in case["expected_ids"]
    }
    with NewsStore(run / "source.sqlite3").connection() as db:
        bodies = dict(db.execute(
            """SELECT news_id, json_extract(payload, '$.record.body')
                 FROM research_documents WHERE snapshot_id = ?
                   AND news_id IN (SELECT value FROM json_each(?))""",
            (frozen["snapshot"], json.dumps(sorted(calibration_ids))),
        ))
    overlap = {}
    for case in frozen["cases"]:
        if case["split"] != "formal":
            continue
        duplicates = sorted({
            key for key, text in bodies.items() if text and any(
                _contains_quote(text, label["quote"]) for label in case["quotes"]
            )
        })
        if duplicates:
            overlap[case["id"]] = duplicates
    return overlap


def _formal_report(metadata, score, threshold, shared_quotes) -> dict:
    diagnostic = score(-1.0, "formal")
    formal = score(threshold, "formal") if threshold is not None else []
    return {
        "threshold": threshold, "index": metadata, "formal": formal,
        "metrics": _metrics(formal), "diagnostic": diagnostic,
        "diagnostic_metrics": _metrics(diagnostic),
        "without_shared_quotes": _metrics([q for q in formal if q["id"] not in shared_quotes]),
        "diagnostic_without_shared_quotes": _metrics([
            q for q in diagnostic if q["id"] not in shared_quotes
        ]),
        "retrieval_latency": _latency([q["seconds"] for q in diagnostic]),
    }


def _recommend(reports: dict) -> str:
    baseline = reports[BASELINE]
    eligible = []
    for model in CLOUD:
        item = reports[model]
        item["passes_gate"] = passes_gate(item["metrics"], baseline["metrics"])
        pair_split = "formal" if item["formal"] and baseline["formal"] else "diagnostic"
        item["paired"] = _paired(item[pair_split], baseline[pair_split])
        item["diagnostic_paired"] = _paired(item["diagnostic"], baseline["diagnostic"])
        if item["passes_gate"] and len(item["paired"]["added_documents"]) > 1:
            eligible.append(model)
    def adoption_order(key):
        metadata = reports[key]["index"]
        cost = metadata["query_sample_cost"]
        return (
            -reports[key]["metrics"]["cross_hits"], cost if cost is not None else math.inf,
            metadata["query_latency"]["p95"],
        )

    return min(eligible, key=adoption_order) if eligible else BASELINE


def evaluate_embedding_run(run: Path, frozen: dict) -> dict:
    models = {model: _scorer(run / model, frozen) for model in (BASELINE, *CLOUD)}
    thresholds = {}
    for model, (_, score) in models.items():
        thresholds[model] = calibrate(partial(score, split="calibration"))
        print(f"{model} calibration: {thresholds[model]['threshold']}", flush=True)
    _write_json(run / "thresholds.json", thresholds)
    shared_quotes = _shared_calibration_quotes(run, frozen)
    reports = {}
    for model, (metadata, score) in models.items():
        reports[model] = _formal_report(metadata, score, thresholds[model]["threshold"],
                                        shared_quotes)
        print(f"{model} formal: {reports[model]['metrics']}", flush=True)
    return {
        "recommended": _recommend(reports), "models": reports, "thresholds": thresholds,
        "formal_quotes_reused_in_calibration_documents": shared_quotes,
        **{key: frozen[key] for key in (
            "snapshot", "snapshot_date", "question_hash", "passage_hash", "chunk_rules",
        )},
    }


def _score(args):
    frozen = _load_manifest(args.run_dir)
    report = evaluate_embedding_run(args.run_dir, frozen)
    _write_json(args.run_dir / "report.json", report)
    print(f"recommended: {report['recommended']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--db", type=Path, required=True)
    prepare.add_argument("--chunk-model-dir", type=Path, required=True)
    prepare.add_argument("--snapshot-date", type=date.fromisoformat, required=True)
    prepare.add_argument("--research-snapshot", required=True)
    prepare.add_argument("--questions", type=Path, required=True)
    index = commands.add_parser("index")
    index.add_argument("--model", choices=(BASELINE, *CLOUD), required=True)
    index.add_argument("--model-dir", type=Path)
    index.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score = commands.add_parser("score")
    for command, function in [(prepare, _prepare), (index, _index), (score, _score)]:
        command.add_argument("--run-dir", type=Path, required=True)
        command.set_defaults(run=function)
    args = parser.parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
