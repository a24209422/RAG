import argparse
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from news_rag.embeddings import (
    EmbeddingProvider,
    IndexStrategy,
    LocalEmbedding,
    add_model_family_argument,
)
from news_rag.models import NewsRecord
from news_rag.retrieval import TAIPEI, PassageEvidence, Variant, retrieve, same_story
from news_rag.store import NewsStore


def _duplicates(hits: list[NewsRecord]) -> int:
    return sum(any(same_story(hit, prior) for prior in hits[:index])
               for index, hit in enumerate(hits))


def _after_cutoff(hits: list[NewsRecord], cutoff: date | None) -> int:
    return sum(hit.visible_at.astimezone(TAIPEI).date() > cutoff for hit in hits) if cutoff else 0


def metrics(rows: list[tuple[list[str], list[NewsRecord], date | None]]) -> dict:
    recalls = [len(set(expected) & {hit.id for hit in hits}) / len(set(expected))
               for expected, hits, _ in rows if expected]
    return {
        "recall_at_5": sum(recalls) / len(recalls) if recalls else None,
        "duplicate_hits": sum(_duplicates(hits) for _, hits, _ in rows),
        "after_cutoff_hits": sum(_after_cutoff(hits, cutoff) for _, hits, cutoff in rows),
        "empty_correct": sum(not hits for expected, hits, _ in rows if not expected),
        "empty_questions": sum(not expected for expected, _, _ in rows),
    }


def _passage_hit(labels: list[dict], passages: dict[str, PassageEvidence]) -> bool:
    for label in labels:
        item = passages.get(label["id"])
        quote = " ".join(label["quote"].split())
        if item is not None and quote and quote in " ".join(item.match.split()):
            return True
    return False


def _evaluate_variant(
    store: NewsStore, questions: list[dict], now: datetime, variant: Variant,
    provider: EmbeddingProvider | None, strategy: IndexStrategy = "body",
    *, compare_body: bool = False,
) -> dict:
    rows, details, evidence = [], [], []
    for question in questions:
        cutoff = date.fromisoformat(question["as_of"]) if question.get("as_of") else None
        result = retrieve(store, question["question"], topic=question.get("topic"),
                          as_of=cutoff, variant=variant, provider=provider, now=now,
                          strategy=strategy)
        if variant == "demo" and result.mode != "hybrid":
            raise ValueError(f"{strategy} 向量索引缺失或過期，請重建後再執行評估")
        rows.append((question["relevant_ids"], result.hits, cutoff))
        detail = {"id": question["id"], "hits": [hit.id for hit in result.hits]}
        labels = question.get("relevant_passages")
        if compare_body and labels:
            hit = _passage_hit(labels, result.passages)
            evidence.append(hit)
            detail["passage_hit"] = hit
        details.append(detail)
    scores = metrics(rows)
    if compare_body:
        scores["evidence_hit_at_5"] = sum(evidence) / len(evidence) if evidence else None
    return {"metrics": scores, "questions": details}


@contextmanager
def _snapshot_store(store: NewsStore) -> Iterator[NewsStore]:
    # 評估期間可能有匯入或索引重建，語料雜湊與每組題目的結果都須來自同一快照。
    with TemporaryDirectory() as directory:
        copy = Path(directory) / "evaluation.sqlite3"
        with store.connection() as source, closing(sqlite3.connect(copy)) as destination:
            source.backup(destination)
        yield NewsStore(copy)


def _evaluate_snapshot(
    store: NewsStore, questions: list[dict], now: datetime,
    provider: EmbeddingProvider | None = None, *, compare_body: bool = False,
) -> dict:
    if compare_body and provider is None:
        raise ValueError("比較摘要與正文需要 --model-dir")
    reports = {
        "baseline": _evaluate_variant(store, questions, now, "baseline", None),
        "filtered": _evaluate_variant(store, questions, now, "filtered", None),
    }
    if compare_body:
        reports["summary"] = _evaluate_variant(
            store, questions, now, "demo", provider, "summary", compare_body=True,
        )
        reports["body"] = _evaluate_variant(
            store, questions, now, "demo", provider, "body", compare_body=True,
        )
        reports["demo"] = reports["body"]
    elif provider is not None:
        reports["demo"] = _evaluate_variant(store, questions, now, "demo", provider)
    return reports


def evaluate(
    store: NewsStore, questions: list[dict], now: datetime,
    provider: EmbeddingProvider | None = None, *, compare_body: bool = False,
) -> dict:
    with _snapshot_store(store) as snapshot:
        return _evaluate_snapshot(snapshot, questions, now, provider, compare_body=compare_body)


def _corpus_hash(store: NewsStore) -> str:
    with store.connection() as db:
        payload = [row["record"] for row in db.execute("SELECT record FROM news ORDER BY id")]
    return sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="評估固定語料的新聞檢索")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--compare-body", action="store_true")
    add_model_family_argument(parser)
    args = parser.parse_args()
    data = args.questions.read_bytes()
    questions = [json.loads(line) for line in data.splitlines() if line.strip()]
    store = NewsStore(args.db)
    provider = (LocalEmbedding(args.model_dir, family=args.model_family)
                if args.model_dir else None)
    now = datetime.combine(args.snapshot_date, time.max, TAIPEI).astimezone(UTC)
    try:
        with _snapshot_store(store) as snapshot:
            corpus_hash = _corpus_hash(snapshot)
            result = _evaluate_snapshot(
                snapshot, questions, now, provider, compare_body=args.compare_body,
            )
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({
        "corpus_digest": corpus_hash, "questions_digest": sha256(data).hexdigest(),
        "model_profile": provider.profile_key if provider else None,
        "snapshot_date": args.snapshot_date.isoformat(),
        "strategies": result,
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
