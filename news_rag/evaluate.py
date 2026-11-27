import argparse
import json
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path

from news_rag.embeddings import EmbeddingProvider, LocalEmbedding
from news_rag.models import NewsRecord
from news_rag.retrieval import TAIPEI, retrieve, same_story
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


def evaluate(store: NewsStore, questions: list[dict], now: datetime,
             provider: EmbeddingProvider | None = None) -> dict:
    reports = {}
    variants = ("baseline", "filtered", "demo") if provider else ("baseline", "filtered")
    for variant in variants:
        rows, details = [], []
        for question in questions:
            cutoff = date.fromisoformat(question["as_of"]) if question.get("as_of") else None
            result = retrieve(store, question["question"], topic=question.get("topic"),
                              as_of=cutoff, variant=variant, provider=provider, now=now)
            if variant == "demo" and result.mode != "hybrid":
                raise ValueError("向量索引缺失或過期，請重建後再執行評估")
            rows.append((question["relevant_ids"], result.hits, cutoff))
            details.append({"id": question["id"], "hits": [hit.id for hit in result.hits]})
        reports[variant] = {"metrics": metrics(rows), "questions": details}
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="評估固定語料的新聞檢索")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    data = args.questions.read_bytes()
    questions = [json.loads(line) for line in data.splitlines() if line.strip()]
    store = NewsStore(args.db)
    provider = LocalEmbedding(args.model_dir) if args.model_dir else None
    now = datetime.combine(args.snapshot_date, time.max, TAIPEI).astimezone(UTC)
    with store.connection() as db:
        payload = [row["record"] for row in db.execute("SELECT record FROM news ORDER BY id")]
    corpus_hash = sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    try:
        result = evaluate(store, questions, now, provider)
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
