import argparse
import json
import sqlite3
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from news_rag.models import NewsRecord
from news_rag.store import NewsStore


@dataclass(frozen=True)
class ImportResult:
    inserted: int
    unchanged: int
    backfilled: int = 0


ImportAction = Literal["inserted", "unchanged", "backfilled"]


def _read_batch(path: Path) -> list[tuple[int, NewsRecord]]:
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    records.append((number, NewsRecord.model_validate_json(line)))
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}：{exc}") from exc
    return records


def _update_existing(
    db: sqlite3.Connection, record: NewsRecord, existing: NewsRecord,
) -> ImportAction:
    backfill = {"body", "stocks"}
    if record.model_dump(exclude=backfill) != existing.model_dump(exclude=backfill):
        raise ValueError(f"既有版本 {record.id} 的內容不同")
    updates = {}
    for name in backfill:
        previous, incoming = getattr(existing, name), getattr(record, name)
        if previous and incoming and previous != incoming:
            raise ValueError(f"既有版本 {record.id} 的內容不同")
        if incoming and not previous:
            updates[name] = incoming
    if not updates:
        return "unchanged"
    merged = existing.model_copy(update=updates)
    db.execute("UPDATE news SET record = ? WHERE id = ?", (merged.model_dump_json(), record.id))
    return "backfilled"


def _insert(db: sqlite3.Connection, record: NewsRecord) -> ImportAction:
    payload = record.model_dump_json(exclude={"body"} if record.body is None else None)
    existing = db.execute("SELECT record FROM news WHERE id = ?", (record.id,)).fetchone()
    if existing is not None:
        previous = NewsRecord.model_validate_json(existing["record"])
        return _update_existing(db, record, previous)
    db.execute(
        "INSERT INTO news VALUES (?, ?, ?, ?)",
        (record.id, record.url, record.visible_at.isoformat(timespec="microseconds"), payload),
    )
    db.executemany(
        "INSERT INTO news_topics VALUES (?, ?)",
        [(record.id, topic) for topic in record.topics],
    )
    db.execute(
        "INSERT INTO news_fts VALUES (?, ?, ?, ?)",
        (record.id, record.title, record.summary, " ".join(record.aliases)),
    )
    return "inserted"


def import_jsonl(store: NewsStore, path: Path) -> ImportResult:
    records = _read_batch(path)
    counts: Counter[ImportAction] = Counter()
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        for number, record in records:
            try:
                counts[_insert(db, record)] += 1
            except (ValueError, sqlite3.IntegrityError) as exc:
                raise ValueError(f"{path}:{number}：{exc}") from exc
    return ImportResult(counts["inserted"], counts["unchanged"], counts["backfilled"])


def main() -> int:
    parser = argparse.ArgumentParser(description="匯入 AI 新聞語料")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        result = import_jsonl(NewsStore(args.db), args.path)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(exc, file=sys.stderr)
        return 2
    output = asdict(result)
    if not result.backfilled:
        del output["backfilled"]
    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
