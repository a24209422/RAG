import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from news_rag.models import NewsRecord
from news_rag.store import NewsStore


@dataclass(frozen=True)
class ImportResult:
    inserted: int
    unchanged: int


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


def _insert(db: sqlite3.Connection, record: NewsRecord) -> bool:
    payload = record.model_dump_json()
    existing = db.execute("SELECT record FROM news WHERE id = ?", (record.id,)).fetchone()
    if existing is not None:
        if existing["record"] != payload:
            raise ValueError(f"既有版本 {record.id} 的內容不同")
        return False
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
    return True


def import_jsonl(store: NewsStore, path: Path) -> ImportResult:
    records = _read_batch(path)
    inserted = 0
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        for number, record in records:
            try:
                inserted += _insert(db, record)
            except (ValueError, sqlite3.IntegrityError) as exc:
                raise ValueError(f"{path}:{number}：{exc}") from exc
    return ImportResult(inserted, len(records) - inserted)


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
    print(json.dumps(asdict(result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
