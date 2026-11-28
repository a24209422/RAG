import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Literal

from news_rag.market_data import MarketBatch, read_market_snapshot
from news_rag.store import NewsStore


def import_market_batch(store: NewsStore, path: Path) -> Literal["inserted", "unchanged"]:
    batch = MarketBatch.model_validate_json(path.read_text(encoding="utf-8-sig"))
    payload = batch.model_dump_json()
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT payload FROM market_batches WHERE market = ? AND batch_id = ?",
            (batch.market, batch.batch_id),
        ).fetchone()
        if previous:
            if previous[0] != payload:
                raise ValueError("相同批次 ID 的內容不同")
            return "unchanged"
        current = read_market_snapshot(db, batch.market)
        if current and (batch.cutoff < current.cutoff or (
            batch.cutoff == current.cutoff and batch.replaces != current.batch_id
        )):
            raise ValueError("過期批次或未指定要更正的批次")
        db.execute(
            "INSERT INTO market_batches VALUES (?, ?, ?)", (batch.market, batch.batch_id, payload),
        )
        db.execute(
            """INSERT INTO current_market_batches VALUES (?, ?)
               ON CONFLICT(market) DO UPDATE SET batch_id = excluded.batch_id""",
            (batch.market, batch.batch_id),
        )
    return "inserted"


def main() -> int:
    parser = argparse.ArgumentParser(description="匯入正式交易日與收盤價快照")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = import_market_batch(NewsStore(args.db), args.batch)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps({"status": result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
