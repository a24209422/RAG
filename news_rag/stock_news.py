import re
import sqlite3
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from news_rag.market_data import read_market_snapshot
from news_rag.models import NewsRecord, StockRef
from news_rag.price_reaction import PriceReaction, calculate_reaction
from news_rag.retrieval import _visible
from news_rag.store import NewsStore


class StockNewsCandidate(BaseModel):
    news_id: str
    title: str
    stock: StockRef
    source_url: str
    published_at: str


class StockNewsDetail(StockNewsCandidate):
    public_at: datetime
    precision: Literal["datetime", "date"]
    summary: str
    evidence: str | None
    reaction: PriceReaction | None


def _candidate(record: NewsRecord, stock: StockRef) -> StockNewsCandidate:
    return StockNewsCandidate(
        news_id=record.id, title=record.title, stock=stock,
        source_url=record.url, published_at=record.published_at,
    )


def _evidence(record: NewsRecord) -> str | None:
    if not record.body:
        return None
    paragraphs = [
        item.strip() for item in re.split(r"\n\s*\n", record.body)
        if item.strip() and not item.lstrip().startswith("#")
    ]
    if not paragraphs:
        return None
    text = f"{record.title} {record.summary}".casefold()
    terms = {text[index:index + 3] for index in range(len(text) - 2)}
    best = max(paragraphs, key=lambda item: sum(term in item.casefold() for term in terms))
    return best[:600]


def _detail(db: sqlite3.Connection, record: NewsRecord, stock: StockRef, upper: datetime):
    snapshot = read_market_snapshot(db, stock.market)
    reaction = calculate_reaction(
        snapshot, stock, public_at=record.visible_at, upper=upper,
    ) if snapshot else None
    raw = record.revision_public_at or record.published_at
    return StockNewsDetail(
        **_candidate(record, stock).model_dump(), public_at=record.visible_at,
        precision="date" if len(raw) == 10 else "datetime",
        summary=record.summary, evidence=_evidence(record), reaction=reaction,
    )


def read_stock_news_reaction(
    store: NewsStore, news_id: str, stock: StockRef, *, upper: datetime,
) -> StockNewsDetail | None:
    with store.connection() as db:
        db.execute("BEGIN")
        record = _visible(db, upper, None).get(news_id)
        if record is None or stock not in record.stocks:
            return None
        return _detail(db, record, stock, upper)
