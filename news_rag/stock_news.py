import re
import sqlite3
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from news_rag.market_data import read_market_snapshot
from news_rag.models import NewsRecord, StockRef
from news_rag.price_reaction import PriceReaction, calculate_reaction
from news_rag.retrieval import _keyword_rank, _visible
from news_rag.store import NewsStore

_SYMBOL_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*")
_TITLE_FRAGMENT = re.compile(r"[\u3400-\u9fff]{3,}")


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


class StockNewsSearchResult(BaseModel):
    candidates: list[StockNewsCandidate]
    detail: StockNewsDetail | None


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


def _rank_records(db, query: str, records: dict[str, NewsRecord]) -> list[str]:
    fragments = _TITLE_FRAGMENT.findall(query)
    eligible = {
        key: item for key, item in records.items()
        if all(part in " ".join((item.title, item.summary, *item.aliases)) for part in fragments)
    }
    return _keyword_rank(db, query, eligible)


def _matching_records(db, records: dict[str, NewsRecord], query: str):
    tokens = {token.upper() for token in _SYMBOL_TOKEN.findall(query)}
    exact = [item for item in records.values() if item.title.casefold() == query.casefold()]
    if exact:
        return [(item, item.stocks) for item in exact]
    candidates = [
        (item, [stock for stock in item.stocks if stock.symbol in tokens])
        for item in records.values()
    ]
    by_code = [(item, stocks) for item, stocks in candidates if stocks]
    if by_code:
        matched = {stock.symbol for _, stocks in by_code for stock in stocks}
        remaining = _SYMBOL_TOKEN.sub(
            lambda token: " " if token[0].upper() in matched else token[0], query,
        ).strip(" ，、,:;/")
        if remaining:
            eligible = {item.id: item for item, _ in by_code}
            ranked = _rank_records(db, remaining, eligible)
            positions = {key: index for index, key in enumerate(ranked)}
            return sorted(
                (pair for pair in by_code if pair[0].id in positions),
                key=lambda pair: positions[pair[0].id],
            )
        return sorted(by_code, key=lambda entry: entry[0].visible_at, reverse=True)
    return [(records[key], records[key].stocks) for key in _rank_records(db, query, records)]


def search_stock_news(store: NewsStore, query: str, *, upper: datetime) -> StockNewsSearchResult:
    with store.connection() as db:
        db.execute("BEGIN")
        records = {key: item for key, item in _visible(db, upper, None).items() if item.stocks}
        pairs = [(item, stock) for item, stocks in _matching_records(db, records, query)
                 for stock in stocks]
        detail = _detail(db, *pairs[0], upper) if len(pairs) == 1 else None
        return StockNewsSearchResult(
            candidates=[_candidate(item, stock) for item, stock in pairs], detail=detail,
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
