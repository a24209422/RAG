import re
from datetime import date, datetime
from decimal import Decimal
from statistics import median, quantiles
from typing import Literal

from news_rag.backtest_ai_events import BacktestReport
from news_rag.embeddings import EmbeddingProvider
from news_rag.event_forecast import ForecastResult, forecast_event
from news_rag.event_samples import EventSample, build_event_samples
from news_rag.models import Market, StockRef
from news_rag.price_reaction import ReactionWindow
from news_rag.research_corpus import (
    EventType,
    Relation,
    ResearchRow,
    current_corpus_id,
    read_research_news,
)
from news_rag.retrieval import retrieve
from news_rag.store import NewsStore

_EVENT_TERMS: dict[EventType, str] = {
    "model_pricing": r"模型.{0,10}(?:定價|降價|價格)|model.{0,20}pric",
    "compute_procurement": r"算力.{0,10}(?:採購|訂單)|compute.{0,20}procur",
    "export_controls": r"出口.{0,10}(?:管制|限制|禁令)|export.{0,10}(?:control|restrict|ban)",
}
_FUTURE = r"接下來|未來|預測|機率|可能.{0,8}(?:走|漲|跌)|forecast|next.{0,15}days"
_HISTORY = r"過去|歷史|通常|類例|以往|histor|analog|usually"


class AnalogQuery(ResearchRow):
    event_type: EventType
    market: Market | None = None
    stock: StockRef | None = None
    symbol: str | None = None
    relation: Relation | None = None
    anchor_event_id: str | None = None
    text: str = ""
    forecast: bool = False


class AnalogStatistics(ResearchRow):
    market: Market
    sessions: Literal[1, 5]
    events: int
    completed: int
    pending: int
    missing: int
    stock_samples: int
    rising_ratio: float | None
    median_excess: Decimal | None
    excess_iqr: Decimal | None


class AnalogCase(ResearchRow):
    event_id: str
    stock: StockRef
    public_at: datetime
    news_url: str
    evidence_url: str
    base_day: date | None = None
    windows: list[ReactionWindow]


class AnchorCandidate(ResearchRow):
    event_id: str
    title: str
    published_at: str


class AnalogReport(ResearchRow):
    status: Literal["ok", "insufficient", "missing_snapshot", "missing_anchor"]
    snapshot_id: str | None = None
    independent_events: int = 0
    forecast_status: Literal["unvalidated", "needs_event", "unavailable", "available"] | None = None
    forecasts: list[ForecastResult] = []
    statistics: list[AnalogStatistics] = []
    cases: list[AnalogCase] = []
    anchors: list[AnchorCandidate] = []


def parse_analog_query(question: str) -> AnalogQuery | None:
    future = bool(re.search(_FUTURE, question, re.I))
    if not future and not re.search(_HISTORY, question, re.I):
        return None
    event_type = next(
        (kind for kind, pattern in _EVENT_TERMS.items() if re.search(pattern, question, re.I)),
        None,
    )
    if event_type is None:
        return None
    tw = bool(re.search(r"台股|臺股|[台臺]美股|台灣|臺灣|Taiwan", question, re.I))
    us = bool(re.search(r"美股|美國股票|\bUS stocks", question, re.I))
    market = None if tw == us else "TW" if tw else "US"
    supplier = bool(re.search(r"供應鏈|供應商|supplier", question, re.I))
    ticker = re.search(r"(?:NYSE|NASDAQ|TWSE)[:：]\s*([A-Z0-9.-]+)", question, re.I)
    symbol = ticker[1].upper() if ticker else None
    return AnalogQuery(
        event_type=event_type, market=market, relation="supplier" if supplier else None,
        text=question, forecast=future, symbol=symbol,
    )


def _rolling_counts(samples: list[EventSample], market: Market, count: Literal[1, 5]):
    events: dict[str, list[str]] = {}
    returns, excess = [], []
    for row in samples:
        if row.stock.market != market:
            continue
        windows = row.history_windows.windows if row.history_windows else []
        window = next((value for value in windows if value.sessions == count), None)
        states = events.setdefault(row.event_id, [])
        if window is None:
            states.append("missing")
        elif window.stock.return_ratio is not None and window.benchmark.return_ratio is not None:
            states.append("available")
            returns.append(window.stock.return_ratio)
            excess.append(window.stock.return_ratio - window.benchmark.return_ratio)
        else:
            states.append("pending" if window.stock.status == "pending" else "missing")
    completed = sum("available" in values for values in events.values())
    pending = sum("available" not in values and "pending" in values for values in events.values())
    quartiles = quantiles(excess, n=4, method="inclusive") if len(excess) > 1 else None
    return AnalogStatistics(
        market=market, sessions=count, events=len(events), completed=completed, pending=pending,
        missing=len(events) - completed - pending, stock_samples=len(returns),
        rising_ratio=sum(value > 0 for value in returns) / len(returns) if returns else None,
        median_excess=median(excess) if excess else None,
        excess_iqr=quartiles[2] - quartiles[0] if quartiles else None,
    )


def _case(sample: EventSample) -> AnalogCase:
    history = sample.history_windows
    return AnalogCase(
        event_id=sample.event_id, stock=sample.stock, public_at=sample.public_at,
        news_url=sample.news_url, evidence_url=sample.evidence_url,
        base_day=history.base_day if history else None, windows=history.windows if history else [],
    )


def _requested_symbols(query: AnalogQuery, symbols: set[str]) -> set[str]:
    if query.symbol:
        return {query.symbol}
    return {code for code in symbols if re.search(
        r"(?<![A-Za-z0-9.-])" + re.escape(code) + r"(?![A-Za-z0-9.-]|\s*(?:年|[-/][0-9]))",
        query.text, re.I,
    )}


def find_event_analogs(
    store: NewsStore, query: AnalogQuery, *, upper: datetime, limit: int = 20,
    provider: EmbeddingProvider | None = None,
    backtest: BacktestReport | None = None,
    snapshot_id: str | None = None, market_batch_ids: dict[Market, str] | None = None,
) -> AnalogReport:
    if limit < 1:
        raise ValueError("類例上限必須大於零")
    forecast = "unvalidated" if query.forecast else None
    snapshot = snapshot_id or current_corpus_id(store)
    if snapshot is None:
        return AnalogReport(status="missing_snapshot", forecast_status=forecast)
    corpus = read_research_news(store, snapshot, upper=upper, include_history=True)
    observed_at = upper
    if query.anchor_event_id:
        anchor = [doc.record.visible_at for doc in corpus.documents
                  if doc.record.event_id == query.anchor_event_id]
        if not anchor:
            return AnalogReport(
                status="missing_anchor", snapshot_id=snapshot, forecast_status=forecast,
            )
        upper = min(anchor)
    documents = {row.record.id for row in corpus.documents if (
        row.event_type == query.event_type and row.record.event_id != query.anchor_event_id
        and row.visible_at < upper
    )}
    market = query.market or (query.stock.market if query.stock else None)
    available_symbols = {link.stock.symbol for link in corpus.links}
    available_symbols.update(
        stock.symbol for doc in corpus.documents for stock in doc.record.stocks
    )
    symbols = _requested_symbols(query, available_symbols)
    batches = market_batch_ids
    if batches is None:
        with store.connection() as db:
            batches = dict(db.execute("SELECT market, batch_id FROM current_market_batches"))
    forecasts = []
    if backtest is not None and query.forecast:
        forecast = "needs_event"
        if query.anchor_event_id:
            known_samples = build_event_samples(
                store, corpus_id=snapshot, market_batch_ids=batches, upper=observed_at,
            )
            forecasts = [
                forecast_event(row, 5, backtest, corpus_id=snapshot, as_of=observed_at)
                for row in known_samples
                if row.event_id == query.anchor_event_id
                and (query.relation is None or row.relation == query.relation)
                and (market is None or row.stock.market == market)
                and (query.stock is None or row.stock == query.stock)
                and (not symbols or row.stock.symbol in symbols)
            ]
            forecast = "available" if any(
                row.probability_outperform is not None for row in forecasts
            ) else "unavailable"
    samples = build_event_samples(
        store, corpus_id=snapshot, market_batch_ids=batches, upper=upper, news_ids=documents,
        relation=query.relation, market_filter=market, stock_filter=query.stock,
        include_features=False,
    )
    if symbols:
        samples = [row for row in samples if row.stock.symbol in symbols]
    if query.anchor_event_id:
        samples = [row for row in samples if row.public_at < upper]
    ranked = retrieve(
        store, query.text, limit=limit, provider=provider, now=upper, research_upper=upper,
        research_only=True, research_snapshot_id=snapshot,
    ).hits if query.text else []
    ranks = {row.event_id: index for index, row in enumerate(ranked)}
    samples.sort(key=lambda row: (ranks.get(row.event_id, limit), -row.public_at.timestamp(),
                                  row.stock.market, row.stock.symbol))
    markets = (market,) if market else ("TW", "US")
    stats = [_rolling_counts(samples, key, count) for key in markets for count in (1, 5)]
    anchors = {}
    if query.forecast and query.anchor_event_id is None:
        for row in sorted(corpus.documents, key=lambda row: row.visible_at, reverse=True):
            record = row.record
            if row.event_type == query.event_type and record.claim_status == "confirmed":
                anchors.setdefault(record.event_id, AnchorCandidate(
                    event_id=record.event_id, title=record.title, published_at=record.published_at,
                ))
    return AnalogReport(
        status="ok" if any(row.completed >= 3 for row in stats) else "insufficient",
        snapshot_id=snapshot, independent_events=len({row.event_id for row in samples}),
        forecast_status=forecast, forecasts=forecasts, statistics=stats,
        cases=[_case(row) for row in samples[:limit]], anchors=list(anchors.values())[:5],
    )
