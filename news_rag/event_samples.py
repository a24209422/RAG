from collections import defaultdict
from datetime import UTC, date, datetime
from decimal import Decimal
from statistics import pstdev
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime

from news_rag.market_data import MARKET_ZONES, MarketSnapshot, read_market_snapshot
from news_rag.models import Market, StockRef, publication_instant
from news_rag.price_reaction import PriceReaction, ReactionPrices, ReactionWindow
from news_rag.research_corpus import (
    EventStockLink,
    EventType,
    Relation,
    ResearchDocument,
    ResearchRow,
    read_research_news,
)
from news_rag.store import NewsStore


class ForecastWindow(ReactionWindow):
    label_available_at: AwareDatetime | None = None
    excess_return: Decimal | None = None
    outperformed: bool | None = None


class TimedFeature(ResearchRow):
    value: float
    available_at: AwareDatetime


class EventSample(ResearchRow):
    event_id: str
    news_id: str
    stock: StockRef
    security_id: str
    event_type: EventType
    relation: Relation
    publisher: str
    evidence_url: str
    news_url: str
    public_at: AwareDatetime
    decision_at: AwareDatetime | None
    history_windows: PriceReaction | None
    forecast_entry_session: date | None
    forecast_windows: list[ForecastWindow]
    market_batch_id: str | None
    features: dict[str, TimedFeature]


def _forecast(prices, stock, decision_at, upper):
    index = prices.next_index(decision_at) if decision_at is not None else len(prices.sessions)
    entry = prices.sessions[index].trading_day if index < len(prices.sessions) else None
    windows = []
    for count in (1, 5):
        window = prices.window(stock, entry, index + count, count, upper)
        values = window.model_dump()
        stock_return, benchmark_return = window.stock.return_ratio, window.benchmark.return_ratio
        if stock_return is not None and benchmark_return is not None:
            excess = stock_return - benchmark_return
            values.update(
                label_available_at=prices.instants[index + count],
                excess_return=excess, outperformed=excess > 0,
            )
        windows.append(ForecastWindow(**values))
    return entry, windows


def sample_windows(
    snapshot: MarketSnapshot, stock: StockRef, *, public_at: datetime,
    decision_at: datetime | None, upper: datetime,
) -> tuple[PriceReaction, date | None, list[ForecastWindow]]:
    prices = ReactionPrices(snapshot)
    entry, windows = _forecast(prices, stock, decision_at, upper)
    return prices.reaction(stock, public_at=public_at, upper=upper), entry, windows


def _price_features(prices: ReactionPrices, symbol: str, decision: datetime):
    index = prices.next_index(decision) - 1
    features = {}
    for count in (5, 20):
        if index < count:
            continue
        base, end = prices.sessions[index - count], prices.sessions[index]
        if end.trading_day > prices.snapshot.cutoff:
            continue
        leg = prices.leg(symbol, base.trading_day, end.trading_day)
        if leg.return_ratio is not None:
            features[f"return_{count}"] = TimedFeature(
                value=float(leg.return_ratio), available_at=end.close_at,
            )
    if "return_20" in features:
        sessions = prices.sessions[index - 20:index + 1]
        ratios = [prices.leg(symbol, previous.trading_day, current.trading_day).return_ratio
                  for previous, current in zip(sessions, sessions[1:], strict=False)]
        if all(value is not None for value in ratios):
            features["volatility_20"] = TimedFeature(
                value=pstdev(float(value) for value in ratios), available_at=prices.instants[index],
            )
    return features


def _sample(doc: ResearchDocument, link: EventStockLink, prices: ReactionPrices | None, upper):
    decision = None
    if (doc.available_at is not None and (doc.availability_evidence or doc.ingested_at)
        and link.verified_at is not None
        and doc.record.claim_status == "confirmed"):
        decision = max(doc.available_at, link.verified_at)
    public_at = doc.record.visible_at
    if prices is not None:
        history = prices.reaction(link.stock, public_at=public_at, upper=upper)
        entry, forecast = _forecast(prices, link.stock, decision, upper)
    else:
        history, entry, forecast = None, None, []
    features = _price_features(prices, link.stock.symbol, decision) if prices and decision else {}
    return EventSample(
        event_id=link.event_id, news_id=link.news_id, stock=link.stock,
        security_id=link.security_id or f"{link.stock.market}:{link.stock.symbol}",
        event_type=doc.event_type, relation=link.relation, publisher=doc.record.publisher,
        evidence_url=link.evidence_url, news_url=doc.record.url, public_at=public_at,
        decision_at=decision, history_windows=history, forecast_entry_session=entry,
        forecast_windows=forecast, market_batch_id=prices.snapshot.batch_id if prices else None,
        features=features,
    )


def build_event_samples(
    store: NewsStore, *, corpus_id: str, market_batch_ids: dict[Market, str],
    upper: datetime | None = None, news_ids: set[str] | None = None,
    relation: Relation | None = None, market_filter: Market | None = None,
    stock_filter: StockRef | None = None,
    include_features: bool = True,
) -> list[EventSample]:
    upper = upper or datetime.max.replace(tzinfo=UTC)
    corpus = read_research_news(store, corpus_id, upper=upper, include_history=True)
    documents = {doc.record.id: doc for doc in corpus.documents}
    with store.connection() as db:
        snapshots = {
            market: read_market_snapshot(db, market, batch_id)
            for market, batch_id in market_batch_ids.items()
        }
    if any(snapshot is None for snapshot in snapshots.values()):
        raise ValueError("指定的市場行情批次不存在")
    prices = {market: ReactionPrices(batch) for market, batch in snapshots.items() if batch}
    selected: dict[tuple[str, Market, str], EventSample] = {}
    links = list(corpus.links)
    known = {(link.news_id, link.stock) for link in links}
    for doc in corpus.documents:
        if doc.record.claim_status != "confirmed":
            continue
        links.extend(EventStockLink(
            event_id=doc.record.event_id, news_id=doc.record.id, stock=stock,
            relation="direct", verified_at=doc.record.visible_at, evidence_url=doc.record.url,
        ) for stock in doc.record.stocks if (doc.record.id, stock) not in known)
    for link in links:
        if link.relation == "theme" or (news_ids is not None and link.news_id not in news_ids):
            continue
        if relation is not None and link.relation != relation:
            continue
        if market_filter is not None and link.stock.market != market_filter:
            continue
        if stock_filter is not None and link.stock != stock_filter:
            continue
        doc = documents[link.news_id]
        market = link.stock.market
        public_day = publication_instant(
            doc.record.published_at, ZoneInfo(doc.record.source_timezone),
        ).astimezone(MARKET_ZONES[market]).date()
        if not link.applies_on(public_day):
            continue
        sample = _sample(doc, link, prices.get(market), upper)
        key = (link.event_id, market, sample.security_id)
        previous = selected.get(key)
        if previous is None or _sample_order(sample) < _sample_order(previous):
            selected[key] = sample
    samples = [selected[key] for key in sorted(selected)]
    return _with_prior_analogs(samples) if include_features else samples


def _sample_order(sample: EventSample):
    return sample.decision_at or datetime.max.replace(tzinfo=UTC), sample.public_at, sample.news_id


def _with_prior_analogs(samples: list[EventSample]) -> list[EventSample]:
    labels = sorted(
        (window.label_available_at, index, window.sessions, float(window.excess_return))
        for index, row in enumerate(samples) if row.decision_at is not None
        for window in row.forecast_windows
        if window.label_available_at is not None and window.excess_return is not None
    )
    totals = defaultdict(lambda: [0.0, 0])
    events = defaultdict(lambda: [0.0, 0])
    cursor = 0
    results = list(samples)
    for index in sorted(range(len(samples)), key=lambda key: _sample_order(samples[key])):
        row = samples[index]
        if row.decision_at is None:
            break
        while cursor < len(labels) and labels[cursor][0] < row.decision_at:
            _, previous_index, sessions, value = labels[cursor]
            previous = samples[previous_index]
            group = previous.stock.market, previous.event_type, previous.relation, sessions
            for bucket in (totals[group], events[group, previous.event_id]):
                bucket[0] += value
                bucket[1] += 1
            cursor += 1
        features = dict(row.features)
        for sessions in (1, 5):
            group = row.stock.market, row.event_type, row.relation, sessions
            total, count = totals[group]
            own_total, own_count = events[group, row.event_id]
            if count > own_count:
                features[f"analog_excess_{sessions}"] = TimedFeature(
                    value=(total - own_total) / (count - own_count), available_at=row.decision_at,
                )
        results[index] = row.model_copy(update={"features": features})
    return results
