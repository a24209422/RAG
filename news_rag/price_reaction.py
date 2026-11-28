from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from news_rag.market_data import BENCHMARKS, MARKET_ZONES, DailyClose, MarketSnapshot
from news_rag.models import StockRef

ReturnStatus = Literal[
    "available", "pending", "missing_calendar", "missing_close", "unverified_adjustment",
]


class ReturnLeg(BaseModel):
    status: ReturnStatus
    base_price: Decimal | None = None
    close_price: Decimal | None = None
    return_ratio: Decimal | None = None
    base_source_url: str | None = None
    close_source_url: str | None = None


class ReactionWindow(BaseModel):
    sessions: Literal[1, 5]
    trading_day: date | None
    stock: ReturnLeg
    benchmark: ReturnLeg


class PriceReaction(BaseModel):
    stock: StockRef
    benchmark: StockRef
    base_day: date | None
    windows: list[ReactionWindow]


def _close_return(snapshot: MarketSnapshot, base: DailyClose, close: DailyClose) -> ReturnLeg:
    series = next(row for row in snapshot.series if row.symbol == base.symbol)
    actions = [
        row.kind for row in snapshot.actions
        if row.symbol == base.symbol and base.trading_day < row.trading_day <= close.trading_day
    ]
    if base.symbol != "TAIEX" and (
        series.action_start is None or series.action_end is None
        or series.action_start > base.trading_day or series.action_end < close.trading_day
        or not set(actions).issubset(series.adjustments)
    ):
        return ReturnLeg(status="unverified_adjustment")
    return ReturnLeg(
        status="available", base_price=base.price, close_price=close.price,
        return_ratio=close.price / base.price - 1,
        base_source_url=base.source_url, close_source_url=close.source_url,
    )


def _leg(snapshot, prices, symbol: str, base: date, target: date) -> ReturnLeg:
    first, last = prices.get((symbol, base)), prices.get((symbol, target))
    if first is None or last is None:
        return ReturnLeg(status="missing_close")
    return _close_return(snapshot, first, last)


def calculate_reaction(
    snapshot: MarketSnapshot, stock: StockRef, *, public_at: datetime, upper: datetime,
) -> PriceReaction:
    benchmark = StockRef(market=stock.market, symbol=BENCHMARKS[stock.market])
    local_day = public_at.astimezone(MARKET_ZONES[stock.market]).date()
    sessions = snapshot.sessions
    previous = [row for row in sessions if row.close_at <= public_at]
    future = [row for row in sessions if row.close_at > public_at]
    base = previous[-1].trading_day if previous and local_day <= snapshot.calendar_end else None
    prices = {(row.symbol, row.trading_day): row for row in snapshot.closes}
    windows = []
    for count in (1, 5):
        target = future[count - 1] if len(future) >= count and base else None
        if target is None:
            stock_leg = benchmark_leg = ReturnLeg(status="missing_calendar")
        elif target.close_at >= upper:
            stock_leg = benchmark_leg = ReturnLeg(status="pending")
        else:
            stock_leg = _leg(snapshot, prices, stock.symbol, base, target.trading_day)
            benchmark_leg = _leg(snapshot, prices, benchmark.symbol, base, target.trading_day)
        windows.append(ReactionWindow(
            sessions=count, trading_day=target.trading_day if target else None,
            stock=stock_leg, benchmark=benchmark_leg,
        ))
    return PriceReaction(stock=stock, benchmark=benchmark, base_day=base, windows=windows)
