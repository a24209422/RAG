from bisect import bisect_right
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


class ReactionPrices:
    def __init__(self, snapshot: MarketSnapshot):
        self.snapshot = snapshot
        self.sessions = snapshot.sessions
        self.instants = [row.close_at for row in self.sessions]
        self.prices = {(row.symbol, row.trading_day): row for row in snapshot.closes}
        self.benchmark = StockRef(market=snapshot.market, symbol=BENCHMARKS[snapshot.market])

    def next_index(self, instant: datetime) -> int:
        return bisect_right(self.instants, instant)

    def leg(self, symbol: str, base: date, target: date) -> ReturnLeg:
        return _leg(self.snapshot, self.prices, symbol, base, target)

    def window(
        self, stock: StockRef, base: date | None, index: int,
        count: Literal[1, 5], upper: datetime,
    ) -> ReactionWindow:
        target = self.sessions[index] if base is not None and index < len(self.sessions) else None
        if target is None or base is None:
            stock_leg = benchmark_leg = ReturnLeg(status="missing_calendar")
        elif target.close_at >= upper or target.trading_day > self.snapshot.cutoff:
            stock_leg = benchmark_leg = ReturnLeg(status="pending")
        else:
            stock_leg = self.leg(stock.symbol, base, target.trading_day)
            benchmark_leg = self.leg(self.benchmark.symbol, base, target.trading_day)
        return ReactionWindow(
            sessions=count, trading_day=target.trading_day if target else None,
            stock=stock_leg, benchmark=benchmark_leg,
        )

    def reaction(self, stock: StockRef, *, public_at: datetime, upper: datetime) -> PriceReaction:
        local_day = public_at.astimezone(MARKET_ZONES[stock.market]).date()
        index = self.next_index(public_at)
        base = None
        if index and local_day <= self.snapshot.calendar_end:
            base = self.sessions[index - 1].trading_day
        return PriceReaction(stock=stock, benchmark=self.benchmark, base_day=base, windows=[
            self.window(stock, base, index, 1, upper),
            self.window(stock, base, index + 4, 5, upper),
        ])


def calculate_reaction(
    snapshot: MarketSnapshot, stock: StockRef, *, public_at: datetime, upper: datetime,
) -> PriceReaction:
    return ReactionPrices(snapshot).reaction(stock, public_at=public_at, upper=upper)
