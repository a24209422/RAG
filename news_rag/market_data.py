import sqlite3
from datetime import UTC, date
from decimal import Decimal
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from news_rag.models import Market, StockRef, canonical_url

MARKET_ZONES = {"TW": ZoneInfo("Asia/Taipei"), "US": ZoneInfo("America/New_York")}
BENCHMARKS = {"TW": "TAIEX", "US": "SPY"}
ActionKind = Literal["split", "dividend", "spin_off", "other"]


class MarketRow(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionClose(MarketRow):
    trading_day: date
    close_at: AwareDatetime


class DailyClose(MarketRow):
    symbol: str
    trading_day: date
    price: Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]
    source_url: str


class PriceSeries(MarketRow):
    symbol: str
    adjustments: list[ActionKind]
    action_start: date | None
    action_end: date | None
    action_url: str


class CorporateAction(MarketRow):
    symbol: str
    trading_day: date
    kind: ActionKind
    source_url: str


def _unique(keys, label: str) -> None:
    if len(keys) != len(set(keys)):
        raise ValueError(f"{label}有重複資料")


class MarketBatch(MarketRow):
    schema_version: Literal[1] = 1
    market: Market
    batch_id: Annotated[str, Field(min_length=1)]
    replaces: str | None = None
    cutoff: date
    calendar_start: date
    calendar_end: date
    calendar_url: str
    sessions: list[SessionClose]
    series: list[PriceSeries]
    closes: list[DailyClose]
    actions: list[CorporateAction] = Field(default_factory=list)

    def _validate_calendar(self) -> set[date]:
        canonical_url(self.calendar_url)
        if not self.calendar_start <= self.cutoff <= self.calendar_end:
            raise ValueError("行情截止日超出交易日程")
        days = [row.trading_day for row in self.sessions]
        _unique(days, "交易日")
        zone = MARKET_ZONES[self.market]
        for session in self.sessions:
            day = session.close_at.astimezone(zone).date()
            if day != session.trading_day or not self.calendar_start <= day <= self.calendar_end:
                raise ValueError("收盤日期和市場日程不一致")
            session.close_at = session.close_at.astimezone(UTC)
        self.sessions.sort(key=lambda row: row.close_at)
        return set(days)

    def _validate_series(self) -> set[str]:
        symbols = [row.symbol for row in self.series]
        _unique(symbols, "價格序列")
        for row in self.series:
            if StockRef(market=self.market, symbol=row.symbol).symbol != row.symbol:
                raise ValueError("行情代號必須使用大寫")
            canonical_url(row.action_url)
            if (row.action_start is None) != (row.action_end is None) or (
                row.action_start is not None and row.action_end < row.action_start
            ):
                raise ValueError("公司行動核對區間無效")
        return set(symbols)

    @model_validator(mode="after")
    def validate_batch(self):
        days, symbols = self._validate_calendar(), self._validate_series()
        _unique([(row.symbol, row.trading_day) for row in self.closes], "收盤價")
        for row in self.closes:
            canonical_url(row.source_url)
            if (row.symbol not in symbols or row.trading_day not in days
                or row.trading_day > self.cutoff):
                raise ValueError("收盤價超出價格序列或交易日範圍")
        for row in self.actions:
            canonical_url(row.source_url)
            if row.symbol not in symbols:
                raise ValueError("公司行動缺少價格序列")
        return self


MarketSnapshot = MarketBatch


def read_market_snapshot(
    db: sqlite3.Connection, market: Market, batch_id: str | None = None,
) -> MarketSnapshot | None:
    if batch_id is not None:
        row = db.execute(
            "SELECT payload FROM market_batches WHERE market = ? AND batch_id = ?",
            (market, batch_id),
        ).fetchone()
        return MarketBatch.model_validate_json(row[0]) if row else None
    row = db.execute(
        """SELECT b.payload FROM current_market_batches c
           JOIN market_batches b USING (market, batch_id) WHERE c.market = ?""",
        (market,),
    ).fetchone()
    return MarketBatch.model_validate_json(row[0]) if row else None
