from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from test_market_import import market_payload


def test_regular_close_windows_and_cutoff():
    from news_rag.market_data import MarketBatch
    from news_rag.models import StockRef
    from news_rag.price_reaction import calculate_reaction

    snapshot = MarketBatch.model_validate(market_payload())
    stock = StockRef(market="US", symbol="NVDA")
    public_at = datetime(2026, 11, 16, 21, tzinfo=UTC)
    result = calculate_reaction(
        snapshot, stock, public_at=public_at, upper=datetime(2026, 11, 24, tzinfo=UTC),
    )
    assert result.base_day == date(2026, 11, 16)
    assert result.windows[0].stock.return_ratio == Decimal("-0.05")
    assert result.windows[1].benchmark.return_ratio == Decimal("0.05")
    limited = calculate_reaction(
        snapshot, stock, public_at=public_at, upper=datetime(2026, 11, 18, tzinfo=UTC),
    )
    assert limited.windows[1].stock.status == "pending"
    assert limited.windows[1].stock.close_price is None


def test_missing_close_and_unverified_adjustment():
    from news_rag.market_data import MarketBatch
    from news_rag.models import StockRef
    from news_rag.price_reaction import calculate_reaction

    payload = market_payload()
    payload["closes"].pop(1)
    payload["series"][0]["action_end"] = "2026-11-19"
    result = calculate_reaction(
        MarketBatch.model_validate(payload), StockRef(market="US", symbol="NVDA"),
        public_at=datetime(2026, 11, 16, 21, tzinfo=UTC),
        upper=datetime(2026, 11, 24, tzinfo=UTC),
    )
    assert result.windows[0].stock.status == "missing_close"
    assert result.windows[0].benchmark.status == "available"
    assert result.windows[1].stock.status == "unverified_adjustment"


@pytest.mark.parametrize(("published", "base", "next_day"), [
    ("2026-11-27T17:00:00+00:00", "2026-11-25", "2026-11-27"),
    ("2026-11-27T18:00:00+00:00", "2026-11-27", "2026-11-30"),
    ("2026-11-28T19:00:00+00:00", "2026-11-27", "2026-11-30"),
    ("2026-11-26T19:00:00+00:00", "2026-11-25", "2026-11-27"),
])
def test_early_close_and_holiday_use_scheduled_sessions(published, base, next_day):
    from news_rag.market_data import MarketBatch
    from news_rag.models import StockRef
    from news_rag.price_reaction import calculate_reaction

    payload = market_payload()
    payload.update(
        cutoff="2026-11-30", calendar_start="2026-11-25", calendar_end="2026-11-30",
        closes=[],
        sessions=[
            {"trading_day": "2026-11-25", "close_at": "2026-11-25T16:00:00-05:00"},
            {"trading_day": "2026-11-27", "close_at": "2026-11-27T13:00:00-05:00"},
            {"trading_day": "2026-11-30", "close_at": "2026-11-30T16:00:00-05:00"},
        ],
    )
    result = calculate_reaction(
        MarketBatch.model_validate(payload), StockRef(market="US", symbol="NVDA"),
        public_at=datetime.fromisoformat(published), upper=datetime(2026, 12, 1, tzinfo=UTC),
    )
    assert result.base_day == date.fromisoformat(base)
    assert result.windows[0].trading_day == date.fromisoformat(next_day)
    assert result.windows[1].stock.status == "missing_calendar"
