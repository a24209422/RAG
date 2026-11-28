from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from news_rag.market_data import MarketBatch
from news_rag.models import StockRef


def sample_market(*, cutoff=8, hours=(21,) * 8, actions=(), unavailable=()):
    days = [date(2025, 1, 2) + timedelta(days=offset) for offset in (0, 1, 4, 5, 6, 7, 8, 11)]
    source = "https://example.com/prices"
    return MarketBatch(
        market="US", batch_id="test", cutoff=days[cutoff - 1], calendar_start=days[0],
        calendar_end=days[-1], calendar_url=source,
        sessions=[{"trading_day": day, "close_at": datetime(
            day.year, day.month, day.day, hour, tzinfo=UTC,
        )} for day, hour in zip(days, hours, strict=True)],
        series=[{"symbol": symbol, "adjustments": [], "action_start": days[0],
                 "action_end": days[-1], "action_url": source} for symbol in ("NVDA", "SPY")],
        closes=[
            {"symbol": symbol, "trading_day": day, "price": value if symbol == "NVDA" else 100,
             "source_url": source}
            for index, (day, value) in enumerate(zip(days[:cutoff], (100, 110, 108, 112, 114, 110,
                                                                   115, 117), strict=False))
            for symbol in ("NVDA", "SPY") if (symbol, index) not in unavailable
        ],
        actions=[
            {"symbol": "NVDA", "trading_day": days[index], "kind": kind, "source_url": source}
            for index, kind in actions
        ],
    )


@pytest.mark.parametrize(("options", "status"), [
    ({}, "available"), ({"cutoff": 2}, "pending"),
    ({"actions": [(2, "split")]}, "unverified_adjustment"),
    ({"actions": [(2, "dividend")]}, "unverified_adjustment"),
    ({"unavailable": [("NVDA", 2)]}, "missing_close"),
])
def test_forecast_starts_after_decision_and_retains_fixed_target(options, status):
    from news_rag.event_samples import sample_windows

    snapshot = sample_market(hours=(18,) + (21,) * 7, **options)
    instant = datetime(2025, 1, 2, 18, tzinfo=UTC)
    history, entry, windows = sample_windows(
        snapshot, StockRef(market="US", symbol="NVDA"), public_at=instant, decision_at=instant,
        upper=datetime(2025, 1, 14, tzinfo=UTC),
    )
    assert history.windows[0].stock.return_ratio == Decimal("0.10")
    assert entry == date(2025, 1, 3)
    assert windows[0].trading_day == date(2025, 1, 6)
    assert windows[0].stock.status == status
    if status == "available":
        assert float(windows[0].excess_return) == pytest.approx(-2 / 110)
        assert windows[0].outperformed is False
