import json
from datetime import UTC, date, datetime, timedelta

import pytest

from news_rag.store import NewsStore


def market_payload():
    first = datetime(2026, 11, 16, 21, tzinfo=UTC)
    return {
        "market": "US", "batch_id": "us-1", "cutoff": "2026-11-23",
        "calendar_start": "2026-11-16", "calendar_end": "2026-11-23",
        "calendar_url": "https://example.org/calendar",
        "sessions": [
            {"trading_day": day.date().isoformat(), "close_at": day.isoformat()}
            for delta in [0, 1, 2, 3, 4, 7] if (day := first + timedelta(days=delta))
        ],
        "series": [
            {"symbol": symbol, "adjustments": [], "action_start": "2026-11-16",
             "action_end": "2026-11-23", "action_url": "https://example.org/actions"}
            for symbol in ["NVDA", "SPY"]
        ],
        "closes": [
            {"symbol": symbol, "trading_day": (first + timedelta(days=delta)).date().isoformat(),
             "price": price, "source_url": "https://example.org/prices"}
            for symbol in ["NVDA", "SPY"]
            for delta, price in [(0, 100), (1, 95), (7, 105)]
        ],
    }


def test_market_batch_retry_and_atomic_replacement(tmp_path):
    from news_rag.import_market import import_market_batch
    from news_rag.market_data import read_market_snapshot

    store = NewsStore(tmp_path / "test.sqlite3")
    path = tmp_path / "bars.json"
    payload = market_payload()
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert import_market_batch(store, path) == "inserted"
    assert import_market_batch(store, path) == "unchanged"
    payload["closes"][0]["price"] = 400
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        import_market_batch(store, path)
    payload.update(batch_id="us-2", replaces="us-1")
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert import_market_batch(store, path) == "inserted"
    with store.connection() as db:
        current = read_market_snapshot(db, "US")
        assert current.batch_id == "us-2"
        assert current.closes[0].trading_day == date(2026, 11, 16)
        assert current.closes[0].price == 400


@pytest.mark.parametrize("price", [0, -1, "Infinity"])
def test_market_batch_rejects_invalid_prices(price):
    from news_rag.market_data import MarketBatch

    payload = market_payload()
    payload["closes"][0]["price"] = price
    with pytest.raises(ValueError):
        MarketBatch.model_validate(payload)
