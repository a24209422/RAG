"""以公開資料準備本專案的第一份固定行情快照。"""

import argparse
import json
import re
import shutil
import subprocess
from datetime import date, datetime, time, timedelta
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from news_rag.market_data import BENCHMARKS, MarketBatch
from news_rag.models import StockRef
from news_rag.research_corpus import digest, json_bytes

output = Path(".cache/stock-news")
start, end = date(2026, 5, 25), date(2026, 11, 27)
tw = "https://www.twse.com.tw/rwd/zh"
nyse = "https://www.nyse.com/trade/hours-calendars"
tw_calendar = "https://www.twse.com.tw/zh/trading/holiday.html"


def get(url, cache: Path | None = None):
    target = cache / f"{digest(url.encode())}.json" if cache else None
    if target and target.is_file():
        return json.loads(target.read_bytes())
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if executable is None:
        raise OSError("請先安裝 curl 以下載首批行情")
    for attempt in range(3):
        try:
            raw = subprocess.check_output([
                executable, "--fail", "--silent", "--show-error", "--location",
                "--max-time", "20", "--user-agent", "Mozilla/5.0", url,
            ])
            data = json.loads(raw)
        except (ValueError, subprocess.CalledProcessError) as exc:
            if attempt == 2:
                raise ValueError(f"無法取得行情 JSON：{url}") from exc
            sleep(2 ** attempt)
        else:
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            return data


def roc(value):
    year, month, day = map(int, re.findall(r"\d+", value)[:3])
    return date(year + 1911, month, day)


def session(day, zone, close):
    return dict(trading_day=str(day), close_at=datetime.combine(day, close, zone).isoformat())


def bar(symbol, day, price, source):
    return dict(
        symbol=symbol, trading_day=str(day), price=str(price).replace(",", ""), source_url=source
    )


def _months(first: date, last: date):
    month = first.replace(day=1)
    while month <= last:
        yield month
        month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)


def run_tw(start=start, end=end, symbols=("TAIEX", "2330", "2317"), *, cache=None, errors=None):
    zone = ZoneInfo("Asia/Taipei")
    closes = []
    sessions = []
    for month in _months(start, end):
        for symbol in symbols:
            code = "FMTQIK" if symbol == "TAIEX" else "STOCK_DAY"
            query = {"date": month.strftime("%Y%m%d"), "response": "json"}
            if symbol != "TAIEX":
                query["stockNo"] = symbol
            url = f"{tw}/afterTrading/{code}?{urlencode(query)}"
            try:
                result = get(url, cache)
            except ValueError as exc:
                if symbol == "TAIEX" or errors is None:
                    raise
                errors.append({"symbol": symbol, "month": str(month), "error": str(exc)})
                continue
            if result.get("stat") != "OK":
                if symbol == "TAIEX":
                    raise ValueError(f"市場基準缺少月份：{month}")
                continue
            fields = result["fields"]
            index = next(
                i
                for i, x in enumerate(fields)
                if x == ("發行量加權股價指數" if symbol == "TAIEX" else "收盤價")
            )
            for values in result["data"]:
                day = roc(values[0])
                if start <= day <= end:
                    if symbol == "TAIEX":
                        sessions.append(session(day, zone, time(13, 30)))
                    if re.fullmatch(r"[\d,]+(?:\.\d+)?", values[index]):
                        closes.append(bar(symbol, day, values[index], url))
    action_url = (
        f"{tw}/exRight/TWT49U?startDate={start:%Y%m%d}&endDate={end:%Y%m%d}&response=json"
    )
    try:
        action_data = get(action_url, cache)
    except ValueError as exc:
        if errors is None:
            raise
        errors.append({"source": action_url, "error": str(exc)})
        action_data = {}
    actions = []
    for values in action_data.get("data", []):
        day, symbol = roc(values[0]), values[1]
        if symbol in symbols:
            actions.append(
                {
                    "symbol": symbol,
                    "trading_day": str(day),
                    "kind": "dividend" if values[6] == "息" else "other",
                    "source_url": action_url,
                }
            )
    series = [
        {
            "symbol": symbol,
            "adjustments": [],
            "action_start": str(start) if action_data.get("stat") == "OK" else None,
            "action_end": str(end) if action_data.get("stat") == "OK" else None,
            "action_url": action_url,
        }
        for symbol in symbols
    ]
    return dict(
        market="TW",
        batch_id=f"tw-{end}",
        cutoff=str(end),
        calendar_start=str(start),
        calendar_end=str(end),
        calendar_url=tw_calendar,
        sessions=sessions,
        closes=closes,
        series=series,
        actions=actions,
    )


def run_us(
    start=start, end=end, symbols=("SPY", "NVDA", "AMD"), calendar=None, *, cache=None, errors=None,
):
    zone = ZoneInfo("America/New_York")
    closes = []
    sessions = []
    series = []
    actions = []
    for symbol in symbols:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?" + urlencode(
            {
                "period1": int(datetime.combine(start, time.min, zone).timestamp()),
                "period2": int(
                    datetime.combine(end + timedelta(days=1), time.min, zone).timestamp()
                ),
                "interval": "1d",
                "events": "div,splits",
                "includeAdjustedClose": "true",
            }
        )
        try:
            result = get(url, cache)["chart"]["result"][0]
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            if symbol == "SPY" or errors is None:
                raise
            errors.append({"symbol": symbol, "source": url, "error": type(exc).__name__})
            series.append(dict(
                symbol=symbol, adjustments=[], action_start=None, action_end=None, action_url=url,
            ))
            continue
        dates = [datetime.fromtimestamp(stamp, zone).date() for stamp in result["timestamp"]]
        history = f"https://finance.yahoo.com/quote/{symbol}/history/"
        values = result["indicators"]["quote"][0]["close"]
        for day, price in zip(dates, values, strict=True):
            if start <= day <= end:
                if calendar is None and symbol == "SPY":
                    sessions.append(
                        session(day, zone, time(13) if day == date(2026, 11, 27) else time(16))
                    )
                if price is not None:
                    closes.append(bar(symbol, day, round(price, 2), history))
        for kind, key in (("dividend", "dividends"), ("split", "splits")):
            for row in result.get("events", {}).get(key, {}).values():
                day = datetime.fromtimestamp(row["date"], zone).date()
                actions.append(
                    dict(symbol=symbol, trading_day=str(day), kind=kind, source_url=history)
                )
        series.append(
            dict(
                symbol=symbol,
                adjustments=["split"],
                action_start=str(start),
                action_end=str(end),
                action_url=history,
            )
        )
    holidays = {
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
    }
    expected = {
        str(start + timedelta(days=n))
        for n in range((end - start).days + 1)
        if (start + timedelta(days=n)).weekday() < 5 and start + timedelta(days=n) not in holidays
    }
    if calendar is None and {row["trading_day"] for row in sessions} != expected:
        raise ValueError("SPY 行情日期與首批 NYSE 正式日程不符")
    return dict(
        market="US",
        batch_id=f"us-{end}",
        cutoff=str(end),
        calendar_start=str(start),
        calendar_end=str(end),
        calendar_url=nyse,
        sessions=calendar["sessions"] if calendar else sessions,
        closes=closes,
        series=series,
        actions=actions,
    )


def main():
    parser = argparse.ArgumentParser(description="準備可回放的台美股日行情")
    parser.add_argument("market", choices=["TW", "US"])
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--start", type=date.fromisoformat, default=start)
    parser.add_argument("--end", type=date.fromisoformat, default=end)
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--calendar", type=Path,
                        help="交易所日程 JSON，含 sessions 與 calendar_end")
    parser.add_argument("--replaces", help="被更正的行情批次 ID")
    parser.add_argument("--cache", type=Path, help="原始行情下載快取")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("開始日期晚於截止日")
    legacy_range = args.start >= start and args.end <= end
    if args.market == "US" and not legacy_range and args.calendar is None:
        parser.error("擴大美股日期時須提供經核對的 NYSE 日程與提前收盤時間")
    defaults = ["2330", "2317"] if args.market == "TW" else ["NVDA", "AMD"]
    symbols = tuple(dict.fromkeys([
        BENCHMARKS[args.market],
        *(StockRef(market=args.market, symbol=code).symbol for code in args.symbols or defaults),
    ]))
    calendar = json.loads(args.calendar.read_bytes()) if args.calendar else None
    cache = args.cache or args.output / "market-downloads"
    errors = []
    if args.market == "TW":
        result = run_tw(args.start, args.end, symbols, cache=cache, errors=errors)
    else:
        result = run_us(args.start, args.end, symbols, calendar, cache=cache, errors=errors)
    if calendar:
        for field in ("sessions", "calendar_end", "calendar_url"):
            result[field] = calendar[field]
    if args.end == end and calendar is None:
        _extend_pilot_calendar(result, args.market)
    if args.replaces:
        result["replaces"] = args.replaces
    if args.symbols or args.calendar or args.start != start or args.end != end or args.replaces:
        result["batch_id"] += "-" + digest(json_bytes(result))[:12]
    batch = MarketBatch.model_validate(result)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{batch.batch_id}.json"
    path.write_bytes(json_bytes(batch.model_dump(mode="json")))
    report = market_coverage(batch)
    if args.symbols:
        path.with_suffix(".coverage.json").write_bytes(json_bytes(report | {"errors": errors}))
    print(path)


def _extend_pilot_calendar(result: dict, market: str) -> None:
    zone = ZoneInfo("Asia/Taipei" if market == "TW" else "America/New_York")
    regular_close = time(13, 30) if market == "TW" else time(16)
    for offset in range(5):
        day = date(2026, 11, 30) + timedelta(days=offset)
        result["sessions"].append(session(day, zone, regular_close))
    result["calendar_end"] = "2026-12-04"


def market_coverage(batch: MarketBatch) -> dict:
    expected = sum(row.trading_day <= batch.cutoff for row in batch.sessions)
    counts = dict.fromkeys((series.symbol for series in batch.series), 0)
    for row in batch.closes:
        counts[row.symbol] += 1
    return {
        "market": batch.market, "batch_id": batch.batch_id, "sessions": expected,
        "symbols": {code: {"closes": covered, "missing": expected - covered}
                    for code, covered in counts.items()},
    }


if __name__ == "__main__":
    main()
