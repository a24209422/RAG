"""以公開資料準備本專案的第一份固定行情快照。"""

import argparse
import json
import re
import shutil
import subprocess
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

output = Path(".cache/stock-news")
start, end = date(2026, 5, 25), date(2026, 11, 27)
tw = "https://www.twse.com.tw/rwd/zh"
nyse = "https://www.nyse.com/trade/hours-calendars"
tw_calendar = "https://www.twse.com.tw/zh/trading/holiday.html"


def get(url):
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if executable is None:
        raise OSError("請先安裝 curl 以下載首批行情")
    raw = subprocess.check_output(
        [
            executable,
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "2",
            "--max-time",
            "20",
            "--user-agent",
            "Mozilla/5.0",
            url,
        ]
    )
    return json.loads(raw)


def roc(value):
    year, month, day = map(int, re.findall(r"\d+", value)[:3])
    return date(year + 1911, month, day)


def session(day, zone, close):
    return dict(trading_day=str(day), close_at=datetime.combine(day, close, zone).isoformat())


def bar(symbol, day, price, source):
    return dict(
        symbol=symbol, trading_day=str(day), price=str(price).replace(",", ""), source_url=source
    )


def run_tw():
    zone = ZoneInfo("Asia/Taipei")
    closes = []
    sessions = []
    for month in range(start.month, end.month + 1):
        for symbol in ("TAIEX", "2330", "2317"):
            code = "FMTQIK" if symbol == "TAIEX" else "STOCK_DAY"
            query = {"date": f"2026{month:02}01", "response": "json"}
            if symbol != "TAIEX":
                query["stockNo"] = symbol
            url = f"{tw}/afterTrading/{code}?{urlencode(query)}"
            result = get(url)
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
    action_url = f"{tw}/exRight/TWT49U?startDate=20260525&endDate=20261127&response=json"
    action_data = get(action_url)
    actions = []
    for values in action_data["data"]:
        day, symbol = roc(values[0]), values[1]
        if symbol in ("2330", "2317"):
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
            "action_start": str(start),
            "action_end": str(end),
            "action_url": action_url,
        }
        for symbol in ("TAIEX", "2330", "2317")
    ]
    return dict(
        market="TW",
        batch_id="tw-2026-11-27",
        cutoff=str(end),
        calendar_start=str(start),
        calendar_end=str(end),
        calendar_url=tw_calendar,
        sessions=sessions,
        closes=closes,
        series=series,
        actions=actions,
    )


def run_us():
    zone = ZoneInfo("America/New_York")
    closes = []
    sessions = []
    series = []
    actions = []
    for symbol in ("SPY", "NVDA", "AMD"):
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
        result = get(url)["chart"]["result"][0]
        dates = [datetime.fromtimestamp(stamp, zone).date() for stamp in result["timestamp"]]
        history = f"https://finance.yahoo.com/quote/{symbol}/history/"
        values = result["indicators"]["quote"][0]["close"]
        for day, price in zip(dates, values, strict=True):
            if start <= day <= end:
                if symbol == "SPY":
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
    assert {row["trading_day"] for row in sessions} == expected
    return dict(
        market="US",
        batch_id="us-2026-11-27",
        cutoff=str(end),
        calendar_start=str(start),
        calendar_end=str(end),
        calendar_url=nyse,
        sessions=sessions,
        closes=closes,
        series=series,
        actions=actions,
    )


def main():
    parser = argparse.ArgumentParser(description="準備 2026-11-27 台美股首批日行情")
    parser.add_argument("market", choices=["TW", "US"])
    parser.add_argument("--output", type=Path, default=output)
    args = parser.parse_args()
    result = {"TW": run_tw, "US": run_us}[args.market]()
    zone = ZoneInfo("Asia/Taipei" if args.market == "TW" else "America/New_York")
    regular_close = time(13, 30) if args.market == "TW" else time(16)
    calendar_end = date(2026, 12, 4)
    for day in (end + timedelta(days=n) for n in range(1, (calendar_end - end).days + 1)):
        if day.weekday() < 5:
            result["sessions"].append(session(day, zone, regular_close))
    result["calendar_end"] = str(calendar_end)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.market.lower()}-2026-11-27.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
