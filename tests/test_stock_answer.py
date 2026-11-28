from datetime import UTC, datetime

import pytest
from test_news_import import record, write_batch

from news_rag.import_news import import_jsonl
from news_rag.retrieval import retrieve
from news_rag.store import NewsStore

NOW = datetime(2026, 11, 28, 12, tzinfo=UTC)


@pytest.fixture
def stock_store(tmp_path):
    store = NewsStore(tmp_path / "stock.sqlite3")
    records = [
        record(id="resign", title="NVIDIA 8-K：黃仁勳離任", aliases=["NVIDIA", "輝達"],
               summary="黃仁勳辭職，財務長代理執行長。", event_stage="離任",
               stocks=[dict(market="US", symbol="NVDA")],
               published_at="2026-11-12T08:52:00-05:00"),
        record(id="return", url="https://example.org/return", title="NVIDIA 8-K：黃仁勳復職",
               aliases=["NVIDIA", "輝達"], summary="董事會恢復黃仁勳職務。", event_stage="復職",
               stocks=[dict(market="US", symbol="NVDA")]),
        record(id="tw-q2", url="https://example.org/tw-q2", title="台積電公布 2026 年第二季財報",
               summary="合併營收增加。", aliases=["台積電", "TSMC"], published_at="2026-07-16",
               stocks=[dict(market="TW", symbol="2330")]),
        record(id="tw-q3", url="https://example.org/tw-q3", title="台積電公布 2026 年第三季財報",
               summary="合併營收增加。", aliases=["台積電", "TSMC"], published_at="2026-10-15",
               stocks=[dict(market="TW", symbol="2330")]),
    ]
    import_jsonl(store, write_batch(tmp_path / "stock.jsonl", *records))
    return store


@pytest.mark.parametrize(("question", "expected"), [
    ("黃仁勳離職的新聞會怎麼影響股票？", True),
    ("NVDA 下跌多少？", True),
    ("How did Nvidia shares react after Jensen Huang resigned?", True),
    ("黃仁勳離職後，輝達漲了還是跌了？", True),
    ("黃仁勳復職後NVDA怎麼走？", True),
    ("黃仁勳何時離任、何時復職？", False),
    ("誰代理 NVIDIA CEO？", False),
    ("NVIDIA 股票代號是什麼？", False),
])
def test_routes_price_questions(question, expected):
    from news_rag.stock_answer import is_stock_reaction_question

    assert is_stock_reaction_question(question) is expected


@pytest.mark.parametrize(("question", "status", "ids"), [
    ("黃仁勳離職的新聞會怎麼影響股票？", "resolved", {"resign"}),
    ("黃仁勳辭職後 NVDA 股價怎麼走？", "resolved", {"resign"}),
    ("NVIDIA CEO 離任後，NVDA 股價怎麼走？", "resolved", {"resign"}),
    ("黃仁勳回任後輝達股價怎麼走？", "resolved", {"return"}),
    ("How did Nvidia shares react after Jensen Huang resigned?", "resolved", {"resign"}),
    ("台積電 2026 年第二季財報後股價怎麼走？", "resolved", {"tw-q2"}),
    ("台積電公布2026Q2財報後股價怎麼走？", "resolved", {"tw-q2"}),
    ("台積電第二季財報後第 1、5 個交易日的股價漲跌幅？", "resolved", {"tw-q2"}),
    ("台積電財報公布後股價怎麼走？", "ambiguous", {"tw-q2", "tw-q3"}),
    ("台積電 2025 年第二季財報後股價怎麼走？", "insufficient", set()),
    ("聯發科第二季財報後股價怎麼走？", "insufficient", set()),
    ("NVIDIA 收購火星公司後股價怎麼走？", "insufficient", set()),
    ("黃仁勳離職後 AMD 股價怎麼走？", "insufficient", set()),
    ("NVIDIA 股價怎麼走？", "ambiguous", {"resign", "return"}),
    ("NVDA 股價怎麼走？", "ambiguous", {"resign", "return"}),
])
def test_event_selection_requires_grounded_clues(stock_store, question, status, ids):
    from news_rag.stock_answer import build_stock_context, rank_stock_events

    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    context = build_stock_context(stock_store, question, ranked, upper=NOW)
    assert context.status == status
    assert {row.news_id for row in context.candidates} == ids
    assert (context.detail.news_id if context.detail else None) == (
        next(iter(ids)) if status == "resolved" else None
    )


def test_stock_filter_applies_before_ranking_and_deduplication(tmp_path):
    store = NewsStore(tmp_path / "news.sqlite3")
    stock = record(id="z-stock", url="https://example.org/stock", title="輝達公告",
                   stocks=[dict(market="US", symbol="NVDA")], syndication_key="same")
    copy = dict(stock, id="a-copy", url="https://example.org/copy", stocks=[])
    import_jsonl(store, write_batch(tmp_path / "news.jsonl", copy, stock))

    assert retrieve(store, "輝達", now=NOW, limit=1).hits[0].id == "a-copy"
    assert retrieve(store, "輝達", now=NOW, limit=1, stock_only=True).hits[0].id == "z-stock"


def test_monthly_reports_do_not_displace_quarterly_candidates(stock_store, tmp_path):
    from news_rag.stock_answer import build_stock_context, rank_stock_events

    monthly = [record(id=f"monthly-{month}", url=f"https://example.org/monthly-{month}",
                      title=f"台積電 {month} 月營收", aliases=["台積電", "TSMC"],
                      stocks=[dict(market="TW", symbol="2330")]) for month in range(1, 7)]
    import_jsonl(stock_store, write_batch(tmp_path / "monthly.jsonl", *monthly))
    question = "台積電財報公布後股價怎麼走？"
    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    context = build_stock_context(stock_store, question, ranked, upper=NOW)
    assert context.status == "ambiguous"
    assert {row.news_id for row in context.candidates} == {"tw-q2", "tw-q3"}


def test_ticker_narrows_multi_stock_announcement(stock_store, tmp_path):
    from news_rag.stock_answer import build_stock_context, rank_stock_events

    item = record(id="investment", url="https://example.org/investment",
                  title="NVDA 與 AMD 共同投資",
                  stocks=[dict(market="US", symbol="NVDA"), dict(market="US", symbol="AMD")])
    import_jsonl(stock_store, write_batch(tmp_path / "multi.jsonl", item))
    question = "NVDA 投資後股價怎麼走？"
    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    context = build_stock_context(stock_store, question, ranked, upper=NOW)
    assert [row.stock.symbol for row in context.candidates] == ["NVDA"]

    wrong_tag = dict(item, id="only-amd", stocks=[dict(market="US", symbol="AMD")],
                     revision_public_at="2026-11-26")
    import_jsonl(stock_store, write_batch(tmp_path / "revision.jsonl", wrong_tag))
    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    assert build_stock_context(stock_store, question, ranked, upper=NOW).status == "insufficient"


def test_fiscal_year_refers_to_the_event_not_the_filing_year(stock_store, tmp_path):
    from news_rag.stock_answer import build_stock_context, rank_stock_events

    item = record(id="fy2027", url="https://example.org/filing", published_at="2026-08-26",
                  title="NVIDIA 申報 2027 會計年度第二季財報",
                  stocks=[dict(market="US", symbol="NVDA")])
    import_jsonl(stock_store, write_batch(tmp_path / "filing.jsonl", item))
    question = "NVIDIA 2026 會計年度第二季財報後股價怎麼走？"
    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    assert build_stock_context(stock_store, question, ranked, upper=NOW).status == "insufficient"


def test_price_search_accepts_previously_valid_iso_week_publication(stock_store, tmp_path):
    from news_rag.stock_answer import build_stock_context, rank_stock_events

    item = record(id="week", url="https://example.org/week", published_at="2026-W46T08:52:41-05:00",
                  title="NVIDIA 公布現金股利", stocks=[dict(market="US", symbol="NVDA")])
    import_jsonl(stock_store, write_batch(tmp_path / "week.jsonl", item))
    question = "NVIDIA 2026-11-09 公布股利後股價怎麼走？"
    ranked = rank_stock_events(
        stock_store, question, topic=None, as_of=None, provider=None, now=NOW,
    )
    assert build_stock_context(stock_store, question, ranked, upper=NOW).detail.news_id == "week"
