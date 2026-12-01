from datetime import UTC, datetime

import pytest

from news_rag.ask import InvalidAskError, answer_question
from news_rag.models import StockRef
from news_rag.stock_answer import StockSelection
from news_rag.store import NewsStore

NOW = datetime(2026, 11, 27, tzinfo=UTC)
STOCK_QUESTION = "黃仁勳離職對 NVIDIA 股價有什麼影響？"
SELECTION = StockSelection(news_id="x", stock=StockRef(market="US", symbol="NVDA"))


@pytest.fixture
def store(tmp_path):
    store = NewsStore(tmp_path / "news.sqlite3")
    with store.connection():
        pass
    return store


def test_general_question_has_no_stock_or_analog_context(store):
    answer = answer_question(store, "黃仁勳何時離任？", now=NOW)
    assert answer.stock_context is None
    assert answer.analog_context is None


def test_stock_question_gets_stock_context(store):
    assert answer_question(store, STOCK_QUESTION, now=NOW).stock_context is not None


def test_analog_question_gets_analog_context(store):
    answer = answer_question(store, "AI 晶片出口限制消息出來後，接下來五天可能怎麼走？", now=NOW)
    assert answer.analog_context is not None


def test_anchor_event_requires_analog_question(store):
    with pytest.raises(InvalidAskError, match="錨定事件"):
        answer_question(store, "黃仁勳何時離任？", analog_anchor_event_id="e1", now=NOW)


def test_stock_selection_requires_stock_question(store):
    with pytest.raises(InvalidAskError, match="股價問題"):
        answer_question(store, "黃仁勳何時離任？", stock_selection=SELECTION, now=NOW)


def test_invalid_inline_cutoff_is_rejected(store):
    with pytest.raises(InvalidAskError, match="截至日期"):
        answer_question(store, "截至 2026-02-30，" + STOCK_QUESTION, now=NOW)
