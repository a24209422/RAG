import logging
from datetime import date, datetime
from pathlib import Path

from news_rag.ai_event_analogs import find_event_analogs, parse_analog_query
from news_rag.answer import ChatGenerator, NewsAnswer, build_answer, build_stock_answer
from news_rag.backtest_ai_events import BacktestReport
from news_rag.embeddings import EmbeddingProvider
from news_rag.models import Topic
from news_rag.retrieval import retrieve, visibility_upper
from news_rag.stock_answer import (
    StockSelection,
    build_stock_context,
    is_stock_reaction_question,
    rank_stock_events,
    stock_question_as_of,
)
from news_rag.store import NewsStore

logger = logging.getLogger(__name__)


class InvalidAskError(ValueError):
    """問題與附帶參數的組合不合分流規則。"""


def _backtest(path: Path | None) -> BacktestReport | None:
    if path is None:
        return None
    try:
        return BacktestReport.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        # 回測報告只用來標示預測可信度，缺檔時照樣回答，只是不給預測。
        logger.info("回測報告不可用：%s", type(exc).__name__)
        return None


def answer_question(
    store: NewsStore,
    question: str,
    *,
    now: datetime,
    topic: Topic | None = None,
    as_of: date | None = None,
    stock_selection: StockSelection | None = None,
    analog_anchor_event_id: str | None = None,
    provider: EmbeddingProvider | None = None,
    generator: ChatGenerator | None = None,
    backtest_report: Path | None = None,
    citation_evidence: bool = False,
    exact_sec_filing: bool = False,
) -> NewsAnswer:
    analog =parse_analog_query(question) if stock_selection is None else None
    stock_question = is_stock_reaction_question(question)
    cutoff = as_of
    if analog is not None or stock_question:
        try:
            cutoff = stock_question_as_of(question, as_of)
        except ValueError as exc:
            raise InvalidAskError("截至日期無效") from exc
    if analog is not None:
        analog = analog.model_copy(update={"anchor_event_id": analog_anchor_event_id})
        result = retrieve(store, question, topic=topic, as_of=cutoff,
                          provider=provider, now=now)
        answer = build_answer(question, result)
        answer.analog_context = find_event_analogs(
            store, analog, upper=visibility_upper(cutoff, now), provider=provider,
            backtest=_backtest(backtest_report) if analog.forecast else None,
        )
        return answer
    if analog_anchor_event_id is not None:
        raise InvalidAskError("只有歷史類例或預測問題可以指定錨定事件")
    if stock_question:
        ranked = rank_stock_events(store, question, topic=topic, as_of=cutoff,
                                   provider=provider, now=now)
        context = build_stock_context(store, question, ranked,
                                      upper=visibility_upper(cutoff, now),
                                      selection=stock_selection)
        return build_stock_answer(question, ranked, context)
    if stock_selection is not None:
        raise InvalidAskError("只有股價問題可以選擇新聞事件")
    result = retrieve(store, question, topic=topic, as_of=as_of, provider=provider, now=now,
                      select_citation_evidence=citation_evidence,
                      exact_sec_filing=exact_sec_filing)
    return build_answer(question, result, generator, label_citation_evidence=citation_evidence)
