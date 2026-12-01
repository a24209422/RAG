import logging
from datetime import date
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.deps import Generator, Now, Provider, Settings, Store
from news_rag.ai_event_analogs import find_event_analogs, parse_analog_query
from news_rag.answer import NewsAnswer, build_answer, build_stock_answer
from news_rag.backtest_ai_events import BacktestReport
from news_rag.models import Topic
from news_rag.retrieval import retrieve, visibility_upper
from news_rag.stock_answer import (
    StockSelection,
    build_stock_context,
    is_stock_reaction_question,
    rank_stock_events,
    stock_question_as_of,
)

router = APIRouter(prefix="/news", tags=["news"])
logger = logging.getLogger(__name__)


class NewsAsk(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    topic: Topic | None = None
    as_of: date | None = None
    stock_selection: StockSelection | None = None
    analog_anchor_event_id: str | None = Field(default=None, min_length=1, max_length=250)


def _backtest(path: Path | None) -> BacktestReport | None:
    if path is None:
        return None
    try:
        return BacktestReport.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        logger.info("回測報告不可用：%s", type(exc).__name__)
        return None


@router.post("/ask")
def ask(
    request: NewsAsk,
    config: Settings,
    store: Store,
    provider: Provider,
    generator: Generator,
    observed_at: Now,
) -> NewsAnswer:
    analog = parse_analog_query(request.question) if request.stock_selection is None else None
    stock_question = is_stock_reaction_question(request.question)
    as_of = request.as_of
    if analog is not None or stock_question:
        try:
            as_of = stock_question_as_of(request.question, as_of)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="截至日期無效") from exc
    if analog is not None:
        analog = analog.model_copy(update={"anchor_event_id": request.analog_anchor_event_id})
        result = retrieve(store, request.question, topic=request.topic, as_of=as_of,
                          provider=provider, now=observed_at)
        answer = build_answer(request.question, result)
        answer.analog_context = find_event_analogs(
            store, analog, upper=visibility_upper(as_of, observed_at), provider=provider,
            backtest=_backtest(config.backtest_report) if analog.forecast else None,
        )
        return answer
    if request.analog_anchor_event_id is not None:
        raise HTTPException(status_code=422, detail="只有歷史類例或預測問題可以指定錨定事件")
    if stock_question:
        ranked = rank_stock_events(store, request.question, topic=request.topic, as_of=as_of,
                                   provider=provider, now=observed_at)
        context = build_stock_context(store, request.question, ranked,
                                      upper=visibility_upper(as_of, observed_at),
                                      selection=request.stock_selection)
        return build_stock_answer(request.question, ranked, context)
    if request.stock_selection is not None:
        raise HTTPException(status_code=422, detail="只有股價問題可以選擇新聞事件")
    result = retrieve(store, request.question, topic=request.topic,
                      as_of=request.as_of, provider=provider, now=observed_at,
                      select_citation_evidence=config.citation_evidence,
                      exact_sec_filing=config.exact_sec_filing)
    return build_answer(request.question, result, generator,
                        label_citation_evidence=config.citation_evidence)
