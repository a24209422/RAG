import logging
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.news_settings import NewsSettings
from news_rag.ai_event_analogs import find_event_analogs, parse_analog_query
from news_rag.answer import ChatGenerator, NewsAnswer, build_answer, build_stock_answer
from news_rag.backtest_ai_events import BacktestReport
from news_rag.embeddings import LocalEmbedding, ModelFamily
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

router = APIRouter(prefix="/news", tags=["news"])
logger = logging.getLogger(__name__)


class NewsAsk(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    topic: Topic | None = None
    as_of: date | None = None
    stock_selection: StockSelection | None = None
    analog_anchor_event_id: str | None = Field(default=None, min_length=1, max_length=250)


def now() -> datetime:
    return datetime.now(UTC)


@lru_cache(maxsize=1)
def _embedding(path: Path, family: ModelFamily) -> LocalEmbedding:
    return LocalEmbedding(path, family=family)


def _generator(settings: NewsSettings) -> ChatGenerator | None:
    if settings.chat_url and settings.chat_model:
        key = settings.chat_api_key.get_secret_value() if settings.chat_api_key else None
        return ChatGenerator(str(settings.chat_url), settings.chat_model, key)
    return None


def _backtest(path: Path | None) -> BacktestReport | None:
    if path is None:
        return None
    try:
        return BacktestReport.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        logger.info("回測報告不可用：%s", type(exc).__name__)
        return None


@router.post("/ask")
def ask(request: NewsAsk) -> NewsAnswer:
    config = NewsSettings()
    provider = None
    if config.embed_model_dir is not None:
        try:
            provider = _embedding(config.embed_model_dir.resolve(strict=True),
                                  config.embed_model_family)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            logger.info("本機向量模型不可用：%s", type(exc).__name__)
    store = NewsStore(config.db_path, create=False)
    observed_at = now()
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
    return build_answer(request.question, result, _generator(config),
                        label_citation_evidence=config.citation_evidence)
