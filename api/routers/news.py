from datetime import date

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.deps import Generator, Now, Provider, Settings, Store
from news_rag.answer import NewsAnswer
from news_rag.ask import InvalidAskError, answer_question
from news_rag.models import Topic
from news_rag.stock_answer import StockSelection

router = APIRouter(prefix="/news", tags=["news"])


class NewsAsk(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    topic: Topic | None = None
    as_of: date | None = None
    stock_selection: StockSelection | None = None
    analog_anchor_event_id: str | None = Field(default=None, min_length=1, max_length=250)


@router.post("/ask")
def ask(
    request: NewsAsk,
    config: Settings,
    store: Store,
    provider: Provider,
    generator: Generator,
    observed_at: Now,
) -> NewsAnswer:
    try:
        return answer_question(
            store, request.question, now=observed_at, topic=request.topic, as_of=request.as_of,
            stock_selection=request.stock_selection,
            analog_anchor_event_id=request.analog_anchor_event_id,
            provider=provider, generator=generator, backtest_report=config.backtest_report,
            citation_evidence=config.citation_evidence, exact_sec_filing=config.exact_sec_filing,
        )
    except InvalidAskError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
