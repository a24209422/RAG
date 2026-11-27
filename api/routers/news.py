import logging
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from api.news_settings import NewsSettings
from news_rag.answer import ChatGenerator, NewsAnswer, build_answer
from news_rag.embeddings import LocalEmbedding
from news_rag.models import Topic
from news_rag.retrieval import retrieve
from news_rag.store import NewsStore

router = APIRouter(prefix="/news", tags=["news"])
logger = logging.getLogger(__name__)


class NewsAsk(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    topic: Topic | None = None
    as_of: date | None = None


def now() -> datetime:
    return datetime.now(UTC)


@lru_cache(maxsize=1)
def _embedding(path: Path) -> LocalEmbedding:
    return LocalEmbedding(path)


def _generator(settings: NewsSettings) -> ChatGenerator | None:
    if settings.chat_url and settings.chat_model:
        key = settings.chat_api_key.get_secret_value() if settings.chat_api_key else None
        return ChatGenerator(str(settings.chat_url), settings.chat_model, key)
    return None


@router.post("/ask")
def ask(request: NewsAsk) -> NewsAnswer:
    config = NewsSettings()
    provider = None
    if config.embed_model_dir is not None:
        try:
            provider = _embedding(config.embed_model_dir.resolve(strict=True))
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            logger.info("本機向量模型不可用：%s", type(exc).__name__)
    result = retrieve(NewsStore(config.db_path), request.question, topic=request.topic,
                      as_of=request.as_of, provider=provider, now=now())
    return build_answer(request.question, result, _generator(config))
