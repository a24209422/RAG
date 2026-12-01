import logging
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends

from api.news_settings import NewsSettings
from news_rag.answer import ChatGenerator
from news_rag.embeddings import EmbeddingProvider, LocalEmbedding, ModelFamily
from news_rag.store import NewsStore

logger = logging.getLogger(__name__)


def get_settings() -> NewsSettings:
    # 每次請求重讀，改 .env 不必重啟 API。
    return NewsSettings()


# 以 Annotated 宣告，endpoint 參數不必在預設值呼叫 Depends（ruff B008）。
Settings = Annotated[NewsSettings, Depends(get_settings)]


def get_store(settings: Settings) -> NewsStore:
    return NewsStore(settings.db_path, create=False)


def get_now() -> datetime:
    return datetime.now(UTC)


@lru_cache(maxsize=1)
def _embedding(path: Path, family: ModelFamily) -> LocalEmbedding:
    return LocalEmbedding(path, family=family)


def get_provider(settings: Settings) -> EmbeddingProvider | None:
    if settings.embed_model_dir is None:
        return None
    try:
        return _embedding(settings.embed_model_dir.resolve(strict=True),
                          settings.embed_model_family)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        # 模型不可用時退回全文搜尋，不讓整個問答失敗。
        logger.info("本機向量模型不可用：%s", type(exc).__name__)
        return None


def get_generator(settings: Settings) -> ChatGenerator | None:
    if settings.chat_url and settings.chat_model:
        key = settings.chat_api_key.get_secret_value() if settings.chat_api_key else None
        return ChatGenerator(str(settings.chat_url), settings.chat_model, key)
    return None


Store = Annotated[NewsStore, Depends(get_store)]
Now = Annotated[datetime, Depends(get_now)]
Provider = Annotated[EmbeddingProvider | None, Depends(get_provider)]
Generator = Annotated[ChatGenerator | None, Depends(get_generator)]
