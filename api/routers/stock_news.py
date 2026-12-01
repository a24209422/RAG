from datetime import date

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from api.news_settings import NewsSettings
from api.routers.news import now
from news_rag.models import StockRef
from news_rag.retrieval import visibility_upper
from news_rag.stock_news import (
    StockNewsDetail,
    StockNewsSearchResult,
    read_stock_news_reaction,
    search_stock_news,
)
from news_rag.store import NewsStore

router = APIRouter(prefix="/stock-news", tags=["stock-news"])


class StockQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    as_of: date | None = None


class StockSearch(StockQuery):
    query: str = Field(min_length=1, max_length=500)


class StockSelection(StockQuery):
    news_id: str = Field(min_length=1)
    stock: StockRef


@router.post("/search")
def search(request: StockSearch) -> StockNewsSearchResult:
    return search_stock_news(
        NewsStore(NewsSettings().db_path, create=False), request.query,
        upper=visibility_upper(request.as_of, now()),
    )


@router.post("/reaction")
def reaction(request: StockSelection) -> StockNewsDetail:
    result = read_stock_news_reaction(
        NewsStore(NewsSettings().db_path, create=False), request.news_id, request.stock,
        upper=visibility_upper(request.as_of, now()),
    )
    if result is None:
        raise HTTPException(status_code=404, detail="找不到當時可查詢的新聞與股票")
    return result
