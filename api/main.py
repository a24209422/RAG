from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.news_settings import NewsSettings
from api.routers import news, stock_news
from news_rag.store import MissingDatabaseError

app = FastAPI(
    title="AI 新聞追蹤 API",
    version="0.1.0",
    summary="依主題和日期查詢 AI 新聞及引用來源。",
)
app.include_router(news.router)
app.include_router(stock_news.router)

settings = NewsSettings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(MissingDatabaseError)
def missing_database(_request: Request, exc: MissingDatabaseError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
