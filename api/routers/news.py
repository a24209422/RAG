import io
from datetime import date
from typing import Annotated

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from api.deps import FigureEmbedder, Generator, Now, Ocr, Provider, Settings, Store
from news_rag.answer import NewsAnswer
from news_rag.ask import InvalidAskError, answer_question
from news_rag.figures.figure_answer import FigureAnswer, build_figure_answer
from news_rag.figures.identify import FigureThresholds, identify
from news_rag.figures.kb_store import figure_profile_keys
from news_rag.figures.screenshots import to_rgb
from news_rag.models import Topic
from news_rag.retrieval import visibility_upper
from news_rag.stock_answer import StockSelection

router = APIRouter(prefix="/news", tags=["news"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# 檢查在解碼之前：壓縮率極高的圖檔很小，解開卻能吃光記憶體
MAX_UPLOAD_PIXELS = 40_000_000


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


def _open_upload(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_UPLOAD_PIXELS:
            raise HTTPException(status_code=400, detail="圖片尺寸過大")
        image.load()
    except HTTPException:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="無法讀取這個檔案，請上傳圖片") from exc
    # 手機照片靠 EXIF 標記轉正，透明背景補白底：和校準截圖同一套轉換，門檻才適用
    return to_rgb(ImageOps.exif_transpose(image))


@router.post("/ask-image")
def ask_image(
    image: Annotated[UploadFile, File()],
    question: Annotated[str, Form(min_length=1, max_length=500)],
    config: Settings,
    store: Store,
    embedder: FigureEmbedder,
    ocr: Ocr,
    generator: Generator,
    observed_at: Now,
    topic: Annotated[Topic | None, Form()] = None,
    as_of: Annotated[date | None, Form()] = None,
) -> FigureAnswer:
    if embedder is None:
        raise HTTPException(status_code=503, detail="圖片查詢未設定 OPENROUTER_API_KEY")
    # 多讀一個位元組就能分辨剛好 10 MB 與超過，又不必把整個超大上傳讀進記憶體
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="圖片超過 10 MB")
    screenshot = _open_upload(data)
    thresholds = FigureThresholds(
        photo=config.figure_photo_threshold, chart=config.figure_chart_threshold,
        margin=config.figure_ambiguity_margin, photo_margin=config.figure_photo_margin,
    )
    with store.connection() as db:
        # KB 是別的模型建的，或還沒建：向量不相容，硬比只會得到亂分數
        if embedder.profile_key not in figure_profile_keys(db):
            raise HTTPException(status_code=503, detail="圖片 KB 尚未建立或需要重建")
        try:
            identification = identify(
                db, screenshot, embedder=embedder, ocr=ocr,
                upper=visibility_upper(as_of, observed_at), profile_key=embedder.profile_key,
                thresholds=thresholds, topic=topic,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="圖片向量服務暫時無法使用") from exc
    return build_figure_answer(store, identification, question, generator)
