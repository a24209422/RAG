"""圖片問答：只用辨識出的那一頁與它所屬的新聞回答，沒認出來就不讓模型自己猜。"""

import sqlite3
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from news_rag.answer import (
    AnswerGenerator,
    NewsAnswer,
    Source,
    Statement,
    validate_statement_sources,
)
from news_rag.figures.identify import Identification
from news_rag.figures.kb_store import KbFigure
from news_rag.figures.ocr import number_tokens
from news_rag.models import NewsRecord
from news_rag.store import NewsStore

NOT_FOUND_MESSAGE = "沒有在 KB 找到這張圖"
AMBIGUOUS_CHART_MESSAGE = "認出是簡報頁，但無法判定是哪一季或哪一場"
AMBIGUOUS_PHOTO_MESSAGE = "認出這張照片，但無法判定是哪一場活動"


class FigureRef(BaseModel):
    id: str
    kind: Literal["photo", "chart"]
    page: int | None
    period: str | None
    news_id: str
    news_title: str
    credit: str
    source_url: str


class FigureAnswer(BaseModel):
    status: Literal["matched", "ambiguous", "not_found"]
    figure: FigureRef | None = None
    candidates: list[FigureRef] = Field(default_factory=list)
    answer: NewsAnswer | None = None
    message: str = ""


def figure_record(figure: KbFigure, news: NewsRecord) -> NewsRecord:
    title = (f"{news.title}（簡報第 {figure.page} 頁）" if figure.page is not None
             else f"{news.title}（照片）")
    # 借用新聞的欄位把頁面文字包成一則新聞：這樣現有的 ChatGenerator 與引用檢查
    # 不必改，引用 id 就是圖的 id。model_copy 不重跑驗證，標題與摘要本來就非空
    return news.model_copy(update={
        "id": figure.id, "title": title, "summary": _page_text(figure) or title, "body": None,
    })


def _page_text(figure: KbFigure) -> str:
    # 圖片型投影片的文字層常只有標題，數字只在收錄時對這一頁跑的 OCR 裡；
    # 只補同一頁的 OCR，文字層已有的數字不重複放
    if number_tokens(figure.ocr_text) - number_tokens(figure.text):
        return "\n".join(part for part in (figure.text, figure.ocr_text) if part)
    return figure.text


def _news_record(db: sqlite3.Connection, news_id: str) -> NewsRecord:
    row = db.execute("SELECT record FROM news WHERE id = ? ORDER BY visible_at DESC LIMIT 1",
                     (news_id,)).fetchone()
    if row is None:
        raise LookupError(f"圖片所屬的新聞不存在：{news_id}")
    return NewsRecord.model_validate_json(row["record"])


def _ref(figure: KbFigure, news: NewsRecord) -> FigureRef:
    return FigureRef(
        id=figure.id, kind=figure.kind, page=figure.page, period=figure.period,
        news_id=figure.news_id, news_title=news.title, credit=figure.credit,
        source_url=figure.source_url,
    )


def _answer(question: str, evidence: list[NewsRecord],
            generator: AnswerGenerator | None) -> NewsAnswer:
    sources = [Source.model_validate(item, from_attributes=True) for item in evidence]
    statements: list[Statement] | None = None
    if generator is not None:
        try:
            statements = generator.generate(question, evidence)
            validate_statement_sources(statements, {item.id for item in evidence})
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
            # 生成失敗或引用了不存在的來源，退回直接給頁面文字，不讓使用者看到沒查證的陳述
            statements = None
    if statements == []:
        return NewsAnswer(status="insufficient", answer_mode="generated",
                          retrieval_mode="keyword", statements=[], timeline=[], sources=[])
    if statements is not None:
        return NewsAnswer(
            status="ok", answer_mode="generated", retrieval_mode="keyword",
            statements=[item.model_copy(update={"evidence_kind": None}) for item in statements],
            timeline=[], sources=sources,
        )
    return NewsAnswer(
        status="ok", answer_mode="evidence", retrieval_mode="keyword",
        statements=[Statement(text=item.summary, source_ids=[item.id]) for item in evidence],
        timeline=[], sources=sources,
    )


def build_figure_answer(store: NewsStore, identification: Identification, question: str,
                        generator: AnswerGenerator | None) -> FigureAnswer:
    if identification.status == "not_found" or (
            identification.status == "matched" and identification.hit is None):
        return FigureAnswer(status="not_found", message=NOT_FOUND_MESSAGE)

    with store.connection() as db:
        if identification.status == "ambiguous":
            candidates = [_ref(hit.figure, _news_record(db, hit.figure.news_id))
                          for hit in identification.candidates]
            # 候選全是照片才說是照片，混著或是簡報頁都照簡報頁的說法
            photos = bool(candidates) and all(ref.kind == "photo" for ref in candidates)
            return FigureAnswer(
                status="ambiguous", candidates=candidates,
                message=AMBIGUOUS_PHOTO_MESSAGE if photos else AMBIGUOUS_CHART_MESSAGE,
            )
        figure = identification.hit.figure
        news = _news_record(db, figure.news_id)

    # 證據只放這一頁與它的新聞：別季、別場的內容進來就可能把數字答錯季
    evidence = [figure_record(figure, news), news]
    return FigureAnswer(status="matched", figure=_ref(figure, news),
                        answer=_answer(question, evidence, generator))
