"""截圖辨識：向量找出版面相近的頁面，圖表再比對 OCR 讀到的頁面數字確認是哪一場。"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from PIL import Image

from news_rag.figures.embedder import ImageEmbedder
from news_rag.figures.kb_store import FigureHit, nearest_figures
from news_rag.figures.ocr import OcrReader, number_tokens
from news_rag.models import Topic


@dataclass(frozen=True)
class FigureThresholds:
    # 預設值只是起點，要以實際截圖校準後再調整
    photo: float = 0.66
    chart: float = 0.94
    margin: float = 0.01


@dataclass(frozen=True)
class Identification:
    status: Literal["matched", "ambiguous", "not_found"]
    hit: FigureHit | None = None
    candidates: list[FigureHit] = field(default_factory=list)


_NOT_FOUND = Identification("not_found")

# 重疊 1、2 個數字常是巧合（同樣的百分比、單位），3 個以上才足以當季別證據
MIN_NUMBER_OVERLAP = 3


def _one_per_news(hits: list[FigureHit]) -> list[FigureHit]:
    best: dict[str, FigureHit] = {}
    for hit in sorted(hits, key=lambda hit: hit.score, reverse=True):
        best.setdefault(hit.figure.news_id, hit)
    return list(best.values())


def identify(
    db: sqlite3.Connection, image: Image.Image, *, embedder: ImageEmbedder, ocr: OcrReader,
    upper: datetime, profile_key: str, thresholds: FigureThresholds, topic: Topic | None = None,
) -> Identification:
    vector = embedder.embed_images([image])[0]
    hits = nearest_figures(db, vector, upper=upper, profile_key=profile_key, topic=topic,
                           limit=5)
    return decide(hits, thresholds=thresholds, read_text=lambda: ocr.read_text(image))


def decide(hits: list[FigureHit], *, thresholds: FigureThresholds,
           read_text: Callable[[], str]) -> Identification:
    # 判斷與查詢分開：門檻校準要用同一套規則重算上千組門檻，不能每組都重算向量與 OCR
    if not hits:
        return _NOT_FOUND

    top = hits[0]
    if top.figure.kind == "photo":
        # 照片沒有季別可讀，OCR 只會多花時間，直接看向量分數
        return Identification("matched", top) if top.score >= thresholds.photo else _NOT_FOUND

    candidates = [hit for hit in hits
                  if hit.figure.kind == "chart" and hit.score >= thresholds.chart]
    if not candidates:
        return _NOT_FOUND

    # 同版面的各季簡報向量幾乎一樣，只能靠截圖上的數字分辨；OCR 很慢，只讀一次
    shot_numbers = number_tokens(read_text())
    kept: list[tuple[FigureHit, int]] = []
    for hit in candidates:
        page_numbers = number_tokens(hit.figure.text)
        overlap = len(shot_numbers & page_numbers)
        # 兩邊都有足夠的數字卻對不上，截圖就是別頁；任一邊數字太少則數字無從判斷，只能留著
        if (len(page_numbers) >= MIN_NUMBER_OVERLAP and len(shot_numbers) >= MIN_NUMBER_OVERLAP
                and overlap < MIN_NUMBER_OVERLAP):
            continue
        kept.append((hit, overlap))
    if not kept:
        return _NOT_FOUND

    best_overlap = max(overlap for _, overlap in kept)
    if best_overlap >= MIN_NUMBER_OVERLAP:
        # 數字是各季不同的硬證據，比向量分數可靠：分數較低但數字對上的頁面優先
        top = [hit for hit, overlap in kept if overlap == best_overlap]
        per_news = _one_per_news(top)
        if len(per_news) >= 2:
            # 兩季簡報放了同一張圖時數字完全相同，挑哪一季都可能錯，只能列出來
            return Identification("ambiguous", None, per_news)
        return Identification("matched", per_news[0])

    best = max((hit for hit, _ in kept), key=lambda hit: hit.score)

    # 沒有數字可比時，分數差距在誤差內的不同場次無法分辨，寧可列出來讓人選也不要猜錯季
    near = [hit for hit, _ in kept if hit.score >= best.score - thresholds.margin]
    per_news = _one_per_news(near)
    if len(per_news) >= 2:
        return Identification("ambiguous", None, per_news)
    return Identification("matched", best)
