"""截圖辨識：向量找出版面相近的頁面，圖表再用 OCR 的季別與標題確認是哪一場。"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from PIL import Image

from news_rag.figures.embedder import ImageEmbedder
from news_rag.figures.kb_store import FigureHit, nearest_figures
from news_rag.figures.ocr import OcrReader, parse_periods, period_verdict, title_similarity
from news_rag.models import Topic


@dataclass(frozen=True)
class FigureThresholds:
    # 預設值只是起點，要以實際截圖校準後再調整
    photo: float = 0.66
    chart: float = 0.94
    title: float = 0.5
    margin: float = 0.01


@dataclass(frozen=True)
class Identification:
    status: Literal["matched", "ambiguous", "not_found"]
    hit: FigureHit | None = None
    candidates: list[FigureHit] = field(default_factory=list)


_NOT_FOUND = Identification("not_found")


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

    # 同版面的各季簡報向量幾乎一樣，只能靠截圖上的文字分辨；OCR 很慢，只讀一次
    shot_text = read_text()
    shot_periods = parse_periods(shot_text)
    kept: list[tuple[FigureHit, str]] = []
    for hit in candidates:
        verdict = period_verdict(shot_periods, hit.figure.period)
        if verdict == "rejected":
            continue
        if title_similarity(shot_text, hit.figure.text) < thresholds.title:
            continue
        kept.append((hit, verdict))
    if not kept:
        return _NOT_FOUND

    # 季別確認是最強的場次證據：沒有季別的單張圖分數再高也可能是別場，不能蓋過已確認季別的頁面
    confirmed = [hit for hit, verdict in kept if verdict == "confirmed"]
    if confirmed:
        return Identification("matched", max(confirmed, key=lambda hit: hit.score))

    best = max((hit for hit, _ in kept), key=lambda hit: hit.score)

    # 季別讀不到時，分數差距在誤差內的不同場次無法分辨，寧可列出來讓人選也不要猜錯季
    near = [hit for hit, _ in kept if hit.score >= best.score - thresholds.margin]
    per_news = _one_per_news(near)
    if len(per_news) >= 2:
        return Identification("ambiguous", None, per_news)
    return Identification("matched", best)
