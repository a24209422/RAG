"""截圖辨識：向量找出版面相近的頁面，圖表再比對 OCR 讀到的頁面數字確認是哪一場。"""

import sqlite3
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from PIL import Image

from news_rag.figures.embedder import ImageEmbedder
from news_rag.figures.kb_store import (
    ALL_VISIBLE,
    FigureHit,
    nearest_figures,
    visible_news_ids,
)
from news_rag.figures.ocr import OcrReader, number_tokens, page_numbers
from news_rag.models import Topic


@dataclass(frozen=True)
class FigureThresholds:
    # 2026-12-03 校準結果（見 docs/design-notes.md「新聞圖片 KB 校準」）：
    # 圖表門檻只用來找同版面的頁，季別交給數字；照片門檻設在全部未收錄照片的最高分之上，
    # 寧可漏接也不認錯場次
    photo: float = 0.844
    chart: float = 0.762
    margin: float = 0.01
    photo_margin: float = 0.035


@dataclass(frozen=True)
class Identification:
    status: Literal["matched", "ambiguous", "not_found"]
    hit: FigureHit | None = None
    candidates: list[FigureHit] = field(default_factory=list)


_NOT_FOUND = Identification("not_found")

# 重疊 1、2 個數字常是巧合（同樣的百分比、單位），3 個以上才足以當季別證據
MIN_NUMBER_OVERLAP = 3
# 趨勢圖相鄰兩季有七成數字相同，只有這頁獨有的數字才分得出季別；
# 這兩個值是看過校準資料後定的，不進門檻掃描
MIN_DISTINCT_NUMBERS = 3
# 3Q26 簡報的「去年同期」欄就是 3Q25 的數字，0.4 會把沒收錄的 3Q25 確認成 3Q26
MIN_COVERAGE = 0.5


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
    # 先在整個 KB 上認出是哪一頁，查詢日期與主題只決定能不能給出這個結果：
    # 候選池先被篩小，鄰季消失後沒收錄的季別會被數字確認成看得到的那季
    hits = nearest_figures(db, vector, upper=ALL_VISIBLE, profile_key=profile_key, limit=5)
    result = decide(hits, thresholds=thresholds, read_text=lambda: ocr.read_text(image))
    shown = [result.hit] if result.hit is not None else result.candidates
    visible = visible_news_ids(db, {hit.figure.news_id for hit in shown}, upper=upper,
                               topic=topic)
    return restrict_to_visible(result, visible)


def restrict_to_visible(result: Identification, visible: Collection[str]) -> Identification:
    if result.status == "matched":
        # 認出的是還看不到的那場：回沒找到，不退而求其次給鄰季，也不透露未來的內容
        if result.hit is None or result.hit.figure.news_id not in visible:
            return _NOT_FOUND
        return result
    if result.status == "ambiguous":
        # 只剩一個候選也維持 ambiguous：本來就分不出，篩掉的那幾場可能才是對的
        kept = [hit for hit in result.candidates if hit.figure.news_id in visible]
        return Identification("ambiguous", None, kept) if kept else _NOT_FOUND
    return result


def decide(hits: list[FigureHit], *, thresholds: FigureThresholds,
           read_text: Callable[[], str]) -> Identification:
    # 判斷與查詢分開：門檻校準要用同一套規則重算上千組門檻，不能每組都重算向量與 OCR
    if not hits:
        return _NOT_FOUND

    top = hits[0]
    if top.figure.kind == "photo":
        # 照片沒有季別可讀，OCR 只會多花時間，直接看向量分數
        if top.score < thresholds.photo:
            return _NOT_FOUND
        # 同一張產品渲染圖、同一個人在不同場合的照片，向量分數會很接近，猜一場就可能錯場次
        near = [hit for hit in hits if hit.figure.kind == "photo"
                and hit.score >= top.score - thresholds.photo_margin]
        per_news = _one_per_news(near)
        if len(per_news) >= 2:
            return Identification("ambiguous", None, per_news)
        return Identification("matched", top)

    candidates = [hit for hit in hits
                  if hit.figure.kind == "chart" and hit.score >= thresholds.chart]
    if not candidates:
        return _NOT_FOUND

    # 同版面的各季簡報向量幾乎一樣，只能靠截圖上的數字分辨；OCR 很慢，只讀一次
    shot_numbers = number_tokens(read_text())
    kept: list[tuple[FigureHit, set[str]]] = []
    for hit in candidates:
        page_set = page_numbers(hit.figure)
        overlap = len(shot_numbers & page_set)
        # 兩邊都有足夠的數字卻對不上，截圖就是別頁；任一邊數字太少則數字無從判斷，只能留著
        if (len(page_set) >= MIN_NUMBER_OVERLAP and len(shot_numbers) >= MIN_NUMBER_OVERLAP
                and overlap < MIN_NUMBER_OVERLAP):
            continue
        kept.append((hit, page_set))
    if not kept:
        return _NOT_FOUND

    numeric = (len(shot_numbers) >= MIN_NUMBER_OVERLAP
               and any(len(page_set) >= MIN_NUMBER_OVERLAP for _, page_set in kept))
    if numeric:
        return _confirm_by_distinct_numbers(kept, shot_numbers, hits)

    if any(hit.figure.period for hit, _ in kept):
        # 向量分不出季別，數字又不足：封面、議程這類有季別的頁只能列出可能場次，
        # 就算只有一個候選也不能給，那一季可能根本沒收錄
        return Identification("ambiguous", None, _one_per_news([hit for hit, _ in kept]))

    best = max((hit for hit, _ in kept), key=lambda hit: hit.score)

    # 沒有數字可比時，分數差距在誤差內的不同場次無法分辨，寧可列出來讓人選也不要猜錯季
    near = [hit for hit, _ in kept if hit.score >= best.score - thresholds.margin]
    per_news = _one_per_news(near)
    if len(per_news) >= 2:
        return Identification("ambiguous", None, per_news)
    return Identification("matched", best)


def _confirm_by_distinct_numbers(
    kept: list[tuple[FigureHit, set[str]]], shot_numbers: set[str], hits: list[FigureHit],
) -> Identification:
    # 獨有與否要對照 Top-5 所有別場圖表頁：門檻一高鄰季頁被濾掉，
    # 只剩一頁時兩季共有的數字會全變成「獨有」，沒收錄的季別就被確認成鄰季
    top_pages = [(hit, page_numbers(hit.figure)) for hit in hits if hit.figure.kind == "chart"]
    scored: list[tuple[FigureHit, int, int, float]] = []
    for hit, page_set in kept:
        others: set[str] = set()
        for other, other_set in top_pages:
            if other.figure.news_id != hit.figure.news_id:
                others |= other_set
        overlap = len(shot_numbers & page_set)
        # 共用的歷史季、製程節點每一季都有，對上了也證明不了是哪一季
        distinct = len(shot_numbers & (page_set - others))
        # 分母扣掉這頁與別場共有的數字：沒收錄的鄰季截圖會帶著這頁沒有的自己那季數字，
        # 覆蓋率就低
        coverage = distinct / max(1, len(shot_numbers - (page_set & others)))
        scored.append((hit, overlap, distinct, coverage))

    best, overlap, distinct, coverage = max(
        scored, key=lambda item: (item[2], item[1], item[0].score))
    rival = any(other.figure.news_id != best.figure.news_id and other_distinct >= distinct
                for other, _, other_distinct, _ in scored)
    if (overlap >= MIN_NUMBER_OVERLAP and distinct >= MIN_DISTINCT_NUMBERS
            and coverage >= MIN_COVERAGE and not rival):
        return Identification("matched", best)
    # 截圖與頁面都有數字卻確認不了：認得出版面，但給出某一季的數字可能是錯季
    return Identification("ambiguous", None, _one_per_news([hit for hit, _ in kept]))
