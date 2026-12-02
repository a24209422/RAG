"""截圖 OCR 與季別、標題比對：向量只分得出版面，季別要靠截圖上的文字確認。"""

import re
import unicodedata
from typing import Literal, Protocol

from PIL import Image

PeriodVerdict = Literal["confirmed", "rejected", "unknown"]


class OcrReader(Protocol):
    def read_text(self, image: Image.Image) -> str: ...


class RapidOcrReader:
    def __init__(self) -> None:
        # 模型套件很重且測試環境沒裝，只有真的要辨識時才載入
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def read_text(self, image: Image.Image) -> str:
        import numpy

        result, _ = self._engine(numpy.asarray(image.convert("RGB")))
        return "\n".join(str(item[1]) for item in result or [])


_APOSTROPHE = r"['’‘`]"
_ZH_QUARTERS = {"一": 1, "二": 2, "三": 3, "四": 4}
_EN_QUARTERS = {"first": 1, "second": 2, "third": 3, "fourth": 4}

# 只允許同一行內的空白：OCR 各行是獨立字段，跨行湊出的季別多半是軸標配上下一行的數值
_FISCAL_PATTERNS = [
    re.compile(rf"\bQ([1-4])[ \t]*FY[ \t]*{_APOSTROPHE}?(\d{{4}}|\d{{2}})\b", re.IGNORECASE),
    re.compile(rf"\bFY[ \t]*{_APOSTROPHE}?(\d{{4}}|\d{{2}})[ \t]*Q([1-4])\b", re.IGNORECASE),
]
_QUARTER_FIRST = re.compile(
    rf"\bQ([1-4])(?:[ \t]*{_APOSTROPHE}[ \t]*(\d{{2}})|[ \t]*(\d{{4}}))\b", re.IGNORECASE
)
_DIGIT_Q = re.compile(rf"\b([1-4])Q[ \t]*{_APOSTROPHE}?[ \t]*(\d{{4}}|\d{{2}})\b", re.IGNORECASE)
_ZH = re.compile(r"(\d{4})[ \t]*年[ \t]*第[ \t]*([1-4一二三四])[ \t]*季")
_EN_WORDS = re.compile(r"\b(first|second|third|fourth)[ \t]+quarter[ \t]+(?:of[ \t]+)?(\d{4})\b",
                       re.IGNORECASE)


def _full_year(year: str) -> int:
    # 簡報年份只會在 21 世紀，兩位數直接補成 20xx
    return int(year) if len(year) == 4 else 2000 + int(year)


def parse_periods(text: str) -> set[str]:
    # OCR 常吐出全形數字與字母，先轉半形，季別才符合 PERIOD_PATTERN 且能正確比大小
    text = unicodedata.normalize("NFKC", text)
    periods: set[str] = set()

    def take_fiscal(match: re.Match[str]) -> str:
        groups = match.groups()
        quarter, year = (groups[0], groups[1]) if match.re is _FISCAL_PATTERNS[0] else groups[::-1]
        periods.add(f"FY{_full_year(year)}Q{quarter}")
        # 用空白蓋掉已認出的 FY 季別，避免同一段字再被當成日曆季，讓兩種格式混在一起
        return " " * len(match.group(0))

    for pattern in _FISCAL_PATTERNS:
        text = pattern.sub(take_fiscal, text)

    for match in _QUARTER_FIRST.finditer(text):
        quarter, short_year, long_year = match.groups()
        periods.add(f"{_full_year(short_year or long_year)}Q{quarter}")
    for match in _DIGIT_Q.finditer(text):
        quarter, year = match.groups()
        periods.add(f"{_full_year(year)}Q{quarter}")
    for match in _ZH.finditer(text):
        year, quarter = match.groups()
        periods.add(f"{year}Q{_ZH_QUARTERS.get(quarter, quarter)}")
    for match in _EN_WORDS.finditer(text):
        word, year = match.groups()
        periods.add(f"{year}Q{_EN_QUARTERS[word.lower()]}")
    return periods


def period_verdict(shot_periods: set[str], deck_period: str | None) -> PeriodVerdict:
    if deck_period is None:
        return "unknown"
    is_fiscal = deck_period.startswith("FY")
    # FY 與日曆季的年份不對齊，跨格式比較沒有意義
    same_format = {period for period in shot_periods if period.startswith("FY") == is_fiscal}
    if not same_format:
        return "unknown"
    # 趨勢圖會列出好幾季，簡報本身的季別是圖上最新的那一季；格式固定寬度，字串可直接比大小
    if deck_period in same_format and max(same_format) == deck_period:
        return "confirmed"
    return "rejected"


def _normalize(text: str) -> str:
    # OCR 常把空白、標點認錯或漏掉，只留文字與數字比較才穩定
    return re.sub(r"[\W_]+", "", text).lower()


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[index:index + 2] for index in range(len(text) - 1)}


def _jaccard(left: str, right: str) -> float:
    left_grams, right_grams = _bigrams(_normalize(left)), _bigrams(_normalize(right))
    if not left_grams or not right_grams:
        return 0.0
    return len(left_grams & right_grams) / len(left_grams | right_grams)


def title_similarity(shot_text: str, page_text: str) -> float:
    title = next((line for line in page_text.splitlines() if line.strip()), None)
    if title is None:
        return 1.0
    # 截圖的 OCR 會帶進圖表內其他文字，整段比會被稀釋，所以逐行取最像標題的那行
    candidates = [line for line in shot_text.splitlines() if line.strip()] + [shot_text]
    return max(_jaccard(candidate, title) for candidate in candidates)
