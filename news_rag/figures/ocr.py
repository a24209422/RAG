"""截圖 OCR 與頁面數字比對：向量只分得出版面，是哪一季要靠截圖上讀到的數字確認。"""

import re
import unicodedata
from typing import Protocol

from PIL import Image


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


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"(19|20)\d\d")


def number_tokens(text: str) -> set[str]:
    # OCR 常吐出全形數字與小數點，先轉半形，才能和 PDF 文字層的數字對上
    text = unicodedata.normalize("NFKC", text)
    tokens: set[str] = set()
    for match in _NUMBER.finditer(text):
        token = match.group(0).replace(",", "")
        # 年份、座標軸刻度（10 的倍數）每季簡報都一樣，個位數多半是頁碼或圖例編號，
        # 留著只會讓不同季的頁面看起來數字相同
        if _YEAR.fullmatch(token) or len(token.replace(".", "")) == 1:
            continue
        if "." not in token and int(token) % 10 == 0:
            continue
        tokens.add(token)
    return tokens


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
