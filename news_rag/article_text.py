from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO

ARTICLE_MAX_CHARS = 70_000
ARTICLE_MIN_CHARS = 200
# 替代字元超過這個比例就視為編碼猜錯，真實正文幾乎不會出現 U+FFFD。
MAX_REPLACEMENT_RATIO = 0.01


@dataclass(frozen=True)
class ArticleText:
    text: str
    page_date: date | None


class ArticleError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _html(raw: bytes, url: str) -> tuple[str | None, date | None]:
    import trafilatura

    # 傳位元組讓 trafilatura 自行偵測編碼（它不看 meta charset，而是先試 UTF-8 再統計猜測），
    # 台灣公司網站仍有 Big5；猜錯時會以替代字元硬解，由 extract_article 擋下。
    document = trafilatura.bare_extraction(raw, url=url, with_metadata=True)
    if document is None:
        return None, None
    published = getattr(document, "date", None)
    try:
        day = date.fromisoformat(published[:10]) if published else None
    except ValueError:
        day = None
    return getattr(document, "text", None), day


def _pdf(raw: bytes) -> tuple[str, date | None]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(raw))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        created = reader.metadata.creation_date if reader.metadata else None
    except Exception as exc:
        # pypdf 對損壞檔案會丟出多種例外，統一歸為解析失敗以便列入失敗清單。
        raise ArticleError("PDF 解析失敗") from exc
    return text, created.date() if created else None


def extract_article(raw: bytes, url: str) -> ArticleText:
    if raw.startswith(b"%PDF"):
        text, day = _pdf(raw)
    else:
        text, day = _html(raw, url)
        if text is None:
            raise ArticleError("無法抽取主文")
    text = text.strip()
    if text and text.count("\ufffd") / len(text) > MAX_REPLACEMENT_RATIO:
        raise ArticleError("編碼無法辨識")
    if len(text) < ARTICLE_MIN_CHARS:
        raise ArticleError("內容過短")
    return ArticleText(text[:ARTICLE_MAX_CHARS], day)


def date_matches(page_date: date, published_at: str) -> bool:
    # 容許一天，吸收來源時區與頁面標示時區不同造成的跨日。
    return abs(page_date - date.fromisoformat(published_at[:10])) <= timedelta(days=1)
