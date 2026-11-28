import re
import unicodedata
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from news_rag.embeddings import EmbeddingProvider
from news_rag.models import NewsRecord, StockRef, Topic
from news_rag.retrieval import RetrievalResult, retrieve
from news_rag.stock_news import StockNewsCandidate, StockNewsDetail, read_stock_news_reaction
from news_rag.store import NewsStore

_PRICE = re.compile(
    r"股價|股市|股票|股.{0,4}表現|收盤價|漲跌幅?|報酬率"
    r"|\b(?:shares?|stocks?|share price|returns?)\b",
)
_MOVEMENT = re.compile(
    r"影響|怎麼走|怎樣|反應|走勢|漲|跌|變化|表現|報酬率|\b(?:react\w*|mov\w*|rose|fell|"
    r"fall|ris\w*|gain\w*|drop\w*|impact\w*|chang\w*|perform\w*|return\w*)\b",
)
_TICKER_MOVEMENT = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z][A-Z.]{1,5}|\d{4})(?![A-Za-z0-9])"
    r".{0,16}(?:漲|跌|怎麼走|走勢|報酬率)",
)
_SHARE_MOVE = re.compile(r"(?:(?:上|下|暴|大|急)[漲跌]|[漲跌](?:了|多少|幅))")
_CUTOFF = re.compile(
    r"(?:截至|截止(?:至|到)?|as of)\s*(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})(?!\d)日?",
)
_WINDOW = re.compile(
    r"第?\s*[15一五](?:\s*[、,和與及]\s*第?\s*[15一五])*\s*個?交易日"
    r"|\b(?:first|fifth|[15])(?:\s*(?:,|and)\s*(?:first|fifth|[15]))*\s+trading days?\b",
)
_FISCAL = re.compile(r"\b(?:fy\s*|fiscal(?:\s+year)?\s+)(\d{4})\b|(\d{4})\s*(?:會計年度|財年)")
_EVENT_TERMS = (
    ("黃仁勳", r"黃仁[勛勳]|\bjensen\s+huang\b"),
    ("nvidia", r"輝達|\bnvidia\b"),
    ("tsmc", r"台積(?:電|公司)|臺積(?:電|公司)|\btsmc\b"),
    ("foxconn", r"鴻海|\bfoxconn\b"),
    ("amd", r"超微|\bamd\b"),
    ("離任", r"離職|離任|請辭|辭職|辭呈|下台|\bresign\w*\b|\bstepp?\w*\s+down\b"),
    ("復職", r"復職|回任|復任|回鍋|\breinstat\w*\b|\breturn\w*\s+as\b"),
    ("財報", r"財報|財務報告|財務結果|\bearnings\b|\bfinancial\s+results\b"),
    ("營收", r"營收|\brevenue\b"),
    ("股利", r"股利|股息|\bdividends?\b"),
    ("收購", r"收購|併購|\bacquir\w*\b|\bacquisition\b"),
    ("ceo", r"執行長|\bceo\b|\bchief executive officer\b"),
)
_QUARTERS = "一二三四"
_QUARTER = re.compile(r"第?([一二三四1234])季|(?<![a-z])q([1-4])(?![a-z0-9])")
_FILLER = re.compile(
    r"請問|幫我(?:查|看)?|想(?:知道|查)|這(?:則|件)?(?:新聞|消息)|對於|對|的新聞|的消息|"
    r"新聞|消息|發生|公布|發布|公佈|宣布|申報|之後|以後|後|前後|期間|以及|和|與|的|"
    r"會|有什麼|有甚麼|什麼|怎麼|多少|如何|呢|嗎|交易日|收盤|累計|還是|了|上漲|下跌|漲幅|跌幅|"
    r"\b(?:what|how|did|does|the|after|on|in|was|and|of|to|of|for|following|release[ds]?|"
    r"report(?:ed|s)?|announc\w*|results?|price|fiscal)\b",
)
# 排序可依語意，相符的公告仍須支持使用者明示的事件和股票線索。
_TOKENS = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*|[\u3400-\u9fff]+")
_CHINESE_DAY = re.compile(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日號])?")
_COMMON_SYMBOLS = {"nvda", "amd", "2330", "2317"}


class StockSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    news_id: str = Field(min_length=1)
    stock: StockRef


class StockAnswerContext(BaseModel):
    status: Literal["resolved", "ambiguous", "insufficient"]
    candidates: list[StockNewsCandidate] = Field(default_factory=list)
    detail: StockNewsDetail | None = None
    evidence_kind: Literal["passage", "summary"] | None = None


def _text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold()


def is_stock_reaction_question(question: str) -> bool:
    normalized = _text(question)
    return bool((_PRICE.search(normalized) and _MOVEMENT.search(normalized))
                or (_SHARE_MOVE.search(normalized)
                    and re.search(r"台積電|台積公司|臺積電|鴻海|輝達|超微", normalized))
                or _TICKER_MOVEMENT.search(unicodedata.normalize("NFKC", question)))


def stock_question_as_of(question: str, as_of: date | None) -> date | None:
    dates = [date(int(year), int(month), int(day))
             for year, month, day in _CUTOFF.findall(_text(question))]
    if as_of is not None:
        dates.append(as_of)
    return min(dates, default=None)


def _quarter(match: re.Match[str]) -> str:
    value = match[1] or match[2]
    return "q" + (value if value.isascii() else str(_QUARTERS.index(value) + 1))


def _date_token(match: re.Match[str]) -> str:
    year, month, day = match.groups()
    if day is None:
        return f" {year + ' ' if year else ''}m{int(month):02d} "
    return f" {year + '-' if year else 'd'}{int(month):02d}-{int(day):02d} "


def _normalize_events(value: str) -> str:
    value = _CHINESE_DAY.sub(_date_token, _text(value))
    value = _FISCAL.sub(lambda match: f" fy{match[1] or match[2]} ", value)
    value = _QUARTER.sub(lambda match: f" {_quarter(match)} ", value)
    for canonical, pattern in _EVENT_TERMS:
        value = re.sub(pattern, f" {canonical} ", value)
    return value


def _clues(question: str) -> set[str]:
    value = _WINDOW.sub(" ", _CUTOFF.sub(" ", _text(question)))
    value = _normalize_events(value)
    value = _FILLER.sub(" ", _MOVEMENT.sub(" ", _SHARE_MOVE.sub(" ", _PRICE.sub(" ", value))))
    value = re.sub(r"\s*年", " ", value)
    return set(_TOKENS.findall(value))


def _date_clues(record: NewsRecord) -> set[str]:
    published = record.published_at
    days = {date.fromisoformat(published) if len(published) == 10
            else datetime.fromisoformat(published).date()}
    revised = record.revision_public_at
    if revised is not None:
        days.add(date.fromisoformat(revised) if len(revised) == 10
                 else datetime.fromisoformat(revised).date())
    if record.event_date is not None:
        days.add(record.event_date)
    return {part for day in days for part in (day.isoformat(), f"d{day:%m-%d}", str(day.year))}


def _supports_clue(clue: str, primary: str, subject: str, dates: set[str]) -> bool:
    if clue in dates:
        return True
    if clue in {"離任", "復職", "財報", "營收", "股利", "收購"} or re.fullmatch(
        r"(?:q[1-4]|m\d\d|fy\d{4})", clue,
    ):
        subject = primary
    if clue.isascii():
        return clue in _TOKENS.findall(subject)
    return clue in subject


def _candidate_stocks(record: NewsRecord, clues: set[str], explicit: set[str]) -> list[StockRef]:
    primary = _normalize_events(f"{record.title} {record.event_stage or ''}")
    subject = _normalize_events(" ".join((primary, *record.aliases)))
    dates = _date_clues(record)
    record_clues = {clue for clue in clues if _supports_clue(clue, primary, subject, dates)}
    if "ceo" in _TOKENS.findall(_normalize_events(record.summary)):
        record_clues.add("ceo")
    return [stock for stock in record.stocks
            if (not explicit or stock.symbol.casefold() in explicit)
            and clues <= record_clues | {stock.symbol.casefold()}]


def rank_stock_events(
    store: NewsStore, question: str, *, topic: Topic | None, as_of: date | None,
    provider: EmbeddingProvider | None, now: datetime,
) -> RetrievalResult:
    clues = _clues(question)
    if not clues:
        return RetrievalResult([], "keyword")
    # 代號可以單獨用於篩選，但索引的新聞正文未必寫出代號。
    query = " ".join((question, *sorted(clues)))
    return retrieve(
        store, query, topic=topic, as_of=as_of, provider=provider, now=now, stock_only=True,
        stock_filter=lambda record, symbols: bool(
            _candidate_stocks(record, clues, clues & (symbols | _COMMON_SYMBOLS)),
        ),
    )


def _event_passage(detail: StockNewsDetail, matched: str | None) -> str | None:
    title = _normalize_events(detail.title)
    management_terms = {clue for clue in ("離任", "復職", "黃仁勳") if clue in title}
    excerpts = [excerpt for excerpt in (matched, detail.evidence) if excerpt]
    # 同一份申報可同時記錄多人異動，引用須對得上選定的事件與當事人。
    return next((excerpt for excerpt in excerpts
                 if all(term in _normalize_events(excerpt) for term in management_terms)), None)


def build_stock_context(
    store: NewsStore, question: str, ranked: RetrievalResult, *, upper: datetime,
    selection: StockSelection | None = None,
) -> StockAnswerContext:
    clues = _clues(question)
    symbols = {stock.symbol.casefold() for item in ranked.hits for stock in item.stocks}
    explicit = clues & (symbols | _COMMON_SYMBOLS)
    candidates = [
        StockNewsCandidate(news_id=item.id, title=item.title, stock=stock,
                           source_url=item.url, published_at=item.published_at)
        for item in ranked.hits for stock in _candidate_stocks(item, clues, explicit)
    ] if clues else []
    if selection is not None:
        candidates = [row for row in candidates
                      if row.news_id == selection.news_id and row.stock == selection.stock]
    if not candidates:
        return StockAnswerContext(status="insufficient")
    if len(candidates) > 1:
        return StockAnswerContext(status="ambiguous", candidates=candidates)
    chosen = candidates[0]
    detail = read_stock_news_reaction(store, chosen.news_id, chosen.stock, upper=upper)
    if detail is None:
        return StockAnswerContext(status="insufficient")
    passage = ranked.passages.get(chosen.news_id)
    detail = detail.model_copy(update={
        "evidence": _event_passage(detail, passage.match if passage else None),
    })
    return StockAnswerContext(status="resolved", candidates=candidates, detail=detail,
                              evidence_kind="passage" if detail.evidence else "summary")
