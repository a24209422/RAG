import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from news_rag.embeddings import (
    EmbeddingProvider,
    IndexStrategy,
    VectorHit,
    neighbor_span,
    vector_rank,
)
from news_rag.models import NewsRecord, Topic
from news_rag.store import NewsStore

TAIPEI = ZoneInfo("Asia/Taipei")
Variant = Literal["baseline", "filtered", "demo"]
ALIASES = (
    ("黃仁勳", "jensen huang"), ("輝達", "nvidia"), ("台積電", "tsmc"),
    ("鴻海", "foxconn"), ("廣達", "quanta", "qct"),
)
WORDS = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*|[\u3400-\u9fff]+", re.I)
_EDGAR_ACCESSION = re.compile(r"^https?://www\.sec\.gov/Archives/edgar/data/\d+/(\d{18})/")
STOP_TERMS = {"ceo", "ai", "哪些", "何時", "誰是", "什麼", "哪些台", "的", "和", "與", "誰"}


@dataclass(frozen=True)
class PassageEvidence:
    match: str
    context: str
    start: int
    end: int


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[NewsRecord]
    mode: Literal["keyword", "hybrid"]
    passages: dict[str, PassageEvidence] = field(default_factory=dict)


def _visible(db: sqlite3.Connection, upper: datetime, topic: Topic | None) -> dict[str, NewsRecord]:
    rows = db.execute("""
        WITH versions AS (
            SELECT *, row_number() OVER (PARTITION BY url ORDER BY visible_at DESC) AS newest
            FROM news WHERE visible_at < ?
        )
        SELECT record FROM versions
        WHERE newest = 1 AND (? IS NULL OR EXISTS (
            SELECT 1 FROM news_topics t WHERE t.id = versions.id AND t.topic = ?
        ))
    """, (upper.astimezone(UTC).isoformat(timespec="microseconds"), topic, topic))
    return {row.id: row for entry in rows
            if (row := NewsRecord.model_validate_json(entry["record"]))}


_ROLE_QUESTION = re.compile(
    r"(?:代理|暫代|接任|擔任|誰是).{0,32}(?:\bceo\b|執行長)"
    r"|(?:\bceo\b|執行長).{0,20}(?:代理|是誰|接班|離任|復職)"
    r"|\b(?:acting|interim)\s+ceo\b",
    re.IGNORECASE,
)
_ROLE_EVIDENCE = re.compile(r"\bceo\b|執行長|chief executive officer", re.IGNORECASE)


def _role_evidence(question: str, records: dict[str, NewsRecord]) -> dict[str, NewsRecord]:
    if not _ROLE_QUESTION.search(question):
        return records
    return {key: record for key, record in records.items()
            if _ROLE_EVIDENCE.search(
                " ".join([record.title, record.summary, *record.aliases, record.body or ""])
            )}


def _matching_aliases(query: str, records: dict[str, NewsRecord]) -> set[str]:
    return {
        alias.casefold() for record in records.values() for alias in record.aliases
        if alias.casefold() in query and alias.casefold() not in STOP_TERMS
    }


def _terms(question: str, records: dict[str, NewsRecord]) -> set[str]:
    query = question.casefold()
    terms = {word for word in WORDS.findall(query) if word not in STOP_TERMS and len(word) > 1}
    terms.update(_matching_aliases(query, records))
    for group in ALIASES:
        if any(alias in query for alias in group):
            terms.update(group)
    return terms


def _eligible_full_text(db, records: dict[str, NewsRecord], terms: list[str]) -> dict[str, float]:
    # FTS 的詞頻統計也要限制在當時可見的資料，後續公告才能不改變歷史排名。
    db.execute(
        "CREATE VIRTUAL TABLE temp.eligible_news_fts USING "
        "fts5(id UNINDEXED, title, summary, aliases, tokenize='trigram')"
    )
    db.executemany("INSERT INTO eligible_news_fts VALUES (?, ?, ?, ?)", [
        (row.id, row.title, row.summary, " ".join(row.aliases)) for row in records.values()
    ])
    match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    rows = db.execute(
        "SELECT id, bm25(eligible_news_fts, 0, 4, 1, 2) AS score "
        "FROM eligible_news_fts WHERE eligible_news_fts MATCH ?", (match,),
    )
    return {row["id"]: row["score"] for row in rows}


def _keyword_rank(db, question: str, records: dict[str, NewsRecord]) -> list[str]:
    terms = _terms(question, records)
    longer = sorted(term for term in terms if len(term) >= 3)
    scores = _eligible_full_text(db, records, longer) if longer and records else {}
    # 三字以下的 CJK 詞不會命中 trigram，保留字面查找。
    short = terms.difference(longer)
    for key, record in records.items():
        candidate = " ".join([record.title, record.summary, *record.aliases]).casefold()
        if any(term in candidate for term in short):
            scores.setdefault(key, 0.0)
    return sorted(scores, key=lambda key: (scores[key], key))


def _merge(keyword: list[str], vector: list[str]) -> list[str]:
    scores = defaultdict(float)
    for rank in (keyword, vector):
        for index, key in enumerate(rank, start=1):
            scores[key] += 1 / (60 + index)
    return sorted(scores, key=lambda key: (-scores[key], key))


def _normalize(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _title_close(a: str, b: str) -> bool:
    if a == b:
        return True
    left = {a[index:index + 3] for index in range(len(a) - 2)}
    right = {b[index:index + 3] for index in range(len(b) - 2)}
    return bool(left | right) and len(left & right) / len(left | right) >= 0.90


def same_story(a: NewsRecord, b: NewsRecord) -> bool:
    if (a.event_id, a.event_stage, a.event_date) != (b.event_id, b.event_stage, b.event_date):
        return False
    if a.syndication_key and a.syndication_key == b.syndication_key:
        return True
    left, right = _EDGAR_ACCESSION.match(a.url), _EDGAR_ACCESSION.match(b.url)
    if left and right and left[1] == right[1] and _normalize(a.title) == _normalize(b.title):
        return True
    return (a.language == b.language and _normalize(a.summary) == _normalize(b.summary)
            and _title_close(_normalize(a.title), _normalize(b.title)))


def _top(records, rank, limit, dedup):
    hits = []
    for key in rank:
        record = records[key]
        if not dedup or not any(same_story(record, previous) for previous in hits):
            hits.append(record)
        if len(hits) == limit:
            break
    return hits


def _best_passages(vector: list[VectorHit]) -> dict[str, VectorHit]:
    best: dict[str, VectorHit] = {}
    for hit in vector:
        best.setdefault(hit.id, hit)
    return best


def _read_passages(
    db: sqlite3.Connection, hits: list[NewsRecord], best: dict[str, VectorHit],
    profile: str, strategy: IndexStrategy,
) -> dict[str, PassageEvidence]:
    passages: dict[str, PassageEvidence] = {}
    for article in hits:
        item = best.get(article.id)
        if item is None or item.start is None or item.end is None or article.body is None:
            continue
        start, end = neighbor_span(db, profile, strategy, item)
        if not 0 <= start <= item.start < item.end <= end <= len(article.body):
            continue
        passages[article.id] = PassageEvidence(
            article.body[item.start:item.end], article.body[start:end], item.start, item.end,
        )
    return passages


def visibility_upper(as_of: date | None, now: datetime) -> datetime:
    upper = now + timedelta(microseconds=1)
    if as_of and as_of != date.max:
        day_end = datetime.combine(as_of, datetime.max.time(), TAIPEI)
        upper = min(upper, day_end + timedelta(microseconds=1))
    return upper


def retrieve(
    store: NewsStore, query: str, *, topic: Topic | None = None, as_of: date | None = None,
    limit: int = 5, provider: EmbeddingProvider | None = None, variant: Variant = "demo",
    now: datetime | None = None, strategy: IndexStrategy = "body", stock_only: bool = False,
    stock_filter: Callable[[NewsRecord, set[str]], bool] | None = None,
) -> RetrievalResult:
    upper = visibility_upper(as_of if variant != "baseline" else None, now or datetime.now(UTC))
    with store.connection() as db:
        db.execute("BEGIN")
        records = _role_evidence(query, _visible(db, upper, topic))
        if stock_only:
            records = {key: item for key, item in records.items() if item.stocks}
        if stock_filter is not None:
            symbols = {stock.symbol.casefold()
                       for item in records.values() for stock in item.stocks}
            records = {key: item for key, item in records.items() if stock_filter(item, symbols)}
        keyword_records = {
            key: item.model_copy(update={
                "aliases": item.aliases + [stock.symbol for stock in item.stocks],
            })
            for key, item in records.items()
        } if stock_only else records
        keyword = _keyword_rank(db, query, keyword_records)
        # 事件線索已核對過的候選仍須保留，避免正規化後的詞剛好不在全文索引。
        matched = sorted(records.keys() - set(keyword)) if stock_filter is not None else []
        if provider is None or variant != "demo":
            return RetrievalResult(_top(records, keyword + matched, limit, variant != "baseline"),
                                   "keyword")
        vector = vector_rank(db, set(records), provider, query, strategy=strategy)
        if vector is None:
            return RetrievalResult(_top(records, keyword + matched, limit, True), "keyword")
        best = _best_passages(vector)
        ranked = list(dict.fromkeys(_merge(keyword, list(best)) + matched))
        hits = _top(records, ranked, limit, True)
        passages = _read_passages(db, hits, best, provider.profile_key, strategy)
    return RetrievalResult(hits, "hybrid", passages)
