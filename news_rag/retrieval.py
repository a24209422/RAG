import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from functools import cache, partial
from typing import Literal
from zoneinfo import ZoneInfo

from news_rag.citation_evidence import (
    CITATION_MAX_PER_ARTICLE,
    choose_passages,
    citation_candidates,
    read_passages,
)
from news_rag.citation_evidence import PassageEvidence as PassageEvidence
from news_rag.embeddings import (
    EmbeddingProvider,
    IndexStrategy,
    VectorHit,
    vector_rank,
)
from news_rag.models import NewsRecord, Topic
from news_rag.reranking import RERANK_CANDIDATES, Reranker, rerank_order
from news_rag.research_corpus import visible_research_records
from news_rag.sec_filing import parse_sec_filing_query, sec_metadata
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
class EvidenceTuning:
    # 門檻預設依向量模型而定（見 embeddings.THRESHOLDS）；明確傳入時只供離線評測實驗用。
    vector_min_score: float = 0.82
    selection_min_score: float = 0.80
    candidate_max_per_article: int = CITATION_MAX_PER_ARTICLE
    candidate_min_score: float = 0.80
    include_dense_hits: bool = False
    vector_ranker: Callable[..., list[VectorHit] | None] | None = None


DEFAULT_TUNING = EvidenceTuning()


def tuning_for(provider: EmbeddingProvider | None) -> EvidenceTuning:
    # 測試替身與沒有門檻資訊的 provider 沿用 e5 時期驗證過的預設。
    thresholds = getattr(provider, "thresholds", None)
    if thresholds is None:
        return DEFAULT_TUNING
    return replace(DEFAULT_TUNING, vector_min_score=thresholds.ranking,
                   selection_min_score=thresholds.evidence,
                   candidate_min_score=thresholds.evidence)


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[NewsRecord]
    mode: Literal["keyword", "hybrid"]
    passages: dict[str, PassageEvidence] = field(default_factory=dict)
    citation_candidates: dict[str, tuple[VectorHit, ...]] | None = None
    dense_hits: list[VectorHit] | None = None


def _visible(
    db: sqlite3.Connection, upper: datetime, topic: Topic | None, *,
    research_snapshot_id: str | None = None, research_only: bool = False,
) -> dict[str, NewsRecord]:
    research = {
        row.id: row for row in visible_research_records(db, upper, research_snapshot_id)
        if topic is None or topic in row.topics
    }
    if research_only:
        return research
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
    urls = {record.url for record in research.values()}
    return {row.id: row for entry in rows
            if (row := NewsRecord.model_validate_json(entry["record"])).url not in urls} | research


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


def _persistent_keyword(db, query: str, upper: datetime, limit: int) -> RetrievalResult | None:
    if limit < 1 or _ROLE_QUESTION.search(query):
        return None
    if db.execute("SELECT 1 FROM current_research_snapshot").fetchone():
        return None
    terms = _terms(query, {})
    if not terms or min(map(len, terms)) < 3:
        return None
    # 只有文件集合和詞彙與暫存索引相同時，持久索引的 BM25 才可直接沿用。
    if db.execute("SELECT 1 FROM news WHERE visible_at >= ? LIMIT 1", (
        upper.astimezone(UTC).isoformat(timespec="microseconds"),
    )).fetchone():
        return None
    if db.execute("SELECT 1 FROM news GROUP BY url HAVING count(*) > 1 LIMIT 1").fetchone():
        return None
    if db.execute("SELECT 1 FROM news_fts WHERE aliases != '' LIMIT 1").fetchone():
        return None
    match = " OR ".join('"' + term.replace('"', '""') + '"' for term in sorted(terms))
    rows = db.execute(
        """SELECT id FROM news_fts WHERE news_fts MATCH ?
           ORDER BY bm25(news_fts, 0, 4, 1, 2), id""", (match,),
    )
    results = []
    for row in rows:
        item = db.execute("SELECT record FROM news WHERE id = ?", (row[0],)).fetchone()
        if item is not None:
            record = NewsRecord.model_validate_json(item[0])
            if not any(same_story(record, earlier) for earlier in results):
                results.append(record)
        if len(results) == limit:
            break
    return RetrievalResult(results, "keyword")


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


def _rerank_hits(
    query: str, hits: list[NewsRecord], passages: dict[str, PassageEvidence],
    limit: int, reranker: Reranker, strict: bool,
) -> RetrievalResult:
    texts = []
    for item in hits:
        passage = passages.get(item.id)
        texts.append(f"{item.title}\n{passage.match if passage else item.summary}")
    order = rerank_order(reranker, query, texts, strict=strict)
    selected = [hits[index] for index in order[:limit]]
    return RetrievalResult(selected, "hybrid",
                           {item.id: passages[item.id] for item in selected if item.id in passages})


def visibility_upper(as_of: date | None, now: datetime) -> datetime:
    upper = now + timedelta(microseconds=1)
    if as_of and as_of != date.max:
        day_end = datetime.combine(as_of, datetime.max.time(), TAIPEI)
        upper = min(upper, day_end + timedelta(microseconds=1))
    return upper


def _query_records(
    db: sqlite3.Connection, upper: datetime, topic: Topic | None, query: str, *,
    research_snapshot_id: str | None, research_only: bool, exact_sec_filing: bool,
) -> tuple[dict[str, NewsRecord], bool]:
    options = dict(research_snapshot_id=research_snapshot_id, research_only=research_only)
    records = _visible(db, upper, topic, **options)
    if exact_sec_filing:
        # 先辨識指名的發行人，才判斷該申報是否符合主題。
        issuers = records if topic is None else _visible(db, upper, None, **options)
        filing = parse_sec_filing_query(query, issuers.values())
        if filing is not None:
            return {key: record for key, record in records.items()
                    if sec_metadata(record) == filing}, True
    return _role_evidence(query, records), False


def retrieve(
    store: NewsStore, query: str, *, topic: Topic | None = None, as_of: date | None = None,
    limit: int = 5, provider: EmbeddingProvider | None = None, variant: Variant = "demo",
    now: datetime | None = None, strategy: IndexStrategy = "body", stock_only: bool = False,
    stock_filter: Callable[[NewsRecord, set[str]], bool] | None = None,
    research_snapshot_id: str | None = None, research_only: bool = False,
    research_upper: datetime | None = None,
    reranker: Reranker | None = None, strict_rerank: bool = False,
    select_citation_evidence: bool = False, exact_sec_filing: bool = False,
    tuning: EvidenceTuning | None = None,
) -> RetrievalResult:
    if tuning is None:
        tuning = tuning_for(provider)
    upper = visibility_upper(as_of if variant != "baseline" else None, now or datetime.now(UTC))
    if research_upper is not None:
        upper = min(upper, research_upper)
    with store.connection() as db:
        db.execute("BEGIN")
        if (variant == "demo" and provider is None and topic is None and not stock_only
            and stock_filter is None and research_snapshot_id is None and not research_only
            and not exact_sec_filing):
            result = _persistent_keyword(db, query, upper, limit)
            if result is not None:
                return result
        records, exact_match = _query_records(
            db, upper, topic, query, research_snapshot_id=research_snapshot_id,
            research_only=research_only, exact_sec_filing=exact_sec_filing and variant == "demo",
        )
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
        keep_matches = stock_filter is not None or exact_match
        matched = sorted(records.keys() - set(keyword)) if keep_matches else []
        if provider is None or variant != "demo":
            return RetrievalResult(_top(records, keyword + matched, limit, variant != "baseline"),
                                   "keyword")
        choose_evidence = select_citation_evidence and strategy == "body" and reranker is None
        query_vector = cache(partial(provider.embed_query, query)) if choose_evidence else None
        minimum = min(tuning.vector_min_score, tuning.selection_min_score,
                      tuning.candidate_min_score) if choose_evidence else tuning.vector_min_score
        rank_vectors = tuning.vector_ranker or vector_rank
        vector = rank_vectors(db, set(records), provider, query, strategy=strategy,
                              min_score=minimum, query_vector=query_vector)
        if vector is None:
            return RetrievalResult(_top(records, keyword + matched, limit, True), "keyword")
        ranking_hits = [hit for hit in vector if hit.score >= tuning.vector_min_score]
        best = _best_passages(ranking_hits)
        ranked = list(dict.fromkeys(_merge(keyword, list(best)) + matched))
        use_reranker = reranker is not None and 0 < limit <= RERANK_CANDIDATES
        candidate_limit = RERANK_CANDIDATES if use_reranker else limit
        hits = _top(records, ranked, candidate_limit, True)
        candidates = None
        if choose_evidence:
            summaries = rank_vectors(
                db, {hit.id for hit in hits}, provider, query, strategy="summary",
                min_score=-1.0, query_vector=query_vector,
            )
            if summaries is not None:
                baseline = citation_candidates(hits, vector, min_score=tuning.selection_min_score)
                best = choose_passages(baseline, summaries, best)
                candidates = baseline
                # 評測放寬候選時另算一份回傳，選證據仍用預設候選，線上引文才不受實驗影響。
                widened = (tuning.candidate_max_per_article != CITATION_MAX_PER_ARTICLE
                           or tuning.candidate_min_score != tuning.selection_min_score)
                if widened:
                    candidates = citation_candidates(
                        hits, vector, max_per_article=tuning.candidate_max_per_article,
                        min_score=tuning.candidate_min_score,
                    )
        passages = read_passages(db, hits, best, provider.profile_key, strategy)
    # 模型推論耗時可能較長，先釋放 SQLite 的讀取交易。
    if use_reranker:
        return _rerank_hits(query, hits, passages, limit, reranker, strict_rerank)
    return RetrievalResult(
        hits, "hybrid", passages, candidates, vector if tuning.include_dense_hits else None,
    )
