import re
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from news_rag.embeddings import IndexStrategy, VectorHit, neighbor_span
from news_rag.models import NewsRecord, StockRef
from news_rag.research_sources import Universe

_CJK = re.compile(r"[\u3400-\u9fff]")
CITATION_MAX_PER_ARTICLE = 3


@dataclass(frozen=True)
class PassageEvidence:
    match: str
    context: str
    start: int
    end: int


def read_passages(
    db: sqlite3.Connection,
    hits: list[NewsRecord],
    best: dict[str, VectorHit],
    profile: str,
    strategy: IndexStrategy,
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
            article.body[item.start : item.end],
            article.body[start:end],
            item.start,
            item.end,
        )
    return passages


def citation_candidates(
    hits: list[NewsRecord], scores: list[VectorHit], *,
    max_per_article: int = CITATION_MAX_PER_ARTICLE, min_score: float = 0.80,
) -> dict[str, tuple[VectorHit, ...]]:
    selected = {item.id for item in hits}
    grouped: dict[str, list[VectorHit]] = defaultdict(list)
    for score in scores:
        if (score.id in selected and score.start is not None and score.score >= min_score
            and len(grouped[score.id]) < max_per_article):
            grouped[score.id].append(score)
    return {key: tuple(passages) for key, passages in grouped.items()}


def choose_passages(
    candidates: dict[str, tuple[VectorHit, ...]],
    summaries: list[VectorHit],
    best: dict[str, VectorHit],
) -> dict[str, VectorHit]:
    scores = {item.id: item.score for item in summaries}
    chosen = {}
    for key, chunks in candidates.items():
        if key not in scores:
            if key in best:
                chosen[key] = best[key]
        elif chunks[0].score >= scores[key]:
            chosen[key] = chunks[0]
    return chosen


@cache
def _research_issuers() -> tuple[tuple[StockRef, re.Pattern[str]], ...]:
    path = Path(__file__).resolve().parents[1] / "data/news/ai-research-universe.json"
    universe = Universe.model_validate_json(path.read_bytes())
    return tuple(
        (issuer.stock, re.compile(rf"(?<![a-z0-9]){re.escape(name.casefold())}(?![a-z0-9])"))
        for issuer in universe.securities
        for name in (issuer.stock.symbol, issuer.name, *issuer.aliases)
        if name
    )


def cross_language_order(
    query: str, articles: list[NewsRecord], chunks: dict[str, tuple[VectorHit, ...]],
) -> list[NewsRecord]:
    normalized = unicodedata.normalize("NFKC", query).casefold()
    language = "zh" if _CJK.search(normalized) else "en"
    issuers = {stock for stock, alias in _research_issuers() if alias.search(normalized)}
    if len(issuers) != 1:
        return articles
    matches = [item for item in articles if len(item.stocks) == 1 and item.stocks[0] in issuers]
    scores = {item.id: 1 / (60 + rank) for rank, item in enumerate(articles, start=1)}
    cross_language = sorted(
        (item for item in matches if item.language != language and chunks.get(item.id)),
        key=lambda item: (-chunks[item.id][0].score, item.id),
    )
    for rank, item in enumerate(cross_language, start=1):
        scores[item.id] += 0.5 / (60 + rank)
    return sorted(articles, key=lambda item: -scores[item.id])
