from dataclasses import dataclass

from news_rag.embeddings import VectorHit
from news_rag.models import NewsRecord
from news_rag.reranking import Reranker, rerank_order
from news_rag.retrieval import RetrievalResult


@dataclass(frozen=True)
class ChunkCandidate:
    news_id: str
    ordinal: int
    start: int
    end: int
    text: str
    e5_score: float


def _body_chunk(article: NewsRecord, hit: VectorHit) -> ChunkCandidate | None:
    start, end, ordinal = hit.start, hit.end, hit.ordinal
    if (hit.id != article.id or article.body is None or ordinal is None or ordinal < 0
            or start is None or end is None or not 0 <= start < end <= len(article.body)):
        return None
    return ChunkCandidate(article.id, ordinal, start, end, article.body[start:end], hit.score)


def selected_chunks(baseline: RetrievalResult) -> list[ChunkCandidate]:
    by_article = baseline.citation_candidates or {}
    chunks = [
        (rank, chunk)
        for rank, article in enumerate(baseline.hits)
        for hit in by_article.get(article.id, ())
        if (chunk := _body_chunk(article, hit)) is not None
    ]
    chunks.sort(key=lambda item: (-item[1].e5_score, item[0], item[1].ordinal))
    return [chunk for _, chunk in chunks]


def rerank_chunks(
    query: str, candidates: list[ChunkCandidate], reranker: Reranker,
) -> list[ChunkCandidate]:
    order = rerank_order(reranker, query, [chunk.text for chunk in candidates], strict=True)
    return [candidates[index] for index in order]
