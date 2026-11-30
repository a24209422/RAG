from types import SimpleNamespace

import pytest

from news_rag.embeddings import VectorHit
from news_rag.retrieval import RetrievalResult


def test_passage_rerank_orders_chunks_across_documents():
    from news_rag.passage_reranking import rerank_chunks, selected_chunks

    articles = [SimpleNamespace(id="a", body="aa BB"), SimpleNamespace(id="b", body="cc"),
                SimpleNamespace(id="c", body=None)]
    baseline = RetrievalResult(articles, "hybrid", {}, {
        "a": (VectorHit("a", 1, .9, 3, 5), VectorHit("a", 0, .9, 0, 2),
              VectorHit("a", 2, .99, 0, 20), VectorHit("b", 0, .99, 0, 2)),
        "b": (VectorHit("b", 0, .9, 0, 2), VectorHit("b", None, .99, 0, 2)),
        "c": (VectorHit("c", 0, .99, 0, 2),),
    })

    def score(query, texts):
        assert query == "問題"
        assert texts == ["aa", "BB", "cc"]
        return [.2, .2, .9]

    chunks = selected_chunks(baseline)
    assert [(c.news_id, c.ordinal, c.start, c.end) for c in chunks] == [
        ("a", 0, 0, 2), ("a", 1, 3, 5), ("b", 0, 0, 2),
    ]
    scorer = SimpleNamespace(score=score)
    assert rerank_chunks("問題", chunks, scorer) == [chunks[2], *chunks[:2]]
    assert rerank_chunks("問題", chunks[:1], None) == chunks[:1]
    assert rerank_chunks("問題", [], None) == []


@pytest.mark.parametrize("scores", [[1], [1, float("nan")], [1, float("inf")], RuntimeError()])
def test_passage_rerank_rejects_bad_scores(scores):
    from news_rag.passage_reranking import ChunkCandidate, rerank_chunks

    def score(query, texts):
        if isinstance(scores, Exception):
            raise scores
        return scores

    chunks = [ChunkCandidate("a", i, i, i + 1, text, .9) for i, text in enumerate("AB")]
    with pytest.raises(ValueError, match="重排失敗"):
        rerank_chunks("問題", chunks, SimpleNamespace(score=score))
