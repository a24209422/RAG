import math
import random
import struct
import sys
from hashlib import sha256
from pathlib import Path

import pytest


class RandomEncoder:
    profile_key = "random-8"

    def __init__(self, dimensions=8):
        self.dimensions = dimensions

    def count_tokens(self, text):
        return len(text) + 2

    def _vector(self, text):
        generator = random.Random(sha256(text.encode()).digest())
        return [generator.uniform(-1, 1) for _ in range(self.dimensions)]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector("query:" + text)


@pytest.fixture
def store(tmp_path):
    from news_rag.import_news import import_jsonl
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    for name in ("seed", "update"):
        import_jsonl(store, Path(f"data/news/{name}.jsonl"))
    return store


def _ids(store):
    with store.connection() as db:
        return {row[0] for row in db.execute("SELECT id FROM news")}


def _rank(store, provider, query="AI 供應鏈"):
    from news_rag.embeddings import vector_rank

    with store.connection() as db:
        return vector_rank(db, _ids(store), provider, query, min_score=-1.0)


def test_vectors_are_stored_as_float32_blobs(store):
    from news_rag.embeddings import rebuild_vectors

    rebuild_vectors(store, RandomEncoder())
    with store.connection() as db:
        rows = db.execute("SELECT typeof(vector), length(vector) FROM news_passage_vectors")
        assert {tuple(row) for row in rows} == {("blob", 8 * 4)}


def test_sqlite_scores_match_python_cosine(store):
    from news_rag.embeddings import rebuild_vectors, unit_vector

    provider = RandomEncoder()
    rebuild_vectors(store, provider)
    query = unit_vector(provider.embed_query("AI 供應鏈"))
    with store.connection() as db:
        stored = {(row[0], row[1]): struct.unpack("8f", row[2]) for row in db.execute(
            "SELECT id, ordinal, vector FROM news_passage_vectors",
        )}
    expected = sorted(
        ((key, None if ordinal == -1 else ordinal,
          math.fsum(a * b for a, b in zip(query, vector, strict=True)))
         for (key, ordinal), vector in stored.items()),
        key=lambda item: (-item[2], item[0], item[1] or 0),
    )
    hits = _rank(store, provider)
    expected_order = [(key, ordinal) for key, ordinal, _ in expected]
    assert [(hit.id, hit.ordinal) for hit in hits] == expected_order
    assert all(abs(hit.score - score) < 1e-5
               for hit, (_, _, score) in zip(hits, expected, strict=True))


def test_legacy_json_index_falls_back_to_keyword(store):
    from news_rag.embeddings import rebuild_vectors

    provider = RandomEncoder()
    rebuild_vectors(store, provider)
    with store.connection() as db:
        db.execute("UPDATE news_passage_vectors SET vector = '[0.5, 0.5]' WHERE rowid = 1")
    assert _rank(store, provider) is None


def test_missing_sqlite_vec_falls_back(store, monkeypatch):
    from news_rag.embeddings import rebuild_vectors

    provider = RandomEncoder()
    rebuild_vectors(store, provider)
    # 模擬沒有安裝 sqlite-vec：import 時找不到模組。
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    assert _rank(store, provider) is None


def test_dimension_mismatch_falls_back(store):
    from news_rag.embeddings import rebuild_vectors

    rebuild_vectors(store, RandomEncoder(8))
    mismatched = RandomEncoder(4)
    assert _rank(store, mismatched) is None


class _NoExtensions:
    # 模擬編譯時沒開 --enable-loadable-sqlite-extensions 的 Python。
    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        if name == "enable_load_extension":
            raise AttributeError(name)
        return getattr(self._db, name)


def test_python_without_extension_support_falls_back(store):
    from news_rag.embeddings import rebuild_vectors, vector_rank

    provider = RandomEncoder()
    rebuild_vectors(store, provider)
    with store.connection() as db:
        assert vector_rank(_NoExtensions(db), _ids(store), provider, "AI") is None
