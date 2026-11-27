import argparse
import json
import logging
import math
import sqlite3
from collections.abc import Sequence
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Protocol

from news_rag.store import NewsStore

logger = logging.getLogger(__name__)
INDEX_SQL = """
CREATE TABLE IF NOT EXISTS news_vector_meta (profile TEXT PRIMARY KEY, digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS news_vectors (
    profile TEXT NOT NULL,
    id TEXT NOT NULL,
    vector TEXT NOT NULL,
    PRIMARY KEY(profile, id)
);
"""


class EmbeddingProvider(Protocol):
    profile_key: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedding:
    def __init__(self, model_dir: Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_dir), local_files_only=True)
        files = sorted(path for path in model_dir.rglob("*") if path.is_file())
        digest = sha256()
        for path in files:
            digest.update(path.relative_to(model_dir).as_posix().encode())
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
        dimensions = self.model.get_embedding_dimension()
        self.profile_key = f"e5-v1:{digest.hexdigest()}:{dimensions}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(
            [f"passage: {text}" for text in texts], show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", show_progress_bar=False).tolist()


def corpus(db: sqlite3.Connection) -> tuple[str, list[tuple[str, str]]]:
    rows = [
        (row["id"], f'{row["title"]}\n{row["summary"]}')
        for row in db.execute("SELECT id, title, summary FROM news_fts ORDER BY id")
    ]
    return sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(), rows


def unit_vector(vector: Sequence[float]) -> list[float]:
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("向量含非有限數值")
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("向量長度必須是有限正數")
    return [value / norm for value in vector]


def rebuild_vectors(store: NewsStore, provider: EmbeddingProvider) -> int:
    with store.connection() as db:
        original_digest, rows = corpus(db)
    vectors = provider.embed_documents([text for _, text in rows]) if rows else []
    if len(rows) != len(vectors) or len({len(vector) for vector in vectors}) > 1:
        raise ValueError("向量筆數或維度與語料不符")
    encoded = [(provider.profile_key, key, json.dumps(unit_vector(vector)))
               for (key, _), vector in zip(rows, vectors, strict=True)]
    with store.connection() as db:
        db.executescript(INDEX_SQL)
        db.execute("BEGIN IMMEDIATE")
        if corpus(db)[0] != original_digest:
            raise ValueError("建立向量期間語料已變更，請重試")
        db.execute("DELETE FROM news_vectors WHERE profile = ?", (provider.profile_key,))
        db.executemany("INSERT INTO news_vectors VALUES (?, ?, ?)", encoded)
        db.execute("INSERT OR REPLACE INTO news_vector_meta VALUES (?, ?)",
                   (provider.profile_key, original_digest))
    return len(encoded)


def _semantic_scores(db, allowed: set[str], profile: str, query_vector: list[float]):
    stored = {row["id"]: row["vector"] for row in db.execute(
        "SELECT id, vector FROM news_vectors WHERE profile = ?", (profile,)
    )}
    if not allowed <= stored.keys():
        raise ValueError("向量索引遺漏合格的新聞版本")
    scores = []
    for key in allowed:
        vector = unit_vector(json.loads(stored[key]))
        cosine = math.fsum(a * b for a, b in zip(query_vector, vector, strict=True))
        # E5 的控制題與標註題分數分布相近，保留經固定題組驗證的門檻。
        if cosine >= 0.82:
            scores.append((-cosine, key))
    return [key for _, key in sorted(scores)]


def vector_rank(db, allowed: set[str], provider: EmbeddingProvider, query: str) -> list[str] | None:
    try:
        indexed = db.execute("SELECT digest FROM news_vector_meta WHERE profile = ?",
                             (provider.profile_key,)).fetchone()
        if indexed is None or indexed["digest"] != corpus(db)[0]:
            return None
        if not allowed:
            return []
        return _semantic_scores(db, allowed, provider.profile_key,
                                unit_vector(provider.embed_query(query)))
    except (ImportError, sqlite3.Error, ValueError, TypeError, OSError, RuntimeError) as exc:
        logger.info("向量索引不可用，改用全文搜尋：%s", type(exc).__name__)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="重建 AI 新聞向量索引")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    count = rebuild_vectors(NewsStore(args.db), LocalEmbedding(args.model_dir))
    print(json.dumps({"indexed": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
