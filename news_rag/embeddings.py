import argparse
import json
import logging
import math
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Literal, Protocol

from news_rag.chunking import CHUNK_RULES, chunk_body
from news_rag.store import NewsStore

logger = logging.getLogger(__name__)
INDEX_SQL = """
CREATE TABLE IF NOT EXISTS news_passage_meta (
    profile TEXT NOT NULL,
    strategy TEXT NOT NULL,
    digest TEXT NOT NULL,
    counts TEXT NOT NULL,
    PRIMARY KEY(profile, strategy)
);
CREATE TABLE IF NOT EXISTS news_passage_vectors (
    profile TEXT NOT NULL,
    strategy TEXT NOT NULL,
    id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    start INTEGER,
    end INTEGER,
    vector TEXT NOT NULL,
    PRIMARY KEY(profile, strategy, id, ordinal),
    CHECK ((ordinal = -1 AND start IS NULL AND end IS NULL)
           OR (ordinal >= 0 AND start IS NOT NULL AND end IS NOT NULL
               AND end > start AND start >= 0))
);
"""

IndexStrategy = Literal["summary", "body"]
CorpusRow = tuple[str, str, str, str | None]


@dataclass(frozen=True)
class VectorHit:
    id: str
    ordinal: int | None
    score: float
    start: int | None
    end: int | None


@dataclass(frozen=True)
class _Passage:
    id: str
    ordinal: int
    start: int | None
    end: int | None
    text: str


@dataclass(frozen=True)
class PassagePlan:
    digest: str
    passages: list[_Passage]
    counts: dict[str, int]


class EmbeddingProvider(Protocol):
    profile_key: str

    def count_tokens(self, text: str) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


ModelFamily = Literal["e5", "bge-m3"]
MODEL_FAMILIES: tuple[ModelFamily, ...] = ("e5", "bge-m3")
DEFAULT_MODEL_FAMILY: ModelFamily = "bge-m3"
BGE_BATCH = 16
BGE_MAX_TOKENS = 8192


@dataclass(frozen=True)
class ScoreThresholds:
    ranking: float
    evidence: float


THRESHOLDS: dict[ModelFamily, ScoreThresholds] = {
    # 兩個模型的 cosine 分布不同：e5 的分數擠在 0.8～0.9，bge-m3 散得較開。
    # bge-m3 在 2026-11-30 三套題組上 0.40 與 0.50 結果相同、0.60 開始掉題，取中間值。
    "e5": ScoreThresholds(ranking=0.82, evidence=0.80),
    "bge-m3": ScoreThresholds(ranking=0.45, evidence=0.43),
}


def add_model_family_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default=DEFAULT_MODEL_FAMILY,
                        help="向量模型種類，決定前綴、池化方式與相似度門檻")


class _SentenceModel:
    # e5 依官方用法加 query／passage 前綴並平均池化，SentenceTransformer 設定檔已描述池化。
    query_prefix, passage_prefix = "query: ", "passage: "

    def __init__(self, model_dir: Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_dir), local_files_only=True)
        self.tokenizer = self.model.tokenizer
        self.dimension = self.model.get_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, show_progress_bar=False).tolist()


class _ClsModel:
    # bge-m3 的 dense 向量取 [CLS]、不加前綴；本機快照沒有 SentenceTransformer 設定檔，
    # 交給 SentenceTransformer 會默默改用平均池化，所以直接用 transformers。
    query_prefix = passage_prefix = ""

    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        self.model = self.model.to(self.device).eval()
        self.dimension = self.model.config.hidden_size

    def encode(self, texts: list[str]) -> list[list[float]]:
        # 依長度分批可減少 padding 的計算量，最後還原原本順序。
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors: list[list[float]] = [[] for _ in texts]
        for start in range(0, len(order), BGE_BATCH):
            batch = order[start:start + BGE_BATCH]
            tokens = self.tokenizer(
                [texts[index] for index in batch], padding=True, truncation=True,
                max_length=BGE_MAX_TOKENS, return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state[:, 0]
            for index, vector in zip(batch, hidden.tolist(), strict=True):
                vectors[index] = vector
        return vectors


class LocalEmbedding:
    def __init__(self, model_dir: Path, family: ModelFamily = DEFAULT_MODEL_FAMILY):
        if family not in THRESHOLDS:
            raise ValueError(f"不支援的向量模型種類：{family}")
        self.family = family
        self.thresholds = THRESHOLDS[family]
        self.backend = _SentenceModel(model_dir) if family == "e5" else _ClsModel(model_dir)
        files = sorted(path for path in model_dir.rglob("*") if path.is_file())
        digest = sha256()
        for path in files:
            digest.update(path.relative_to(model_dir).as_posix().encode())
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
        # e5 沿用舊的 profile 名稱，既有索引不必重建；換模型種類時名稱不同，舊索引自然視為缺失。
        self.profile_key = f"{family}-v1:{digest.hexdigest()}:{self.backend.dimension}"

    def count_tokens(self, text: str) -> int:
        tokens = self.backend.tokenizer(text, add_special_tokens=True, truncation=False)
        return len(tokens["input_ids"])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.backend.encode([f"{self.backend.passage_prefix}{text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.backend.encode([f"{self.backend.query_prefix}{text}"])[0]


def _corpus(db: sqlite3.Connection, strategy: IndexStrategy) -> tuple[str, list[CorpusRow]]:
    body = "json_extract(record, '$.body')" if strategy == "body" else "NULL"
    rows = [(row["id"], row["title"], row["summary"], row["body"]) for row in db.execute(
        f"""SELECT f.id, f.title,
                   CASE WHEN {body} IS NULL THEN f.summary ELSE '' END AS summary, {body} AS body
            FROM news_fts f JOIN news n ON n.id = f.id ORDER BY f.id"""
    )]
    research = {}
    for row in db.execute(
        """SELECT news_id, json_extract(payload, '$.record.title') AS title,
                  json_extract(payload, '$.record.summary') AS summary,
                  json_extract(payload, '$.record.body') AS body
           FROM research_documents JOIN current_research_snapshot AS c ON snapshot_id = c.id""",
    ):
        key, title, summary, text = row
        text = text if strategy == "body" else None
        research[key] = (key, title, "" if text is not None else summary, text)
    rows = sorted(({row[0]: row for row in rows} | research).values())
    return sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(), rows


def _snapshot(profile: str, strategy: IndexStrategy) -> tuple[str, str]:
    return profile, CHUNK_RULES if strategy == "body" else "summary-v1"


def _index_passages(
    rows: list[CorpusRow], count_tokens: Callable[[str], int],
) -> tuple[list[_Passage], dict[str, int]]:
    passages = []
    counts = {}
    for key, title, summary, body in rows:
        chunks = chunk_body(title, body, count_tokens) if body is not None else []
        counts[key] = len(chunks)
        if chunks:
            passages.extend(
                _Passage(key, chunk.ordinal, chunk.start, chunk.end, chunk.text) for chunk in chunks
            )
        else:
            passages.append(_Passage(key, -1, None, None, f"{title}\n{summary}"))
    return passages, counts


def freeze_passages(
    digest: str, rows: list[CorpusRow], count_tokens: Callable[[str], int],
) -> PassagePlan:
    passages, counts = _index_passages(rows, count_tokens)
    return PassagePlan(digest, passages, counts)


def _enable_vec(db: sqlite3.Connection) -> None:
    import sqlite_vec

    try:
        db.enable_load_extension(True)
    except AttributeError as exc:
        # 編譯時沒開擴充支援的 Python 沒有這個方法，要退回全文搜尋而不是讓 API 回 500。
        raise RuntimeError("這個 Python 的 SQLite 不支援載入擴充") from exc
    try:
        sqlite_vec.load(db)
    finally:
        # 只在載入 sqlite-vec 的瞬間開放擴充，避免之後的查詢能載入任意擴充。
        db.enable_load_extension(False)


def _encode(vector: Sequence[float]) -> bytes:
    import sqlite_vec

    return sqlite_vec.serialize_float32(unit_vector(vector))


def unit_vector(vector: Sequence[float]) -> list[float]:
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("向量含非有限數值")
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("向量長度必須是有限正數")
    return [value / norm for value in vector]


def rebuild_vectors(
    store: NewsStore, provider: EmbeddingProvider, *, strategy: IndexStrategy = "body",
    passage_plan: PassagePlan | None = None,
) -> int:
    with store.connection() as db:
        original_digest, rows = _corpus(db, strategy)
    if passage_plan is None:
        passage_plan = freeze_passages(original_digest, rows, provider.count_tokens)
    if passage_plan.digest != original_digest:
        raise ValueError("凍結段落與目前語料不符")
    passages, counts = passage_plan.passages, passage_plan.counts
    vectors = provider.embed_documents([passage.text for passage in passages]) if passages else []
    if len(passages) != len(vectors) or len({len(vector) for vector in vectors}) > 1:
        raise ValueError("向量筆數或維度與語料不符")
    snapshot = _snapshot(provider.profile_key, strategy)
    encoded = [
        (*snapshot, passage.id, passage.ordinal, passage.start, passage.end, _encode(vector))
        for passage, vector in zip(passages, vectors, strict=True)
    ]
    with store.connection() as db:
        db.executescript(INDEX_SQL)
        db.execute("BEGIN IMMEDIATE")
        if _corpus(db, strategy)[0] != original_digest:
            raise ValueError("建立向量期間語料已變更，請重試")
        db.execute("DELETE FROM news_passage_vectors WHERE profile = ? AND strategy = ?", snapshot)
        db.executemany("INSERT INTO news_passage_vectors VALUES (?, ?, ?, ?, ?, ?, ?)", encoded)
        db.execute("INSERT OR REPLACE INTO news_passage_meta VALUES (?, ?, ?, ?)",
                   (*snapshot, original_digest, json.dumps(counts)))
    return len(encoded)


def _search_rows(
    db: sqlite3.Connection, allowed: set[str], snapshot: tuple[str, str], counts: dict[str, int],
    query_blob: bytes,
) -> list[sqlite3.Row]:
    # 分數在 SQLite 內由 sqlite-vec 計算，只讀回位置與分數，不把整庫向量搬進 Python。
    rows = list(db.execute(
        """SELECT id, ordinal, start, end, 1.0 - vec_distance_cosine(vector, ?) AS score
           FROM news_passage_vectors
           WHERE profile = ? AND strategy = ?
             AND id IN (SELECT value FROM json_each(?)) ORDER BY id, ordinal""",
        (query_blob, *snapshot, json.dumps(sorted(allowed))),
    ))
    expected = [(key, ordinal) for key in sorted(allowed)
                for ordinal in (range(counts[key]) if counts[key] else (-1,))]
    if [(row["id"], row["ordinal"]) for row in rows] != expected:
        raise ValueError("向量索引遺漏合格的新聞片段")
    return rows


def _semantic_scores(rows: list[sqlite3.Row], min_score: float = 0.82) -> list[VectorHit]:
    hits = []
    for row in rows:
        cosine = row["score"]
        # E5 的控制題與標註題分數分布相近，保留經固定題組驗證的門檻。
        if cosine >= min_score:
            ordinal = row["ordinal"]
            hits.append(VectorHit(row["id"], None if ordinal == -1 else ordinal, cosine,
                                  row["start"], row["end"]))
    return sorted(hits, key=lambda hit: (-hit.score, hit.id, hit.ordinal or 0))


def _validate_offsets(rows: list[sqlite3.Row], corpus: list[CorpusRow]) -> None:
    lengths = {key: len(body) for key, _, _, body in corpus if body is not None}
    previous_ends: dict[str, int] = {}
    for row in rows:
        if row["ordinal"] == -1:
            continue
        key, start, end = row["id"], row["start"], row["end"]
        if not (isinstance(start, int) and isinstance(end, int)
                and previous_ends.get(key, 0) <= start < end <= lengths.get(key, 0)):
            raise ValueError("向量索引的片段位置超出正文")
        previous_ends[key] = end


def vector_rank(
    db: sqlite3.Connection, allowed: set[str], provider: EmbeddingProvider, query: str,
    *, strategy: IndexStrategy = "body", min_score: float = 0.82,
    query_vector: Callable[[], list[float]] | None = None,
) -> list[VectorHit] | None:
    try:
        snapshot = _snapshot(provider.profile_key, strategy)
        indexed = db.execute(
            "SELECT digest, counts FROM news_passage_meta WHERE profile = ? AND strategy = ?",
            snapshot,
        ).fetchone()
        if indexed is None:
            return None
        if db.execute(
            """SELECT 1 FROM news_passage_vectors
               WHERE profile = ? AND strategy = ? AND typeof(vector) != 'blob' LIMIT 1""",
            snapshot,
        ).fetchone():
            # 舊版以 JSON 文字存向量，視同過期索引，重建前先用全文搜尋。
            return None
        digest, corpus = _corpus(db, strategy)
        if indexed["digest"] != digest:
            return None
        if not allowed:
            return []
        _enable_vec(db)
        vector = provider.embed_query(query) if query_vector is None else query_vector()
        rows = _search_rows(db, allowed, snapshot, json.loads(indexed["counts"]), _encode(vector))
        _validate_offsets(rows, corpus)
        return _semantic_scores(rows, min_score)
    except (
        ImportError, sqlite3.Error, KeyError, ValueError, TypeError, OSError, RuntimeError,
    ) as exc:
        logger.info("向量索引不可用，改用全文搜尋：%s", type(exc).__name__)
        return None


def neighbor_span(
    db: sqlite3.Connection, profile: str, strategy: IndexStrategy, hit: VectorHit,
) -> tuple[int, int]:
    if hit.ordinal is None:
        raise ValueError("摘要向量沒有正文位置")
    row = db.execute(
        """SELECT min(start), max(end) FROM news_passage_vectors
           WHERE profile = ? AND strategy = ? AND id = ? AND ordinal BETWEEN ? AND ?""",
        (*_snapshot(profile, strategy), hit.id, max(0, hit.ordinal - 1), hit.ordinal + 1),
    ).fetchone()
    return row[0], row[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="重建 AI 新聞向量索引")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--strategy", choices=("summary", "body"), default="body")
    add_model_family_argument(parser)
    args = parser.parse_args()
    count = rebuild_vectors(
        NewsStore(args.db), LocalEmbedding(args.model_dir, family=args.model_family),
        strategy=args.strategy,
    )
    print(json.dumps({"indexed": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
