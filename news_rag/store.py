import sqlite3
from contextlib import contextmanager
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    visible_at TEXT NOT NULL,
    record TEXT NOT NULL,
    UNIQUE (url, visible_at)
);
CREATE TABLE IF NOT EXISTS news_topics (
    id TEXT NOT NULL REFERENCES news(id),
    topic TEXT NOT NULL,
    PRIMARY KEY (id, topic)
);
CREATE INDEX IF NOT EXISTS news_visible_time ON news(visible_at);
CREATE VIRTUAL TABLE IF NOT EXISTS news_fts USING fts5(
    id UNINDEXED, title, summary, aliases, tokenize='trigram'
);
CREATE TABLE IF NOT EXISTS market_batches (
    market TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (market, batch_id)
);
CREATE TABLE IF NOT EXISTS current_market_batches (
    market TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    FOREIGN KEY (market, batch_id) REFERENCES market_batches(market, batch_id)
);
CREATE TABLE IF NOT EXISTS research_snapshots (
    id TEXT PRIMARY KEY,
    manifest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_documents (
    snapshot_id TEXT NOT NULL REFERENCES research_snapshots(id),
    news_id TEXT NOT NULL,
    available_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, news_id)
);
CREATE TABLE IF NOT EXISTS research_links (
    snapshot_id TEXT NOT NULL,
    news_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, news_id, payload),
    FOREIGN KEY (snapshot_id, news_id) REFERENCES research_documents(snapshot_id, news_id)
);
CREATE TABLE IF NOT EXISTS current_research_snapshot (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    id TEXT NOT NULL REFERENCES research_snapshots(id)
);
CREATE TABLE IF NOT EXISTS figures (
    id TEXT PRIMARY KEY,
    news_id TEXT NOT NULL REFERENCES news(id),
    kind TEXT NOT NULL CHECK (kind IN ('photo','chart')),
    source_id TEXT NOT NULL,
    page INTEGER,
    period TEXT,
    sha256 TEXT NOT NULL,
    text TEXT NOT NULL,
    credit TEXT NOT NULL,
    source_url TEXT NOT NULL,
    ocr_text TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS figure_vectors (
    figure_id TEXT PRIMARY KEY REFERENCES figures(id) ON DELETE CASCADE,
    profile_key TEXT NOT NULL,
    vector BLOB NOT NULL
);
"""


class MissingDatabaseError(Exception):
    def __init__(self, path: Path):
        super().__init__(f"找不到資料庫：{path}")
        self.path = path


class NewsStore:
    def __init__(self, path: Path, *, create: bool = True):
        self.path = path
        self.create = create

    @contextmanager
    def connection(self):
        if self.create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            # sqlite3.connect 遇到不存在的檔案會直接建立，路徑打錯就變成默默查空資料庫。
            raise MissingDatabaseError(self.path)
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
            # CREATE TABLE IF NOT EXISTS 不會幫舊資料庫補欄位；沒有遷移機制，就在建表後檢查
            columns = {row["name"] for row in db.execute("PRAGMA table_info(figures)")}
            if "ocr_text" not in columns:
                db.execute("ALTER TABLE figures ADD COLUMN ocr_text TEXT NOT NULL DEFAULT ''")
            with db:
                yield db
        finally:
            db.close()
