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
"""


class NewsStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
            with db:
                yield db
        finally:
            db.close()
