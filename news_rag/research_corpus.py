import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from news_rag.models import NewsRecord, StockRef, canonical_url
from news_rag.store import NewsStore

EventType = Literal["model_pricing", "compute_procurement", "export_controls", "other"]
Relation = Literal["direct", "supplier", "customer", "competitor", "theme"]
SNAPSHOT_FILES = ("news.jsonl", "event-links.jsonl", "coverage.json")


class ResearchRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResearchDocument(ResearchRow):
    record: NewsRecord
    available_at: AwareDatetime | None = None
    ingested_at: AwareDatetime | None = None
    source_key: str | None = None
    availability_evidence: str | None = None
    related_urls: list[str] = Field(default_factory=list)
    rights: Literal["link", "summary", "body"] = "summary"
    event_type: EventType = "other"

    @model_validator(mode="after")
    def validate_version(self):
        if self.available_at is not None and self.available_at < self.record.visible_at:
            raise ValueError("可用時間早於文件公開")
        if (self.available_at and self.ingested_at and not self.availability_evidence
            and self.available_at < self.ingested_at):
            raise ValueError("即時文件的可用時間早於系統收到文件")
        for url in self.related_urls:
            canonical_url(url)
        return self

    @property
    def visible_at(self) -> datetime:
        return self.available_at or self.record.visible_at

    def restricted(self):
        if self.rights == "body":
            return self
        fields = {"body": None}
        if self.rights == "link":
            fields["summary"] = "請參閱原始連結。"
        return self.model_copy(update={"record": self.record.model_copy(update=fields)})


class EventStockLink(ResearchRow):
    event_id: str
    news_id: str
    stock: StockRef
    security_id: str | None = None
    relation: Relation
    verified_at: AwareDatetime | None = None
    effective_from: date | None = None
    effective_until: date | None = None
    evidence_url: str
    quote: str | None = None

    _validate_url = field_validator("evidence_url")(canonical_url)

    def applies_on(self, day: date) -> bool:
        return (self.effective_from is None or self.effective_from <= day) and (
            self.effective_until is None or day <= self.effective_until
        )


class CorpusManifest(ResearchRow):
    schema_version: Literal[1] = 1
    start: date
    end: date
    universe_version: str = Field(min_length=1)
    source_cursors: dict[str, str]
    hashes: dict[str, str]
    availability_policy: Literal["source-evidence-v1"] = "source-evidence-v1"

    @property
    def snapshot_id(self) -> str:
        return digest(json_bytes(self.model_dump(mode="json")))


@dataclass(frozen=True)
class CorpusImportResult:
    snapshot_id: str
    inserted: bool
    documents: int
    links: int


@dataclass(frozen=True)
class CorpusRead:
    documents: list[ResearchDocument]
    links: list[EventStockLink]


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def jsonl_bytes(rows: Iterable[BaseModel]) -> bytes:
    return b"".join(json_bytes(row.model_dump(mode="json")) for row in rows)


def _validate_entries(documents, links) -> None:
    by_id = {row.record.id: row for row in documents}
    if len(by_id) != len(documents):
        raise ValueError("快照的新聞版本 ID 重複")
    for link in links:
        doc = by_id.get(link.news_id)
        if doc is None or doc.record.event_id != link.event_id:
            raise ValueError("股票關聯的新聞版本與事件不一致")
        if doc.rights == "link" and link.quote:
            raise ValueError("連結授權來源不可保存引文")
        if link.effective_from and link.effective_until and (
            link.effective_until < link.effective_from
        ):
            raise ValueError("股票關聯的有效期間無效")


def import_research_news(store: NewsStore, manifest: Path) -> CorpusImportResult:
    metadata = CorpusManifest.model_validate_json(manifest.read_bytes())
    if metadata.start > metadata.end or set(metadata.hashes) != set(SNAPSHOT_FILES):
        raise ValueError("快照清單無效")
    payloads = {name: (manifest.parent / name).read_bytes() for name in SNAPSHOT_FILES}
    if {name: digest(data) for name, data in payloads.items()} != metadata.hashes:
        raise ValueError("快照檔案雜湊不符")
    documents = [
        ResearchDocument.model_validate_json(line.decode()).restricted()
        for line in payloads["news.jsonl"].splitlines() if line
    ]
    links = [
        EventStockLink.model_validate_json(line.decode())
        for line in payloads["event-links.jsonl"].splitlines() if line
    ]
    _validate_entries(documents, links)
    key = metadata.snapshot_id
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        inserted = db.execute(
            "INSERT OR IGNORE INTO research_snapshots VALUES (?, ?)",
            (key, metadata.model_dump_json()),
        ).rowcount == 1
        if inserted:
            db.executemany(
                "INSERT INTO research_documents VALUES (?, ?, ?, ?)",
                [(key, row.record.id, _utc(row.visible_at), row.model_dump_json())
                 for row in documents],
            )
            db.executemany(
                "INSERT INTO research_links VALUES (?, ?, ?)",
                [(key, row.news_id, row.model_dump_json()) for row in links],
            )
            db.execute(
                "INSERT INTO current_research_snapshot VALUES (1, ?) "
                "ON CONFLICT(slot) DO UPDATE SET id = excluded.id", (key,),
            )
    return CorpusImportResult(key, inserted, len(documents), len(links))


def _utc(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("截止時間必須包含時區")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def current_corpus_id(store: NewsStore) -> str | None:
    with store.connection() as db:
        row = db.execute("SELECT id FROM current_research_snapshot").fetchone()
    return row[0] if row else None


def visible_research_records(db, upper: datetime, snapshot_id: str | None = None):
    rows = db.execute(
        """WITH versions AS (
             SELECT payload, row_number() OVER (
               PARTITION BY coalesce(json_extract(payload, '$.source_key'),
                                     json_extract(payload, '$.record.url'))
               ORDER BY available_at DESC, news_id DESC
             ) AS version
             FROM research_documents
             WHERE snapshot_id = coalesce(?, (SELECT id FROM current_research_snapshot))
               AND available_at < ?
           ) SELECT payload FROM versions WHERE version = 1""",
        (snapshot_id, _utc(upper)),
    )
    return [ResearchDocument.model_validate_json(row[0]).record for row in rows]


def read_research_news(
    store: NewsStore, snapshot_id: str, *, upper: datetime, include_history: bool = False,
) -> CorpusRead:
    with store.connection() as db:
        if not db.execute(
            "SELECT 1 FROM research_snapshots WHERE id = ?", (snapshot_id,),
        ).fetchone():
            raise ValueError("查無新聞快照")
        documents = [ResearchDocument.model_validate_json(row[0]) for row in db.execute(
            """SELECT payload FROM research_documents WHERE snapshot_id = ? AND available_at < ?
               ORDER BY available_at, news_id""", (snapshot_id, _utc(upper)),
        )]
        links = [EventStockLink.model_validate_json(row[0]) for row in db.execute(
            """SELECT l.payload FROM research_links l
               JOIN research_documents d USING (snapshot_id, news_id)
               WHERE snapshot_id = ? AND d.available_at < ? ORDER BY d.news_id, l.payload""",
            (snapshot_id, _utc(upper)),
        )]
    if not include_history:
        latest = {doc.source_key or doc.record.url: doc for doc in documents}
        documents = list(latest.values())
    ids = {doc.record.id for doc in documents}
    eligible = [link for link in links if (
        link.news_id in ids and link.verified_at is not None and link.verified_at < upper
    )]
    return CorpusRead(documents, eligible)
