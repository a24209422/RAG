import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path
from xml.etree.ElementTree import ParseError

import httpx
from pydantic import Field, model_validator

from news_rag.body_fetch import BodyFetcher
from news_rag.body_fill import fill_bodies
from news_rag.import_news import _read_batch
from news_rag.research_corpus import (
    CorpusManifest,
    EventStockLink,
    ResearchDocument,
    ResearchRow,
    _validate_entries,
    digest,
    import_research_news,
    json_bytes,
    jsonl_bytes,
)
from news_rag.research_sources import (
    TWSE_MATERIAL,
    DownloadCache,
    NativeDownload,
    SourceItem,
    Universe,
    direct_item,
    rss_news,
    sec_filings,
    tw_material,
)
from news_rag.store import NewsStore

# 同一網站兩次請求的最短間隔（秒），避免補抓正文時造成來源網站負擔。
_BODY_INTERVAL = 1.0


class ResearchCorpusConfig(ResearchRow):
    start: date
    end: date
    universe_version: str = Field(min_length=1)
    sources: dict[str, Path] = Field(default_factory=dict)
    legacy_sources: dict[str, Path] = Field(default_factory=dict)
    downloads: dict[str, NativeDownload] = Field(default_factory=dict)
    universe: Path | None = None
    cache: Path = Path(".cache/research-source")
    user_agent: str = "AI News Research"
    fetch_bodies: bool = False

    @model_validator(mode="after")
    def validate_period(self):
        source_maps = (self.sources, self.legacy_sources, self.downloads)
        names = [name for mapping in source_maps for name in mapping]
        if self.start > self.end or not names or len(names) != len(set(names)):
            raise ValueError("必須指定有效的日期範圍及來源")
        if self.universe is None and (
            self.legacy_sources or any(
                item.kind in {"sec", "twse_material"} for item in self.downloads.values()
            )
        ):
            raise ValueError("申報與既有股票新聞需要指定證券清單")
        return self


class SourceEntry(ResearchDocument):
    links: list[EventStockLink] = Field(default_factory=list)


def _source_event_key(doc: ResearchDocument) -> str:
    accession = re.match(
        r"https://www\.sec\.gov/Archives/edgar/data/\d+/(\d{18})/", doc.record.url,
    )
    return accession[1] if accession else doc.record.url


def _align_source_events(documents, links):
    curated = {}
    for doc in documents:
        if not doc.record.id.startswith(("sec-", "rss-")):
            curated[_source_event_key(doc)] = doc.record.event_id
    renamed = {}
    rows = []
    for doc in documents:
        event = curated.get(_source_event_key(doc))
        if event and doc.record.id.startswith(("sec-", "rss-")):
            renamed[doc.record.id] = event
            record = doc.record.model_copy(update={"event_id": event})
            doc = doc.model_copy(update={"record": record})
        rows.append(doc)
    return rows, [link.model_copy(update={"event_id": renamed[link.news_id]})
                  if link.news_id in renamed else link for link in links]


def _load_source(raw: bytes, config: ResearchCorpusConfig):
    counts = Counter(inserted=0, skipped=0, failed=0, unknown_availability=0)
    documents, links, errors = [], [], []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = SourceEntry.model_validate_json(line)
            doc = ResearchDocument.model_validate(entry.model_dump(exclude={"links"})).restricted()
            _validate_entries([doc], entry.links)
        except ValueError as exc:
            counts["failed"] += 1
            errors.append({"line": number, "reason": str(exc)})
            continue
        if not config.start <= date.fromisoformat(doc.record.published_at[:10]) <= config.end:
            counts["skipped"] += 1
            continue
        documents.append(doc)
        links.extend(entry.links)
        counts["inserted"] += 1
        counts["unknown_availability"] += int(doc.available_at is None)
    return documents, links, digest(raw), dict(counts) | {"errors": errors}


def _legacy(path: Path, universe: Universe, start, end):
    for _, record in _read_batch(path):
        day = date.fromisoformat(record.published_at[:10])
        if not start <= day <= end:
            continue
        items = [
            direct_item(record, security, proven=False)
            for stock in record.stocks
            if (security := universe.resolve(stock.market, stock.symbol, day)) is not None
        ]
        doc = items[0].document if items else ResearchDocument(record=record, rights="body")
        yield SourceItem(doc, [link for item in items for link in item.links])


def _downloads(cache, source, config, universe, errors):
    if source.kind == "twse_material":
        yield from tw_material(
            cache, universe, config.start, config.end, source.url or TWSE_MATERIAL,
        )
    elif source.kind == "rss":
        yield from rss_news(cache, source.url, source.publisher, config.start, config.end)
    else:
        for security in universe.securities:
            if security.stock.market != "US":
                continue
            try:
                yield from sec_filings(cache, security, config.start, config.end, errors)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                errors.append({"key": security.stock.symbol, "reason": str(exc)})


def _collect_items(items, errors):
    rows, links = [], []
    try:
        for item in items:
            rows.append(item.document)
            links.extend(item.links)
    except (httpx.HTTPError, OSError, ValueError, KeyError, ParseError) as exc:
        errors.append({"reason": str(exc)})
    return rows, links, digest(jsonl_bytes(rows)), {
        "inserted": len(rows), "failed": len(errors), "skipped": 0, "errors": errors,
        "unknown_availability": sum(row.available_at is None for row in rows),
    }


def _client(config: ResearchCorpusConfig) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": config.user_agent}, timeout=12, follow_redirects=True,
    )


def _load_all(config: ResearchCorpusConfig):
    universe = (
        Universe.model_validate_json(config.universe.read_bytes()) if config.universe else None
    )
    if universe and universe.version != config.universe_version:
        raise ValueError("設定與證券清單版本不一致")
    for name, path in config.sources.items():
        try:
            yield name, _load_source(path.read_bytes(), config)
        except (OSError, UnicodeError) as exc:
            yield name, ([], [], "", {"failed": 1, "error": type(exc).__name__})
    for name, path in config.legacy_sources.items():
        yield name, _collect_items(_legacy(path, universe, config.start, config.end), [])
    with _client(config) as client:
        cache = DownloadCache(config.cache, client)
        for name, source in config.downloads.items():
            if source.kind == "jsonl":
                try:
                    yield name, _load_source(cache.get(source.url), config)
                except (httpx.HTTPError, UnicodeError) as exc:
                    yield name, ([], [], "", {"failed": 1, "error": str(exc)})
            else:
                errors = []
                items = _downloads(cache, source, config, universe, errors)
                yield name, _collect_items(items, errors)


def prepare_research_news(
    config: ResearchCorpusConfig, *, output: Path, retry_failed_bodies: bool = False,
) -> CorpusManifest:
    sources, cursors, documents, links = {}, {}, [], []
    for name, (rows, associations, cursor, coverage) in _load_all(config):
        sources[name] = coverage
        cursors[name] = cursor
        documents.extend(rows)
        links.extend(associations)
    documents, links = _align_source_events(documents, links)
    body_failures, body_stats = [], None
    if config.fetch_bodies:
        with _client(config) as client:
            fetcher = BodyFetcher(
                DownloadCache(config.cache, client), user_agent=config.user_agent,
                failure_log=config.cache / "body-failures.json",
                retry_failed=retry_failed_bodies, min_interval=_BODY_INTERVAL,
            )
            filled = fill_bodies(documents, fetcher)
        documents, body_failures, body_stats = filled.documents, filled.failures, filled.stats
    _validate_entries(documents, links)
    unique_links = {row.model_dump_json(): row for row in links}
    event_count = len({row.record.event_id for row in documents})
    payloads = {
        "news.jsonl": jsonl_bytes(sorted(documents, key=lambda row: row.record.id)),
        "event-links.jsonl": jsonl_bytes(unique_links[key] for key in sorted(unique_links)),
        "coverage.json": json_bytes({
            "sources": sources, "documents": len(documents), "events": event_count,
            "duplicate_event_documents": len(documents) - event_count, "links": len(unique_links),
        } | ({"bodies": body_stats} if body_stats is not None else {})),
    }
    manifest = CorpusManifest(
        start=config.start, end=config.end, universe_version=config.universe_version,
        source_cursors=cursors, hashes={name: digest(data) for name, data in payloads.items()},
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    if config.fetch_bodies:
        # 失敗清單是給人討論用的報告，不列入快照雜湊；統計已寫進有雜湊的 coverage.json。
        (output / "body-failures.jsonl").write_bytes(b"".join(
            json_bytes(row) for row in sorted(body_failures, key=lambda row: row["news_id"])
        ))
    (output / "manifest.json").write_bytes(json_bytes(manifest.model_dump(mode="json")))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="整理可重跑的新聞研究快照")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--retry-failed-bodies", action="store_true",
                        help="重新抓取先前記為失敗的正文；預設沿用失敗紀錄，重建快照不連網")
    args = parser.parse_args()
    config = ResearchCorpusConfig.model_validate_json(args.config.read_bytes())
    config = config.model_copy(update={
        "sources": {name: args.config.parent / path for name, path in config.sources.items()},
        "legacy_sources": {
            name: args.config.parent / path for name, path in config.legacy_sources.items()
        },
        "universe": args.config.parent / config.universe if config.universe else None,
        "cache": args.config.parent / config.cache,
    })
    manifest = prepare_research_news(
        config, output=args.output, retry_failed_bodies=args.retry_failed_bodies,
    )
    if args.db:
        result = import_research_news(NewsStore(args.db), args.output / "manifest.json")
        print(json.dumps(asdict(result), ensure_ascii=False))
    else:
        print(manifest.snapshot_id)


if __name__ == "__main__":
    main()
