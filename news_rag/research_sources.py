import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Literal
from urllib.parse import urljoin
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import httpx
from pydantic import model_validator

from news_rag.models import NewsRecord, StockRef, canonical_url
from news_rag.research_corpus import EventStockLink, ResearchDocument, ResearchRow, digest

TWSE_MATERIAL = "https://openapi.twse.com.tw/v1/opendata/t187ap04_L"
SEC_FORMS = {"8-K", "10-Q", "10-K"}


class DownloadCache:
    def __init__(
        self, directory: Path, client: httpx.Client, *, retry_delays=(1, 2, 4),
    ):
        self.directory = directory
        self.client = client
        self.retry_delays = retry_delays

    def has(self, url: str) -> bool:
        return (self.directory / digest(url.encode())).is_file()

    def get(self, url: str) -> bytes:
        destination = self.directory / digest(url.encode())
        if destination.is_file():
            return destination.read_bytes()
        for delay in self.retry_delays:
            try:
                payload = self._get(url)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise
            except httpx.TransportError:
                pass
            else:
                break
            sleep(delay)
        else:
            payload = self._get(url)
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        try:
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return payload

    def _get(self, url: str) -> bytes:
        response = self.client.get(url)
        response.raise_for_status()
        return response.content


class Security(ResearchRow):
    stock: StockRef
    issuer_id: str
    exchange: str
    name: str
    inclusion_reason: str
    aliases: list[str] = []
    listed_from: date | None = None
    listed_until: date | None = None
    symbol_from: date | None = None
    symbol_until: date | None = None

    def active_on(self, day: date) -> bool:
        starts, ends = (self.listed_from, self.symbol_from), (self.listed_until, self.symbol_until)
        return all(value is None or value <= day for value in starts) and all(
            value is None or day <= value for value in ends
        )


class Universe(ResearchRow):
    version: str
    start: date
    end: date
    bias: str
    securities: list[Security]

    def resolve(self, market: str, alias: str, day: date) -> Security | None:
        key = alias.strip().casefold()
        choices = [row for row in self.securities if row.stock.market == market
                   and row.active_on(day) and key in {
                       text.casefold() for text in (row.stock.symbol, row.name, *row.aliases)
                   }]
        return choices[0] if len(choices) == 1 else None


@dataclass(frozen=True)
class SourceItem:
    document: ResearchDocument
    links: list[EventStockLink]


def direct_item(record: NewsRecord, security: Security, *, proven: bool) -> SourceItem:
    doc = ResearchDocument(
        record=record, available_at=record.visible_at if proven else None, rights="body",
        source_key=record.url, availability_evidence=record.url if proven else None,
    )
    link = EventStockLink(
        event_id=record.event_id, news_id=record.id, stock=security.stock, relation="direct",
        security_id=f"{security.stock.market}:{security.issuer_id}:{security.stock.symbol}",
        verified_at=record.visible_at, evidence_url=record.url,
    )
    return SourceItem(doc, [link])


_ITEM_HEADING = re.compile(r"item\s+\d+\.\d+", re.I)
_ITEM_HEADING_MAX_CHARS = 200
# Item 9.01 依規定排在最後，之後只剩附件清單與簽名欄。
_FILING_TAIL = re.compile(
    r"item\s+9\.01|signatures?$|pursuant to the requirements of the securities exchange act",
    re.I,
)


class _FilingText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraphs = []
        self.pending = []
        self.ignored = 0
        self.exhibits = set()
        # 8-K 的 Item 標題常不到 80 字，要在長度過濾前記下位置，才能切掉前面的封面勾選欄。
        self.item_start = None
        self.tail_marks = []
        self.headings = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "ix:hidden", "ix:header"}:
            self.ignored += 1
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if re.search(r"(?:exhibit|ex)[-_]?99", href, re.I):
                self.exhibits.add(href)

    def handle_endtag(self, tag):
        if tag in {"script", "style", "ix:hidden", "ix:header"}:
            self.ignored = max(self.ignored - 1, 0)
        elif tag in {"p", "div", "tr", "br"} and self.pending:
            text = " ".join(" ".join(self.pending).split())
            self.pending.clear()
            if _ITEM_HEADING.match(text):
                if self.item_start is None:
                    self.item_start = len(self.paragraphs)
                if len(text) <= _ITEM_HEADING_MAX_CHARS:
                    self.headings.add(text)
            if _FILING_TAIL.match(text):
                self.tail_marks.append(len(self.paragraphs))
            if len(text) >= 80:
                self.paragraphs.append(text)

    def handle_data(self, data):
        if not self.ignored:
            self.pending.append(data)


def _filing_excerpt(raw: bytes, form: str) -> tuple[str, str, set[str]]:
    parser = _FilingText()
    parser.feed(raw.decode("utf-8", errors="replace"))
    paragraphs = parser.paragraphs
    if form == "8-K":
        start = parser.item_start or 0
        # 目錄裡的 Item 9.01、SIGNATURES 前面只有標題，只有出現在內容之後的才是真正的結尾。
        end = next((mark for mark in parser.tail_marks if any(
            text not in parser.headings for text in paragraphs[start:mark]
        )), None)
        paragraphs = paragraphs[start:end]
    if form != "8-K":
        keywords = (
            "operating results", "operating income", "results of operations",
            "outlook", "capital expenditures", "revenue", "demand",
        )
        paragraphs = [text for text in paragraphs if any(
            term in text.casefold() for term in keywords
        )]
    body = "\n\n".join(dict.fromkeys(paragraphs))[:50_000]
    # 標題本身沒有事件內容，摘要取標題後的第一段。
    content = [text for text in paragraphs if text not in parser.headings]
    summary = content[0][:400] if content else "請參閱 SEC 申報原文。"
    return summary, body, parser.exhibits


def _sec_pages(cache: DownloadCache, cik: int, start: date, end: date):
    host = "https://data.sec.gov/submissions"
    feed = json.loads(cache.get(f"{host}/CIK{cik:010}.json"))["filings"]
    yield feed["recent"]
    for item in feed["files"]:
        if item["filingFrom"] <= end.isoformat() and item["filingTo"] >= start.isoformat():
            yield json.loads(cache.get(f"{host}/{item['name']}"))


def _sec_rows(page: dict):
    fields = "form", "filingDate", "acceptanceDateTime", "accessionNumber", "primaryDocument"
    return zip(*(page[name] for name in fields), strict=True)


def sec_filings(cache: DownloadCache, security: Security, start: date, end: date, errors: list):
    cik = int(security.issuer_id)
    zone = ZoneInfo("America/New_York")
    for page in _sec_pages(cache, cik, start, end):
        for form, filed, accepted, accession, document in _sec_rows(page):
            day = date.fromisoformat(filed)
            if form not in SEC_FORMS or not start <= day <= end or not security.active_on(day):
                continue
            instant = datetime.fromisoformat(accepted) if accepted else None
            if instant is not None and instant.utcoffset() is None:
                instant = instant.replace(tzinfo=zone)
            root = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
            url = f"{root}/{document}"
            try:
                yield _sec_item(cache, security, form, day, instant, accession, url, errors)
            except (httpx.HTTPError, ValueError) as exc:
                errors.append({"key": accession, "reason": str(exc)})


def _sec_item(cache, security, form, day, instant, accession, url, errors):
    summary, body, exhibits = _filing_excerpt(cache.get(url), form)
    related = []
    if form == "8-K":
        for href in sorted(exhibits):
            exhibit = urljoin(url, href)
            if not exhibit.startswith(url.rsplit("/", 1)[0] + "/") or exhibit == url:
                continue
            try:
                excerpt, appendix, _ = _filing_excerpt(cache.get(exhibit), form)
            except (httpx.HTTPError, ValueError) as exc:
                errors.append({"key": accession, "exhibit": exhibit, "reason": str(exc)})
                continue
            if appendix:
                summary = excerpt
                body = f"{body}\n\n{appendix}"[:70_000]
                related.append(exhibit)
    key = f"sec-{accession}"
    record = NewsRecord(
        id=key, url=url, title=f"{security.name} {form} {day}", publisher=security.name,
        summary=summary, body=body or None, source_kind="filing", language="en",
        topics=["global_ai"], aliases=[security.name, security.stock.symbol, *security.aliases],
        published_at=instant.isoformat() if instant else day.isoformat(),
        source_timezone="America/New_York", event_id=key, claim_status="confirmed",
        stocks=[security.stock],
        sec_filing={"cik": int(security.issuer_id), "form": form, "filing_date": day},
    )
    item = direct_item(record, security, proven=instant is not None)
    return SourceItem(item.document.model_copy(update={"related_urls": related}), item.links)


def _roc_day(value: str) -> date:
    return date(1911 + int(value[:-4]), int(value[-4:-2]), int(value[-2:]))


def tw_material(
    cache: DownloadCache, universe: Universe, start: date, end: date,
    url: str = TWSE_MATERIAL,
) -> Iterable[SourceItem]:
    zone = ZoneInfo("Asia/Taipei")
    for row in json.loads(cache.get(url)):
        day = _roc_day(row["發言日期"])
        if not start <= day <= end:
            continue
        security = universe.resolve("TW", row["公司代號"], day)
        if security is None:
            continue
        stamp = row["發言時間"].strip()
        published_at = datetime.strptime(stamp.zfill(6), "%H%M%S").replace(
            year=day.year, month=day.month, day=day.day, tzinfo=zone,
        ).isoformat() if stamp else day.isoformat()
        title = next(value.strip() for name, value in row.items() if name.strip() == "主旨")
        body = row.get("說明", "").strip()
        key = f"mops-{security.stock.symbol}-{day}-{stamp}-{digest(title.encode())[:10]}"
        record = NewsRecord(
            id=key, url=url, title=title, summary=body[:400] or title, body=body or None,
            publisher=security.name, source_kind="filing", language="zh",
            topics=["taiwan_supply_chain"], aliases=[security.name, security.stock.symbol],
            published_at=published_at, source_timezone="Asia/Taipei", event_id=key,
            claim_status="confirmed", stocks=[security.stock],
        )
        item = direct_item(record, security, proven=False)
        yield SourceItem(item.document.model_copy(update={"source_key": key}), item.links)


class NativeDownload(ResearchRow):
    kind: Literal["sec", "twse_material", "jsonl", "rss"]
    url: str | None = None
    publisher: str | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.kind in {"jsonl", "rss"} and self.url is None:
            raise ValueError("JSONL 或 RSS 來源需要公開網址")
        if self.url is not None:
            canonical_url(self.url)
        if self.kind == "rss" and not self.publisher:
            raise ValueError("RSS 來源需要發行者")
        return self


def rss_news(cache: DownloadCache, url: str, publisher: str, start: date, end: date):
    feed = ElementTree.fromstring(cache.get(url))
    for entry in feed.findall("./channel/item"):
        published = entry.findtext("pubDate")
        link = entry.findtext("link")
        title = entry.findtext("title")
        if not published or not link or not title:
            continue
        instant = parsedate_to_datetime(published)
        if not start <= instant.date() <= end or instant.utcoffset() is None:
            continue
        key = f"rss-{digest(link.encode())[:24]}"
        description = (entry.findtext("description") or "").strip()
        record = NewsRecord(
            id=key, event_id=key, url=link, title=title,
            summary=description or "請參閱原始連結。",
            publisher=publisher, source_kind="company", language="en", topics=["global_ai"],
            published_at=instant.isoformat(), source_timezone="UTC", claim_status="reported",
        )
        yield SourceItem(ResearchDocument(record=record, source_key=link, rights="link"), [])
