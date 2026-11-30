from datetime import UTC, date, datetime, time
from typing import Annotated, Literal
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Topic = Literal["taiwan_supply_chain", "global_ai"]
Market = Literal["TW", "US"]


class StockRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    market: Market
    symbol: Annotated[
        str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]{0,15}$"),
    ]

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.upper()


def _is_content_parameter(field: str) -> bool:
    name = unquote_plus(field.partition("=")[0]).lower()
    return not name.startswith("utm_") and name not in {"fbclid", "gclid"}


def _canonical_query(query: str) -> str:
    return "&".join(field for field in query.split("&") if _is_content_parameter(field))


def canonical_url(url: str) -> str:
    if any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError("來源網址含空白或控制字元")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("來源網址必須是 HTTP(S) 公開連結")
    port = parts.port
    authority = parts.netloc.lower()
    if port is not None and (parts.scheme, port) in {("https", 443), ("http", 80)}:
        authority = authority.rsplit(":", 1)[0]
    query = _canonical_query(parts.query)
    return urlunsplit((parts.scheme, authority, parts.path or "/", query, ""))


def publication_instant(value: str, zone: ZoneInfo) -> datetime:
    if len(value) == 10:
        local = datetime.combine(date.fromisoformat(value), time.max, zone)
    else:
        local = datetime.fromisoformat(value)
        if local.utcoffset() is None:
            raise ValueError("發布時間必須包含時區偏移")
    return local.astimezone(UTC)


class SecFiling(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cik: int = Field(gt=0)
    form: Literal["8-K", "10-Q", "10-K"]
    filing_date: date


class NewsRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    url: str
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_kind: Literal["filing", "company", "media"]
    language: Literal["zh", "en"]
    topics: list[Topic] = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    published_at: str
    source_timezone: str
    event_id: str = Field(min_length=1)
    claim_status: Literal["confirmed", "reported", "unconfirmed"]
    event_date: date | None = None
    event_stage: str | None = None
    revision_public_at: str | None = None
    syndication_key: str | None = None
    body: Annotated[str, StringConstraints(strip_whitespace=False)] | None = None
    stocks: list[StockRef] = Field(default_factory=list)
    sec_filing: SecFiling | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("body")
    @classmethod
    def validate_body(cls, body: str | None) -> str | None:
        if body is not None and not body.strip():
            raise ValueError("正文不可只有空白")
        return body

    @model_validator(mode="after")
    def validate_record(self):
        self.url = canonical_url(self.url)
        self.topics = sorted(set(self.topics))
        self.aliases = sorted({alias.strip() for alias in self.aliases if alias.strip()})
        self.stocks = sorted(set(self.stocks), key=lambda stock: (stock.market, stock.symbol))
        try:
            zone = ZoneInfo(self.source_timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("來源時區無法辨識") from exc
        if self.visible_at < publication_instant(self.published_at, zone):
            raise ValueError("修訂公開時間早於原始發布時間")
        return self

    @property
    def visible_at(self) -> datetime:
        return publication_instant(
            self.revision_public_at or self.published_at, ZoneInfo(self.source_timezone)
        )
