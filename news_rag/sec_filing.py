import re
import unicodedata
from collections.abc import Iterable
from datetime import date

from news_rag.models import NewsRecord, SecFiling

_ARCHIVE = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/(\d+)/(\d{18})/.+")
_ID = re.compile(r"sec-(\d{10})-(\d{2})-(\d{6})")
_FORM = re.compile(
    r"(?<![a-z0-9])(?:\d{1,3}-[a-z]{1,3}|[a-z]{1,4}-\d{1,3})(?:\s*/\s*[a-z]+)?(?![a-z0-9])"
)
_SUPPORTED = {"8-K", "10-K", "10-Q"}
_DAY = r"(?<![0-9])(?:\d{4}-\d{2}-\d{2}|\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)(?![a-z0-9])"
_CUTOFF = re.compile(rf"(?:截至|截止(?:於)?|\bas of\b)\s*{_DAY}")
_FILED = re.compile(
    rf"(?:\bfiled(?:\s+on)?\b|\bfiling date\b|申報日(?:期)?|提交日(?:期)?)\s*[:：]?\s*({_DAY})"
    rf"|({_DAY})\s*(?:申報|提交)|(?:申報|提交)(?:於|于)?\s*({_DAY})"
)
_DASHES = str.maketrans({mark: "-" for mark in "‐‑‒–—−"})


def sec_metadata(record: NewsRecord) -> SecFiling | None:
    if record.source_kind != "filing":
        return None
    if record.sec_filing is not None:
        return record.sec_filing
    source = _ARCHIVE.fullmatch(record.url)
    accession = _ID.fullmatch(record.id)
    if source is None or accession is None or "".join(accession.groups()) != source[2]:
        return None
    suffix = record.title.removeprefix(record.publisher + " ")
    match = re.fullmatch(r"(8-K|10-K|10-Q) (\d{4}-\d{2}-\d{2})", suffix)
    if match is None or suffix == record.title:
        return None
    try:
        return SecFiling(
            cik=int(source[1]), form=match[1], filing_date=date.fromisoformat(match[2])
        )
    except ValueError:
        return None


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().translate(_DASHES).split())


def _dates(query: str) -> set[date]:
    values = set()
    for match in _FILED.finditer(query):
        value = next(filter(None, match.groups()))
        values.add(date(*map(int, re.findall(r"\d+", value))))
    return values if all(date(*map(int, re.findall(r"\d+", value))) in values
                         for value in re.findall(_DAY, _CUTOFF.sub("", query))) else set()


def _issuer_ids(query: str, records: Iterable[NewsRecord]) -> set[int]:
    issuers = set()
    for record in records:
        filing = sec_metadata(record)
        if filing is None:
            continue
        for alias in (
            record.publisher,
            *record.aliases,
            *(stock.symbol for stock in record.stocks),
        ):
            value = re.escape(_normalize(alias))
            if value and re.search(rf"(?<![a-z0-9]){value}(?![a-z0-9])", query):
                issuers.add(filing.cik)
                break
    return issuers


def parse_sec_filing_query(query: str, records: Iterable[NewsRecord]) -> SecFiling | None:
    query = _normalize(query)
    forms = {value.upper() for value in _FORM.findall(query)}
    if len(forms) != 1 or not forms <= _SUPPORTED:
        return None
    try:
        days = _dates(query)
    except ValueError:
        return None
    if len(days) != 1:
        return None
    issuers = _issuer_ids(query, records)
    if len(issuers) == 1:
        return SecFiling(cik=issuers.pop(), form=forms.pop(), filing_date=days.pop())
    return None
