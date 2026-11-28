import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

CHUNK_RULES = "paragraph-v1"
TARGET_TOKENS = 300
MAX_TOKENS = 400
PREFIX_TOKENS = 100
HEADING = re.compile(r"[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$")
SENTENCE_END = re.compile(r"[。！？!?]+[」』”’\"]*|\.(?=\s|$)")

Span = tuple[int, int]
TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class BodyChunk:
    ordinal: int
    start: int
    end: int
    heading: str | None
    text: str


def _sections(body: str) -> Iterator[tuple[str | None, list[Span]]]:
    heading = None
    paragraphs: list[Span] = []
    paragraph_start = None
    offset = end = 0
    for line in body.splitlines(keepends=True):
        clean = line.rstrip().lstrip()
        header = HEADING.fullmatch(clean)
        if header or not clean:
            if paragraph_start is not None:
                paragraphs.append((paragraph_start, end))
                paragraph_start = None
            if header:
                if paragraphs:
                    yield heading, paragraphs
                heading, paragraphs = header[1], []
        else:
            if paragraph_start is None:
                paragraph_start = offset + len(line) - len(line.lstrip())
            end = offset + len(line.rstrip())
        offset += len(line)
    if paragraph_start is not None:
        paragraphs.append((paragraph_start, end))
    if paragraphs:
        yield heading, paragraphs


def _fitting_end(start: int, end: int, fits: Callable[[int, int], bool]) -> int:
    # 長句只需從當前游標探查，避免每個片段重複計算剩餘全文。
    low, high = start, min(start + 64, end)
    while fits(start, high):
        if high == end:
            return end
        low, high = high, min(start + 2 * (high - start), end)
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(start, middle):
            low = middle
        else:
            high = middle
    if low == start:
        raise ValueError("向量輸入無法容納單一正文字符")
    return low


def _prefix(title: str, heading: str | None, count_tokens: TokenCounter) -> str:
    text = "\n".join(value for value in (title, heading) if value)
    if not text:
        return ""

    def fits(start: int, end: int) -> bool:
        return count_tokens(f"passage: {text[start:end]}\n") <= PREFIX_TOKENS

    return text[:_fitting_end(0, len(text), fits)] + "\n"


def _split_paragraph(
    body: str, start: int, end: int, fits: Callable[[int, int], bool],
) -> Iterator[Span]:
    if fits(start, end):
        yield start, end
        return
    cursor = start
    for match in SENTENCE_END.finditer(body, start, end):
        boundary = match.end()
        if fits(cursor, boundary):
            yield cursor, boundary
        else:
            yield from _split_long_sentence(cursor, boundary, fits)
        cursor = boundary
    if cursor < end:
        yield from _split_long_sentence(cursor, end, fits)


def _split_long_sentence(
    start: int, end: int, fits: Callable[[int, int], bool],
) -> Iterator[Span]:
    while start < end:
        boundary = _fitting_end(start, end, fits)
        yield start, boundary
        start = boundary


def _pack(spans: Iterator[Span], within_target: Callable[[int, int], bool]) -> Iterator[Span]:
    pending = next(spans, None)
    if pending is None:
        return
    start, end = pending
    for next_start, next_end in spans:
        if not within_target(start, next_end):
            yield start, end
            start = next_start
        end = next_end
    yield start, end


def _chunk_section(
    body: str, prefix: str, paragraphs: list[Span], count_tokens: TokenCounter,
) -> Iterator[Span]:
    def within_limit(start: int, end: int) -> bool:
        return count_tokens(f"passage: {prefix}{body[start:end]}") <= MAX_TOKENS

    def within_target(start: int, end: int) -> bool:
        return count_tokens(f"passage: {prefix}{body[start:end]}") <= TARGET_TOKENS

    spans = (
        span for start, end in paragraphs
        for span in _split_paragraph(body, start, end, within_limit)
    )
    yield from _pack(spans, within_target)


def chunk_body(title: str, body: str, count_tokens: TokenCounter) -> list[BodyChunk]:
    chunks: list[BodyChunk] = []
    sections = list(_sections(body))
    if not sections and body.strip():
        sections = [(None, [(0, len(body))])]
    for heading, paragraphs in sections:
        prefix = _prefix(title, heading, count_tokens)
        for start, end in _chunk_section(body, prefix, paragraphs, count_tokens):
            chunks.append(BodyChunk(len(chunks), start, end, heading, prefix + body[start:end]))
    return chunks
