import argparse
import ctypes
import os
import platform
import tempfile
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from time import perf_counter

from news_rag.chunking import chunk_body
from news_rag.models import NewsRecord
from news_rag.research_corpus import digest, json_bytes, read_research_news
from news_rag.retrieval import retrieve
from news_rag.store import NewsStore

CUTOFF = datetime(2027, 1, 1, tzinfo=UTC)
TERMS = ("model pricing", "compute procurement", "export controls", "AI semiconductors")
GENERATOR = "one-document-per-passage-v1"


def _peak_rss() -> int:
    if os.name != "nt":
        import resource

        scale = 1 if platform.system() == "Darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "peak", "current", "pool_peak", "pool", "nonpaged_peak", "nonpaged",
                "pagefile", "pagefile_peak",
            )
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    memory = ctypes.windll.psapi.GetProcessMemoryInfo
    memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    memory.restype = wintypes.BOOL
    if not memory(process(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak


def _generated(number: int):
    key = f"generated-{number:09}"
    # 讓詞彙分布有熱門題與較窄的題，避免每題都命中全部片段。
    title = f"{TERMS[number % len(TERMS)]} bulletin {number}"
    summary = f"Research load record {number} published by an isolated benchmark fixture."
    row = NewsRecord(
        id=key, event_id=key, title=title, summary=summary, publisher="Benchmark fixture",
        source_kind="company", language="en", topics=["global_ai"],
        url=f"https://example.invalid/{key}", published_at="2026-01-01T00:00:00Z",
        source_timezone="UTC", claim_status="confirmed",
    )
    return row


def _publish(store: NewsStore, start: int, size: int) -> float:
    beginning = perf_counter()
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        for indices in batched(range(start, start + size), 2000, strict=False):
            rows = [_generated(number) for number in indices]
            db.executemany("INSERT INTO news VALUES (?, ?, ?, ?)", [
                (item.id, item.url, item.visible_at.isoformat(timespec="microseconds"),
                 item.model_dump_json()) for item in rows
            ])
            db.executemany("INSERT INTO news_topics VALUES (?, 'global_ai')",
                           [(item.id,) for item in rows])
            db.executemany(
                "INSERT INTO news_fts VALUES (?, ?, ?, '')",
                [(item.id, item.title, item.summary) for item in rows],
            )
    return perf_counter() - beginning


def _query(store: NewsStore, number: int) -> tuple[float, bool]:
    start = perf_counter()
    try:
        result = retrieve(store, TERMS[number % len(TERMS)], now=CUTOFF)
    except (OSError, RuntimeError, ValueError):
        return perf_counter() - start, True
    return perf_counter() - start, not bool(result.hits)


def _queries(store: NewsStore, concurrency: int, count: int) -> dict:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda item: _query(store, item), range(count)))
    durations = sorted(time for time, _ in rows)
    errors = sum(failed for _, failed in rows)
    return {
        "concurrency": concurrency, "queries": count, "errors": errors,
        "error_rate": errors / count, "p50_seconds": durations[(count - 1) // 2],
        "p95_seconds": durations[(95 * count - 1) // 100], "peak_rss_bytes": _peak_rss(),
    }


def _case(root: Path, snapshot: str, size: int, concurrencies: list[int], queries: int) -> dict:
    store = NewsStore(root / f"load-{size}.sqlite3")
    creation = _publish(store, 0, size)
    _query(store, 0)
    measurements = [_queries(store, workers, max(queries, workers)) for workers in concurrencies]
    size_bytes = store.path.stat().st_size
    daily = max(1, size // 1000)
    increment = _publish(store, size, daily)
    return {
        "dataset_digest": digest(json_bytes([GENERATOR, snapshot, size])),
        "documents": size, "passages": size, "database_bytes": size_bytes,
        "build_seconds": creation, "incremental_documents": daily,
        "incremental_publish_seconds": increment, "query": measurements,
    }


def benchmark_research(
    store: NewsStore, snapshot: str, passages: list[int], *,
    concurrencies: list[int] = (1, 10), queries: int = 10, scratch: Path | None = None,
) -> dict:
    if min(passages + list(concurrencies) + [queries]) < 1:
        raise ValueError("片段、查詢數和併發數必須大於零")
    data = read_research_news(store, snapshot, upper=datetime.max.replace(tzinfo=UTC),
                              include_history=True)
    chunks = sum(
        max(1, len(chunk_body(row.record.title, row.record.body, len)))
        if row.record.body else 1 for row in data.documents
    )
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        cases = [_case(root, snapshot, size, list(concurrencies), queries)
                 for size in dict.fromkeys(passages)]
    return {
        "snapshot": snapshot, "true_documents": len(data.documents), "true_links": len(data.links),
        "approximate_passages": chunks, "generator": GENERATOR, "engine": "keyword",
        "machine": {"platform": platform.platform(), "logical_cpus": os.cpu_count(),
                    "python": platform.python_version()},
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="以隔離資料庫量測新聞檢索的資料規模與併發")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--passages", nargs="+", type=int, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 10])
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark_research(
        NewsStore(args.db), args.snapshot, args.passages, concurrencies=args.concurrency,
        queries=args.queries, scratch=args.scratch,
    )
    payload = json_bytes(report)
    if args.output:
        args.output.write_bytes(payload)
    else:
        print(payload.decode())


if __name__ == "__main__":
    main()
