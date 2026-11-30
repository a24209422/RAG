import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from news_rag.research_sources import DownloadCache

ROBOTS_BLOCKED = "robots 禁止"


class BodyFetchError(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _reason(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "逾時"
    return "連線失敗"


class BodyFetcher:
    def __init__(
        self, cache: DownloadCache, *, user_agent: str, failure_log: Path,
        retry_failed: bool = False, min_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.cache = cache
        self.user_agent = user_agent
        self.failure_log = failure_log
        self.retry_failed = retry_failed
        self.min_interval = min_interval
        self.clock = clock
        self.sleeper = sleeper
        self.failures: dict[str, str] = (
            json.loads(failure_log.read_text(encoding="utf8")) if failure_log.is_file() else {}
        )
        self.robots: dict[str, RobotFileParser | None] = {}
        self.last_request: dict[str, float] = {}

    def fetch(self, url: str) -> bytes:
        if not self._allowed(url):
            raise BodyFetchError(ROBOTS_BLOCKED)
        return self._get(url)

    def _get(self, url: str) -> bytes:
        # 失敗也要記住，重建快照時才不會因為網站狀態改變而得到不同的快照 ID。
        if url in self.failures and not self.retry_failed:
            raise BodyFetchError(self.failures[url])
        if not self.cache.has(url):
            self._wait(urlsplit(url).netloc)
        try:
            payload = self.cache.get(url)
        except httpx.HTTPError as exc:
            self._record(url, _reason(exc))
            raise BodyFetchError(self.failures[url]) from exc
        if self.failures.pop(url, None) is not None:
            self._save()
        return payload

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        host = parts.netloc
        if host not in self.robots:
            robots_url = f"{parts.scheme}://{host}/robots.txt"
            try:
                parser = RobotFileParser()
                parser.parse(self._get(robots_url).decode("utf-8", "replace").splitlines())
            except BodyFetchError as exc:
                # RFC 9309：4xx 代表沒有限制，5xx 與連線問題要當成全站禁止；
                # 429 是網站正在限流，比照主流爬蟲當成禁止，避免在限流中繼續抓。
                allowed = exc.reason.startswith("HTTP 4") and exc.reason != "HTTP 429"
                parser = RobotFileParser() if allowed else None
                if parser is not None:
                    parser.parse([])
            self.robots[host] = parser
        parser = self.robots[host]
        return parser is not None and parser.can_fetch(self.user_agent, url)

    def _wait(self, host: str) -> None:
        last = self.last_request.get(host)
        if last is not None:
            remaining = self.min_interval - (self.clock() - last)
            if remaining > 0:
                self.sleeper(remaining)
        self.last_request[host] = self.clock()

    def _record(self, url: str, reason: str) -> None:
        self.failures[url] = reason
        self._save()

    def _save(self) -> None:
        self.failure_log.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf8", dir=self.failure_log.parent,
                                delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(self.failures, stream, ensure_ascii=False, sort_keys=True)
        try:
            os.replace(temporary, self.failure_log)
        finally:
            temporary.unlink(missing_ok=True)
