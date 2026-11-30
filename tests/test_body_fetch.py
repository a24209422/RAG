import json

import httpx
import pytest

from news_rag.body_fetch import BodyFetcher, BodyFetchError
from news_rag.research_sources import DownloadCache

AGENT = "AI News Research"


def _fetcher(tmp_path, routes, *, requested=None, retry_failed=False, sleeper=None,
             clock=lambda: 0.0):
    def handle(request):
        url = str(request.url)
        if requested is not None:
            requested.append(url)
        route = routes.get(url, 404)
        if isinstance(route, Exception):
            raise route
        if isinstance(route, int):
            return httpx.Response(route)
        return httpx.Response(200, content=route)

    client = httpx.Client(transport=httpx.MockTransport(handle), headers={"User-Agent": AGENT})
    cache = DownloadCache(tmp_path / "cache", client, retry_delays=())
    return BodyFetcher(cache, user_agent=AGENT, failure_log=tmp_path / "failures.json",
                       retry_failed=retry_failed, clock=clock,
                       sleeper=sleeper or (lambda seconds: None))


class _Raising(dict):
    def get(self, url, default=None):
        raise AssertionError(f"不應連網：{url}")


def _offline(tmp_path, **options):
    # 任何連網嘗試都會讓測試失敗，用來證明結果來自快取與失敗紀錄。
    return _fetcher(tmp_path, _Raising(), **options)


def test_robots_disallow_blocks_fetch(tmp_path):
    requested = []
    fetcher = _fetcher(tmp_path, {
        "https://a.test/robots.txt": b"User-agent: *\nDisallow: /private/\n",
        "https://a.test/private/x": b"secret",
    }, requested=requested)
    with pytest.raises(BodyFetchError) as error:
        fetcher.fetch("https://a.test/private/x")
    assert error.value.reason == "robots 禁止"
    assert "https://a.test/private/x" not in requested


def test_robots_rules_for_configured_agent(tmp_path):
    fetcher = _fetcher(tmp_path, {
        "https://a.test/robots.txt": f"User-agent: {AGENT}\nDisallow: /\n".encode(),
        "https://a.test/x": b"page",
    })
    with pytest.raises(BodyFetchError) as error:
        fetcher.fetch("https://a.test/x")
    assert error.value.reason == "robots 禁止"


def test_robots_not_found_allows_fetch(tmp_path):
    fetcher = _fetcher(tmp_path, {"https://a.test/robots.txt": 404, "https://a.test/x": b"page"})
    assert fetcher.fetch("https://a.test/x") == b"page"


def test_robots_server_error_blocks_fetch(tmp_path):
    fetcher = _fetcher(tmp_path, {"https://a.test/robots.txt": 503, "https://a.test/x": b"page"})
    with pytest.raises(BodyFetchError) as error:
        fetcher.fetch("https://a.test/x")
    assert error.value.reason == "robots 禁止"


def test_same_host_requests_are_spaced(tmp_path):
    waits = []
    routes = {"https://a.test/robots.txt": 404, "https://a.test/1": b"one",
              "https://a.test/2": b"two"}
    fetcher = _fetcher(tmp_path, routes, sleeper=waits.append)
    fetcher.fetch("https://a.test/1")
    fetcher.fetch("https://a.test/2")
    assert waits and all(seconds == pytest.approx(1.0) for seconds in waits)
    waits.clear()
    fetcher.fetch("https://a.test/1")
    assert waits == []


def test_failure_is_remembered_without_network(tmp_path):
    routes = {"https://a.test/robots.txt": 404, "https://a.test/x": 403}
    with pytest.raises(BodyFetchError) as first:
        _fetcher(tmp_path, routes).fetch("https://a.test/x")
    assert first.value.reason == "HTTP 403"
    # robots.txt 的 404 也會留在紀錄裡，重建時才不必再連網確認。
    log = json.loads((tmp_path / "failures.json").read_text(encoding="utf8"))
    assert log["https://a.test/x"] == "HTTP 403"
    with pytest.raises(BodyFetchError) as again:
        _offline(tmp_path).fetch("https://a.test/x")
    assert again.value.reason == "HTTP 403"


def test_robots_failure_is_remembered_without_network(tmp_path):
    with pytest.raises(BodyFetchError):
        _fetcher(tmp_path, {"https://a.test/robots.txt": 503}).fetch("https://a.test/x")
    with pytest.raises(BodyFetchError) as again:
        _offline(tmp_path).fetch("https://a.test/y")
    assert again.value.reason == "robots 禁止"


def test_timeout_reason(tmp_path):
    routes = {"https://a.test/robots.txt": 404,
              "https://a.test/x": httpx.ReadTimeout("slow")}
    with pytest.raises(BodyFetchError) as error:
        _fetcher(tmp_path, routes).fetch("https://a.test/x")
    assert error.value.reason == "逾時"


def test_retry_failed_refetches_and_clears_log(tmp_path):
    with pytest.raises(BodyFetchError):
        _fetcher(tmp_path, {"https://a.test/robots.txt": 404,
                            "https://a.test/x": 403}).fetch("https://a.test/x")
    fetcher = _fetcher(tmp_path, {"https://a.test/robots.txt": 404,
                                  "https://a.test/x": b"page"}, retry_failed=True)
    assert fetcher.fetch("https://a.test/x") == b"page"
    log = json.loads((tmp_path / "failures.json").read_text(encoding="utf8"))
    assert "https://a.test/x" not in log


def test_robots_rate_limited_blocks_fetch(tmp_path):
    # 429 代表網站正在限流，不能當成「沒有限制」。
    fetcher = _fetcher(tmp_path, {"https://a.test/robots.txt": 429, "https://a.test/x": b"page"})
    with pytest.raises(BodyFetchError) as error:
        fetcher.fetch("https://a.test/x")
    assert error.value.reason == "robots 禁止"
