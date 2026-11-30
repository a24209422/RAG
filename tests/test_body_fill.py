from news_rag.body_fetch import BodyFetchError
from news_rag.body_fill import fill_bodies
from news_rag.models import NewsRecord
from news_rag.research_corpus import ResearchDocument

URL = "https://openai.com/index/gpt-6-protein"


def _doc(*, id="n1", url=URL, rights="link", body=None, published="2026-11-24"):
    record = NewsRecord(
        id=id, event_id=id, url=url, title="GPT-6 protein design", summary="請參閱原始連結。",
        publisher="OpenAI", source_kind="company", language="en", topics=["global_ai"],
        published_at=published, source_timezone="UTC", claim_status="reported", body=body,
    )
    return ResearchDocument(record=record, rights=rights)


def _html(date="2026-11-24"):
    meta = f'<meta property="article:published_time" content="{date}">' if date else ""
    paragraphs = "".join(
        f"<p>GPT-6 models design protein structures, finding {index} explains the method.</p>"
        for index in range(12)
    )
    return (f"<html><head>{meta}</head><body><article><h1>GPT-6</h1>{paragraphs}"
            "</article></body></html>").encode()


class _Fetcher:
    def __init__(self, pages, error=None):
        self.pages = pages
        self.error = error
        self.requested = []

    def fetch(self, url):
        self.requested.append(url)
        if self.error:
            raise BodyFetchError(self.error)
        return self.pages[url]


def test_link_rss_item_gets_body_and_rights():
    result = fill_bodies([_doc()], _Fetcher({URL: _html()}))
    doc, = result.documents
    assert doc.rights == "body" and doc.record.body.startswith("GPT-6")
    assert doc.available_at is None
    assert result.stats["fetched"] == 1 and result.stats["date_checked"] == 1


def test_date_mismatch_keeps_original_and_reports():
    result = fill_bodies([_doc(rights="summary")], _Fetcher({URL: _html(date="2026-12-20")}))
    assert result.documents[0].record.body is None
    assert result.documents[0].rights == "summary"
    assert result.failures == [{"news_id": "n1", "url": URL, "publisher": "OpenAI",
                                "reason": "日期不符"}]


def test_page_without_date_is_used_and_counted():
    result = fill_bodies([_doc(rights="summary")], _Fetcher({URL: _html(date=None)}))
    assert result.documents[0].record.body is not None
    assert result.stats["date_unchecked"] == 1


def test_short_legacy_body_is_replaced():
    result = fill_bodies([_doc(rights="body", body="短片段")], _Fetcher({URL: _html()}))
    assert len(result.documents[0].record.body) >= 200


def test_long_body_is_not_refetched():
    fetcher = _Fetcher({})
    result = fill_bodies([_doc(rights="body", body="長" * 500)], fetcher)
    assert fetcher.requested == []
    assert result.failures == []


def test_sec_urls_are_skipped():
    fetcher = _Fetcher({})
    result = fill_bodies(
        [_doc(url="https://www.sec.gov/Archives/edgar/data/1/x-index.htm")], fetcher,
    )
    assert fetcher.requested == []
    assert result.failures[0]["reason"] == "SEC 由申報來源提供"


def test_fetch_error_reason_is_reported():
    result = fill_bodies([_doc()], _Fetcher({}, error="HTTP 403"))
    assert result.failures[0]["reason"] == "HTTP 403"
    assert result.stats["failed"] == {"HTTP 403": 1}


def test_extraction_error_reason_is_reported():
    result = fill_bodies([_doc()], _Fetcher({URL: b"<html><body>JS</body></html>"}))
    assert result.failures[0]["reason"] in {"內容過短", "無法抽取主文"}


def test_shared_url_fetched_once():
    fetcher = _Fetcher({URL: _html()})
    result = fill_bodies([_doc(id="a"), _doc(id="b")], fetcher)
    assert fetcher.requested == [URL]
    assert all(doc.record.body for doc in result.documents)
