from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlsplit

from news_rag.article_text import ArticleError, ArticleText, date_matches, extract_article
from news_rag.body_fetch import BodyFetcher, BodyFetchError
from news_rag.research_corpus import ResearchDocument

SHORT_BODY_CHARS = 200
SEC_HOST = "www.sec.gov"


@dataclass(frozen=True)
class BodyFillResult:
    documents: list[ResearchDocument]
    failures: list[dict[str, str]]
    stats: dict[str, object]


def fill_bodies(documents: list[ResearchDocument], fetcher: BodyFetcher) -> BodyFillResult:
    filled, failures = [], []
    failed: Counter[str] = Counter()
    counts = Counter(fetched=0, date_checked=0, date_unchecked=0)
    # 同一網址可能對應多個新聞版本，只抽取一次，結果也必然一致。
    articles: dict[str, ArticleText | str] = {}
    for doc in documents:
        record = doc.record
        if record.body is not None and len(record.body) >= SHORT_BODY_CHARS:
            filled.append(doc)
            continue
        if urlsplit(record.url).netloc == SEC_HOST:
            # 人工條目的 SEC 網址常是索引頁或附件，正文改由申報來源以專用解析器提供。
            reason = "SEC 由申報來源提供"
        else:
            if record.url not in articles:
                try:
                    articles[record.url] = extract_article(fetcher.fetch(record.url), record.url)
                except (BodyFetchError, ArticleError) as exc:
                    articles[record.url] = exc.reason
            article = articles[record.url]
            if isinstance(article, str):
                reason = article
            elif article.page_date is not None and not date_matches(
                article.page_date, record.published_at,
            ):
                # 今天抓到的頁面可能是發布後改過的版本，日期對不上就不能沿用原發布時間。
                reason = "日期不符"
            else:
                counts["fetched"] += 1
                counts["date_checked" if article.page_date else "date_unchecked"] += 1
                filled.append(doc.model_copy(update={
                    "record": record.model_copy(update={"body": article.text}),
                    "rights": "body",
                }))
                continue
        failed[reason] += 1
        failures.append({"news_id": record.id, "url": record.url,
                         "publisher": record.publisher, "reason": reason})
        filled.append(doc)
    return BodyFillResult(filled, failures, dict(counts) | {"failed": dict(failed)})
