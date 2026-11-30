from datetime import date

import pytest

from news_rag.article_text import (
    ARTICLE_MAX_CHARS,
    ArticleError,
    date_matches,
    extract_article,
)


def _page(*, body, nav="首頁 新聞中心 聯絡我們", footer="版權所有", published=None,
          charset="utf-8"):
    meta = (f'<meta property="article:published_time" content="{published}">'
            if published else "")
    paragraphs = "".join(f"<p>{body[i:i + 200]}</p>" for i in range(0, len(body), 200))
    return (
        f'<html><head><meta charset="{charset}"><title>新聞</title>{meta}</head><body>'
        f"<nav><a href='/'>{nav}</a></nav>"
        f"<article><h1>新聞標題</h1>{paragraphs}</article>"
        f"<footer>{footer}</footer></body></html>"
    )


def _pdf(*, text, created):
    # 測試內手工組最小單頁 PDF，避免為了產生測試資料多裝一個套件。
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream
        + b"\nendstream",
        f"<< /CreationDate ({created}) >>".encode(),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    output += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 6 0 R >>\n"
               f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(output)


def test_html_extracts_main_text_without_navigation():
    html = _page(body="鴻海今日召開法說會。" * 30, published="2026-11-12")
    result = extract_article(html.encode(), "https://www.honhai.com/x")
    assert "鴻海今日召開法說會" in result.text
    assert "聯絡我們" not in result.text and "版權所有" not in result.text
    assert result.page_date == date(2026, 11, 12)


def test_big5_page_decodes_chinese():
    html = _page(body="台積電公布九月營收報告。" * 30, published="2026-10-08",
                 charset="big5")
    result = extract_article(html.encode("big5"), "https://pr.tsmc.com/x")
    assert "台積電公布九月營收報告" in result.text


def test_short_page_is_rejected():
    with pytest.raises(ArticleError) as error:
        extract_article(_page(body="請啟用 JavaScript").encode(), "https://openai.com/x")
    assert error.value.reason == "內容過短"


def test_long_text_is_capped():
    # 每段內容不同，因為 trafilatura 會去掉重複段落，真實長文也不會整段重複。
    body = "".join(f"第{index:05d}段" + "字" * 193 for index in range(450))
    result = extract_article(_page(body=body).encode(), "https://example.com/x")
    assert len(result.text) == ARTICLE_MAX_CHARS


def test_pdf_extracts_text_and_creation_date():
    result = extract_article(_pdf(text="October revenue " * 20, created="D:20261105"),
                             "https://example.com/r.pdf")
    assert "October revenue" in result.text
    assert result.page_date == date(2026, 11, 5)


def test_broken_pdf_is_rejected():
    with pytest.raises(ArticleError) as error:
        extract_article(b"%PDF-1.7 broken", "https://example.com/r.pdf")
    assert error.value.reason == "PDF 解析失敗"


def test_date_check_tolerates_one_day():
    assert date_matches(date(2026, 11, 28), "2026-11-27T22:00:00-05:00")
    assert date_matches(date(2026, 11, 26), "2026-11-27")
    assert not date_matches(date(2026, 11, 25), "2026-11-27")


def test_undecodable_text_is_rejected():
    # 編碼猜錯時 trafilatura 會以替代字元硬解，亂碼不能被當成正文。
    body = "\ufffd\ufffd台積電" * 60
    with pytest.raises(ArticleError) as error:
        extract_article(_page(body=body).encode(), "https://pr.tsmc.com/x")
    assert error.value.reason == "編碼無法辨識"
