def count_tokens(text):
    return len(text) + 2


def test_short_article_stays_in_one_chunk():
    from news_rag.chunking import chunk_body

    body = "第一段。\n\n第二段。"
    (chunk,) = chunk_body("標題", body, count_tokens)
    assert (chunk.ordinal, chunk.start, chunk.end) == (0, 0, len(body))
    assert chunk.text == f"標題\n{body}"


def test_chunks_preserve_sections_and_offsets():
    from news_rag.chunking import chunk_body

    body = "# 發布\r\n\r\n第一段。\r\n\r\n第二段。\r\n## 出貨\r\n第三段。"
    left, right = chunk_body("標題", body, count_tokens)
    assert [left.heading, right.heading] == ["發布", "出貨"]
    assert body[left.start:left.end] == "第一段。\r\n\r\n第二段。"
    assert body[right.start:right.end] == "第三段。"
    assert left.end <= right.start


def test_long_chinese_sentences_respect_full_token_budget():
    from news_rag.chunking import chunk_body

    first = "甲" * 250 + "。"
    body = first + "乙" * 500 + "。"
    chunks = chunk_body("標題", body, count_tokens)
    assert body[chunks[0].start:chunks[0].end] == first
    assert all(count_tokens(f"passage: {chunk.text}") <= 400 for chunk in chunks)
    assert "".join(body[chunk.start:chunk.end] for chunk in chunks) == body


def test_long_context_prefix_leaves_room_for_body():
    from news_rag.chunking import chunk_body

    title, heading = "標" * 800, "節" * 800
    fragment = "正文。" * 50
    body = f"## {heading}\n\n{fragment}"
    (chunk,) = chunk_body(title, body, count_tokens)
    assert chunk.heading == heading
    assert body[chunk.start:chunk.end] == fragment
    assert count_tokens(f"passage: {chunk.text}") <= 400


def test_long_unpunctuated_text_keeps_tokenizer_probes_local():
    from news_rag.chunking import chunk_body

    body = "甲" * 20_000
    characters_scanned = 0

    def count(text):
        nonlocal characters_scanned
        characters_scanned += len(text)
        return count_tokens(text)

    chunks = chunk_body("標題", body, count)
    assert "".join(body[chunk.start:chunk.end] for chunk in chunks) == body
    assert characters_scanned < 20 * len(body)
