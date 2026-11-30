# 補抓新聞正文與 sqlite-vec 向量檢索實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建研究快照時把抓得下來的正文補進去（OpenAI RSS 與人工整理條目，含 PDF），並把向量改存 sqlite-vec，讓正文變多後查詢仍維持在 1 秒內。

**Architecture:** 抓正文分三層：`article_text`（位元組 → 正文與頁面日期）、`body_fetch`（禮貌抓取、robots、失敗紀錄快取）、`body_fill`（快照組裝後逐篇補正文與日期核對），由 `prepare_research_news` 依設定開關呼叫。向量沿用 `news_passage_vectors` 表結構，`vector` 改存 float32 二進位，cosine 在 SQLite 內由 sqlite-vec 計算，段落數與位置核對照舊。

**Tech Stack:** Python 3.13、SQLite 3.45、sqlite-vec 0.1.9、trafilatura 2.4.0、pypdf 7.2.0、httpx、pytest。

**Spec:** [docs/superpowers/specs/2026-11-30-full-text-fetch-sqlite-vec-design.md](../specs/2026-11-30-full-text-fetch-sqlite-vec-design.md)

## Global Constraints

- 依賴固定版本：`sqlite-vec==0.1.9`、`trafilatura==2.4.0`、`pypdf==7.2.0`。
- `sqlite-vec` 放 `requirements-news-embedding.txt`；`trafilatura`、`pypdf` 放新的 `requirements-research.txt`；`requirements-dev.txt` 同時引用兩者讓測試可跑。全文搜尋在沒裝這些套件時仍要能啟動。
- 正文上限 70,000 字元；抽出少於 200 字元算失敗（「內容過短」）。
- 日期核對：頁面日期與 `published_at` 的日期相差超過 1 天算失敗（「日期不符」）；讀不到頁面日期就採用，計入「未經日期核對」。
- `available_at` 不因補正文而改變。
- 網址主機是 `www.sec.gov` 的條目不走通用抓取，失敗原因記「SEC 由申報來源提供」。
- 抓取用設定中的 `user_agent`（不偽裝瀏覽器），遵守 robots.txt，同一主機的網路請求間隔至少 1 秒。
- 重建快照預設不連網重試失敗條目；只有 `--retry-failed-bodies` 才重試。
- cosine 門檻語意不變；sqlite-vec 與舊 JSON 版的差異只允許「離 0.82 門檻 1e-5 內的進出」與「分數差 1e-5 內的換位」。
- 新快照 p95 ≤ 1.0 秒，截止日後命中必須為 0。
- 測試先寫先失敗；網路一律用 `httpx.MockTransport` 替身。註解與 commit 訊息用中文寫「為什麼」，縮排 4 空白沿用 repo 現況。
- 每個任務結束跑 `python -m pytest -q` 與 `python -m ruff check .`。

## Review Focus

1. **Big5 編碼的台灣公司網頁**：中文正文要正確解碼，不能變成亂碼後仍通過 200 字元門檻。→ Task 2 `test_big5_page_decodes_chinese`。
2. **robots.txt 回 5xx 或逾時**：依 RFC 9309 視為全站禁止（4xx 才視為允許），失敗原因記「robots 禁止」。→ Task 3 `test_robots_server_error_blocks_fetch`。
3. **同一網址出現在多筆紀錄**：只連網一次，每筆都補到正文。→ Task 4 `test_shared_url_fetched_once`。
4. **頁面日期帶時區、跨日**：發布時間 `2026-11-27T22:00-05:00`、頁面日期 `2026-11-28` 要通過核對。→ Task 2 `test_date_check_tolerates_one_day`。
5. **查詢向量與索引維度不同（換模型沒重建）**：sqlite-vec 報錯要退回全文搜尋，不讓 API 500。→ Task 5 `test_dimension_mismatch_falls_back`。

---

### Task 1: 記錄 JSON 版基準報告

在改任何程式之前，用現行程式對舊快照跑一次三套題組，作為之後等價檢查的對照。

**Files:**
- Create（不進版控）：`.cache/research/fulltext/baseline-json.sqlite3`、`.cache/research/fulltext/baseline-json-<題組>.json`

**Interfaces:**
- Produces: 三份基準報告，路徑如上，`<題組>` 為 `eval-ai-stock-qa`、`eval-news-citation-evidence`、`eval-news-passage-rerank`。

- [ ] **Step 1: 以 SQLite backup 複製 `.cache/research/news-citation-evidence.sqlite3` 到 `.cache/research/fulltext/baseline-json.sqlite3`**

- [ ] **Step 2: 重建正文與摘要索引**

Run: `python -m news_rag.embeddings --db .cache/research/fulltext/baseline-json.sqlite3 --model-dir .cache/research/e5-small --strategy body`，再以 `--strategy summary` 跑一次。
Expected: 各印出 `{"indexed": N}`。

- [ ] **Step 3: 跑三套題組**

Run（每個題組一次）：
```powershell
python -m news_rag.evaluate_stock_qa --db .cache/research/fulltext/baseline-json.sqlite3 `
  --model-dir .cache/research/e5-small --snapshot-date 2026-11-27 `
  --research-snapshot f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4 `
  --questions data/news/<題組>.jsonl `
  --citation-negative-questions data/news/eval-news-citation-negative.jsonl `
  --news-citations --compare-citation-evidence > .cache/research/fulltext/baseline-json-<題組>.json
```
Expected: 三份 JSON 都有 `keyword`、`hybrid`、`hybrid_evidence_exact` 區塊；`eval-ai-stock-qa` 的 `hybrid_evidence_exact` Recall@5 為 68/78。

（無 commit：產物在 `.cache/`，不進版控。）

---

### Task 2: 位元組轉正文與頁面日期

**Files:**
- Create: `news_rag/article_text.py`
- Create: `requirements-research.txt`
- Modify: `requirements-dev.txt`（加 `-r requirements-research.txt`）
- Test: `tests/test_article_text.py`

**Interfaces:**
- Produces:
  - `ARTICLE_MAX_CHARS = 70_000`、`ARTICLE_MIN_CHARS = 200`
  - `@dataclass(frozen=True) class ArticleText: text: str; page_date: date | None`
  - `class ArticleError(ValueError)`，屬性 `reason: str`，值為 `"內容過短"`、`"PDF 解析失敗"`、`"無法抽取主文"` 之一
  - `extract_article(raw: bytes, url: str) -> ArticleText`：開頭是 `b"%PDF"` 走 pypdf，否則走 trafilatura
  - `date_matches(page_date: date, published_at: str) -> bool`

- [ ] **Step 1: 寫失敗測試**

```python
def test_html_extracts_main_text_without_navigation():
    html = _page(nav="首頁 新聞中心 聯絡我們", body="鴻海今日召開法說會。" * 30,
                 footer="版權所有", published="2026-11-12")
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
    result = extract_article(_page(body="字" * 90_000).encode(), "https://example.com/x")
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
```

`_page(...)` 產生含 `<nav>`、`<article>`、`<footer>` 與 `<meta property="article:published_time">` 的 HTML；`_pdf(...)` 在測試內組一份最小的單頁 PDF 位元組（含一個文字物件與 `/CreationDate`）。兩者都寫在測試檔內。

- [ ] **Step 2: 執行確認失敗**

Run: `python -m pytest tests/test_article_text.py -q`
Expected: FAIL，`ModuleNotFoundError: news_rag.article_text`。

- [ ] **Step 3: 建 `requirements-research.txt`（`trafilatura==2.4.0`、`pypdf==7.2.0`，檔首中文註解說明只有建研究快照需要），並在 `requirements-dev.txt` 引用；`pip install -r requirements-dev.txt`**

- [ ] **Step 4: 實作 `news_rag/article_text.py`**

HTML 用 `trafilatura.bare_extraction(raw, url=url, with_metadata=True)` 取 `text` 與 `date`（傳位元組讓 trafilatura 自己判斷編碼）；PDF 用 `pypdf.PdfReader` 逐頁 `extract_text()` 以空行串接，日期取 `reader.metadata.creation_date`。抽取結果為 `None` 時丟 `ArticleError("無法抽取主文")`。`date_matches` 取 `published_at[:10]` 比較，容許 ±1 天。

- [ ] **Step 5: 執行確認通過**

Run: `python -m pytest tests/test_article_text.py -q`
Expected: 7 passed。

- [ ] **Step 6: 全套測試、ruff，commit**

```bash
git add news_rag/article_text.py tests/test_article_text.py requirements-research.txt requirements-dev.txt
git commit -m "抽出網頁與 PDF 的主文和發布日期，供補抓正文時判斷能否採用"
```

---

### Task 3: 禮貌抓取與失敗紀錄快取

**Files:**
- Create: `news_rag/body_fetch.py`
- Modify: `news_rag/research_sources.py`（`DownloadCache` 加 `has`）
- Test: `tests/test_body_fetch.py`

**Interfaces:**
- Consumes: `DownloadCache(directory, client, *, retry_delays)`（既有）
- Produces:
  - `DownloadCache.has(url: str) -> bool`
  - `class BodyFetchError(RuntimeError)`，屬性 `reason: str`，值為 `"robots 禁止"`、`"HTTP <狀態碼>"`、`"逾時"`、`"連線失敗"` 之一
  - `class BodyFetcher(cache: DownloadCache, *, user_agent: str, failure_log: Path, retry_failed: bool = False, min_interval: float = 1.0, clock: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep)`
  - `BodyFetcher.fetch(url: str) -> bytes`

- [ ] **Step 1: 寫失敗測試**

```python
def test_robots_disallow_blocks_fetch(tmp_path): ...
    # robots.txt 回 "User-agent: *\nDisallow: /private/"
    # fetch("https://a.test/private/x") 丟 BodyFetchError，reason == "robots 禁止"，文章網址未被請求

def test_robots_not_found_allows_fetch(tmp_path): ...
    # robots.txt 回 404 → fetch 成功回傳內容

def test_robots_server_error_blocks_fetch(tmp_path): ...
    # robots.txt 回 503 → reason == "robots 禁止"

def test_same_host_requests_are_spaced(tmp_path): ...
    # 假 clock 固定不動；連抓同主機兩篇，sleeper 收到 1.0
    # 抓已在快取的網址時 sleeper 不被呼叫

def test_failure_is_remembered_without_network(tmp_path): ...
    # 第一次 403 → reason == "HTTP 403"，寫入 failure_log
    # 換一個「任何請求都 raise」的 transport 重建 fetcher，再 fetch 同網址
    # 仍丟 reason == "HTTP 403"，且 transport 沒被呼叫

def test_robots_failure_is_remembered_without_network(tmp_path): ...
    # robots.txt 第一次回 503 → 「robots 禁止」，並寫入 failure_log（鍵是 robots.txt 網址）
    # 換成任何請求都 raise 的 transport 重建 fetcher，同主機 fetch 仍得「robots 禁止」且未連網

def test_retry_failed_refetches_and_clears_log(tmp_path): ...
    # retry_failed=True 時重抓，成功後 failure_log 不再含該網址

def test_user_agent_is_configured_name(tmp_path): ...
    # transport 收到的 User-Agent == "AI News Research"
```

每個測試以 `httpx.MockTransport` 組 client，`DownloadCache(..., retry_delays=())`。

- [ ] **Step 2: 執行確認失敗**

Run: `python -m pytest tests/test_body_fetch.py -q`
Expected: FAIL，`ModuleNotFoundError: news_rag.body_fetch`。

- [ ] **Step 3: 在 `DownloadCache` 加 `has(url) -> bool`（看快取檔是否存在）**

- [ ] **Step 4: 實作 `news_rag/body_fetch.py`**

robots.txt 經同一個 `DownloadCache` 取得並快取，用 `urllib.robotparser.RobotFileParser.parse` 判斷；4xx 視為全部允許，5xx／逾時／連線失敗視為全部禁止（同一主機只判一次，結果存在記憶體；robots.txt 的抓取失敗也以 robots.txt 網址為鍵寫進 `failure_log`，重建時不重新連網）。`failure_log` 是 `{url: reason}` 的 JSON，寫入用暫存檔加 `os.replace`。只有在 `cache.has(url)` 為假、真的要連網時才做主機間隔等待。User-Agent 由呼叫端建立的 `httpx.Client` headers 帶入（沿用 `prepare_research_news` 現有作法）。

- [ ] **Step 5: 執行確認通過**

Run: `python -m pytest tests/test_body_fetch.py tests/test_research_corpus.py -q`
Expected: 全部通過。

- [ ] **Step 6: 全套測試、ruff，commit**

```bash
git add news_rag/body_fetch.py news_rag/research_sources.py tests/test_body_fetch.py
git commit -m "抓正文時遵守 robots 並記住失敗，讓重建快照不必重新連網"
```

---

### Task 4: 建快照時補正文

**Files:**
- Create: `news_rag/body_fill.py`
- Modify: `news_rag/prepare_research_news.py`（設定欄位、CLI 參數、呼叫補正文、輸出失敗清單）
- Modify: `news_rag/research_sources.py:283-300`（`rss_news` 摘要改用 `<description>`）
- Modify: `data/news/ai-research-pilot.json`（加 `"fetch_bodies": true`）
- Test: `tests/test_body_fill.py`、`tests/test_research_corpus.py`

**Interfaces:**
- Consumes: Task 2 的 `extract_article`、`date_matches`、`ArticleError`；Task 3 的 `BodyFetcher`、`BodyFetchError`
- Produces:
  - `SHORT_BODY_CHARS = 200`
  - `@dataclass(frozen=True) class BodyFillResult: documents: list[ResearchDocument]; failures: list[dict[str, str]]; stats: dict[str, object]`
  - `fill_bodies(documents: list[ResearchDocument], fetcher: BodyFetcher) -> BodyFillResult`
  - `ResearchCorpusConfig.fetch_bodies: bool = False`
  - CLI：`python -m news_rag.prepare_research_news ... --retry-failed-bodies`
  - 快照輸出目錄多一份 `body-failures.jsonl`（不列入 manifest 的 `hashes`，因為 `import_research_news` 只接受既有的快照檔名；失敗統計改放進有雜湊的 `coverage.json`）
  - `coverage.json` 多一個 `"bodies"` 區塊：`{"fetched": int, "date_checked": int, "date_unchecked": int, "failed": {reason: int}}`

- [ ] **Step 1: 寫失敗測試（`tests/test_body_fill.py`）**

```python
def test_link_rss_item_gets_body_and_rights():
    result = fill_bodies([_doc(rights="link", body=None, published="2026-11-24")],
                         _fetcher({URL: _html(date="2026-11-24")}))
    doc, = result.documents
    assert doc.rights == "body" and doc.record.body.startswith("GPT-6")
    assert doc.available_at is None
    assert result.stats["fetched"] == 1 and result.stats["date_checked"] == 1

def test_date_mismatch_keeps_original_and_reports():
    result = fill_bodies([_doc(rights="summary", body=None, published="2026-11-24")],
                         _fetcher({URL: _html(date="2026-12-20")}))
    assert result.documents[0].record.body is None
    assert result.failures == [{"news_id": "n1", "url": URL, "reason": "日期不符"}]

def test_page_without_date_is_used_and_counted():
    result = fill_bodies([_doc(rights="summary", body=None)], _fetcher({URL: _html(date=None)}))
    assert result.documents[0].record.body is not None
    assert result.stats["date_unchecked"] == 1

def test_short_legacy_body_is_replaced():
    result = fill_bodies([_doc(rights="body", body="短片段")], _fetcher({URL: _html()}))
    assert len(result.documents[0].record.body) >= 200

def test_long_body_is_not_refetched():
    fetcher = _fetcher({})
    fill_bodies([_doc(rights="body", body="長" * 500)], fetcher)
    assert fetcher.requested == []

def test_sec_urls_are_skipped():
    result = fill_bodies([_doc(url="https://www.sec.gov/Archives/edgar/data/1/x-index.htm",
                               body=None)], _fetcher({}))
    assert result.failures[0]["reason"] == "SEC 由申報來源提供"

def test_fetch_error_reason_is_reported():
    result = fill_bodies([_doc(body=None)], _fetcher({}, error="HTTP 403"))
    assert result.failures[0]["reason"] == "HTTP 403"

def test_shared_url_fetched_once():
    fetcher = _fetcher({URL: _html()})
    result = fill_bodies([_doc(id="a", body=None), _doc(id="b", body=None)], fetcher)
    assert fetcher.requested == [URL]
    assert all(doc.record.body for doc in result.documents)
```

`_fetcher` 是測試內的假物件，提供 `fetch(url)` 並記錄 `requested`；`error` 參數讓它丟 `BodyFetchError(error)`。

- [ ] **Step 2: 在 `tests/test_research_corpus.py` 加整合測試**

```python
def test_prepare_fills_bodies_and_writes_failure_list(tmp_path): ...
    # 一個 jsonl 來源兩筆（一筆可抓、一筆 403）、config.fetch_bodies=True、MockTransport
    # 斷言：news.jsonl 中可抓那筆 rights == "body" 且有正文
    #       output/"body-failures.jsonl" 有一行 reason == "HTTP 403"
    #       coverage.json 的 bodies.fetched == 1
    #       import_research_news 匯入成功
    #       換成任何請求都 raise 的 transport 再跑一次，snapshot_id 相同

def test_rss_summary_uses_description(tmp_path): ...
    # RSS item 有 <description>，產生的 record.summary 等於描述文字；沒有描述時仍是「請參閱原始連結。」
```

- [ ] **Step 3: 執行確認失敗**

Run: `python -m pytest tests/test_body_fill.py tests/test_research_corpus.py -q`
Expected: FAIL（模組不存在、設定欄位不存在）。

- [ ] **Step 4: 實作 `news_rag/body_fill.py` 的 `fill_bodies`**

依序處理每篇：主機是 `www.sec.gov` 且正文缺或短 → 記失敗、不改；正文長度 ≥ `SHORT_BODY_CHARS` → 不改；否則 `fetcher.fetch` → `extract_article` → 有頁面日期就 `date_matches`。成功時以 `model_copy` 更新 `record.body`、`rights="body"`，其他欄位（含 `available_at`、`summary`）不動。同一網址的抽取結果在函式內記住，避免重複抽取。

- [ ] **Step 5: 修改 `prepare_research_news`**

`ResearchCorpusConfig` 加 `fetch_bodies: bool = False`。`prepare_research_news(config, *, output, retry_failed_bodies: bool = False)` 在 `_align_source_events` 之後、`_validate_entries` 之前，若 `config.fetch_bodies` 就另開一個與 `_load_all` 相同設定（User-Agent、timeout、follow_redirects）的 `httpx.Client`，建 `BodyFetcher(DownloadCache(config.cache, client), user_agent=config.user_agent, failure_log=config.cache / "body-failures.json", retry_failed=retry_failed_bodies)` 並呼叫 `fill_bodies`。`main()` 加 `--retry-failed-bodies` 旗標。`rss_news` 的 `summary` 改用 `entry.findtext("description")` 去頭尾空白後的值，空的話維持「請參閱原始連結。」。`data/news/ai-research-pilot.json` 加 `"fetch_bodies": true`。

- [ ] **Step 6: 執行確認通過**

Run: `python -m pytest tests/test_body_fill.py tests/test_research_corpus.py -q`
Expected: 全部通過。

- [ ] **Step 7: README 補建快照的依賴與 `--retry-failed-bodies` 說明；全套測試、ruff，commit**

```bash
git add news_rag/body_fill.py news_rag/prepare_research_news.py news_rag/research_sources.py data/news/ai-research-pilot.json tests/test_body_fill.py tests/test_research_corpus.py README.md
git commit -m "建研究快照時補抓正文，摘要不再是沒有正文時唯一的檢索文字"
```

---

### Task 5: 向量改存 sqlite-vec

**Files:**
- Modify: `news_rag/embeddings.py`（`rebuild_vectors`、`_search_rows`、`_semantic_scores`、`vector_rank`，新增 `_enable_vec`）
- Modify: `requirements-news-embedding.txt`、`requirements-dev.txt`（加 `sqlite-vec==0.1.9`）
- Test: `tests/test_news_retrieval.py`、`tests/test_vector_store.py`

**Interfaces:**
- Produces:
  - `_enable_vec(db: sqlite3.Connection) -> None`：載入 sqlite-vec，載完關閉 `enable_load_extension`
  - `news_passage_vectors.vector` 存 `sqlite_vec.serialize_float32(unit_vector(v))`
  - `_search_rows(db, allowed, snapshot, counts, query_blob: bytes) -> list[sqlite3.Row]`，每列含 `id, ordinal, start, end, score`，`score = 1 - vec_distance_cosine(vector, :query)`
  - `_semantic_scores(rows, min_score: float = 0.82) -> list[VectorHit]`（不再收查詢向量，排序規則不變：`(-score, id, ordinal or 0)`）
  - `vector_rank` 簽章不變

- [ ] **Step 1: 寫失敗測試（`tests/test_vector_store.py`）**

```python
def test_vectors_are_stored_as_float32_blobs(tmp_path):
    # rebuild_vectors 後所有 vector 欄位 typeof == 'blob'，長度 == 維度 × 4

def test_sqlite_scores_match_python_cosine(tmp_path):
    # 固定亂數種子的 50 個 8 維向量；vector_rank(min_score=-1.0) 的每個分數
    # 與 math.fsum 算出的 cosine 差 < 1e-5，排序與 Python 版一致

def test_legacy_json_index_falls_back_to_keyword(tmp_path):
    # 把 vector 改回 JSON 文字 → vector_rank 回傳 None

def test_missing_sqlite_vec_falls_back(tmp_path, monkeypatch):
    # monkeypatch 讓 import sqlite_vec 失敗 → vector_rank 回傳 None

def test_dimension_mismatch_falls_back(tmp_path):
    # 用 8 維建索引、用 4 維的 provider 查詢 → vector_rank 回傳 None
```

- [ ] **Step 2: 執行確認失敗**

Run: `python -m pytest tests/test_vector_store.py -q`
Expected: FAIL（向量仍是 JSON 文字）。

- [ ] **Step 3: 加依賴並安裝；實作 `_enable_vec` 與 blob 寫入**

`rebuild_vectors` 與 `vector_rank` 進資料庫後先呼叫 `_enable_vec`。`ImportError` 與 `sqlite3.Error` 已在 `vector_rank` 的 except 清單裡，維持退回全文搜尋。

- [ ] **Step 4: 改搜尋**

`vector_rank` 在比對 digest 前先查 `SELECT 1 FROM news_passage_vectors WHERE profile = ? AND strategy = ? AND typeof(vector) != 'blob' LIMIT 1`，有就回傳 `None`（舊格式視為過期）。正文與摘要兩種策略都改成以 `id IN (SELECT value FROM json_each(?))` 在 SQL 內過濾允許的 ID，分數在 SQL 內算，門檻與排序在 `_semantic_scores` 做。段落數核對（`expected` 比對）與 `_validate_offsets` 照舊。

- [ ] **Step 5: 修正因格式改變而失敗的既有測試**

只改測試裡直接寫入或修改 `vector` 欄位的部分（例如 `tests/test_news_retrieval.py:423` 的損壞情境仍要得到退回全文搜尋）。斷言的檢索結果不得修改；若有結果不同，停下來回報。

- [ ] **Step 6: 執行確認通過**

Run: `python -m pytest -q`
Expected: 全部通過。

- [ ] **Step 7: README 補安裝 `sqlite-vec` 與舊索引需重建的說明；ruff；commit**

```bash
git add news_rag/embeddings.py requirements-news-embedding.txt requirements-dev.txt tests/test_vector_store.py tests/test_news_retrieval.py README.md
git commit -m "向量改由 sqlite-vec 在資料庫內計算，正文增加後查詢不必把全部向量讀進 Python"
```

---

### Task 6: 舊快照等價檢查

**Files:**
- Create（不進版控）：`.cache/research/fulltext/vec.sqlite3`、`.cache/research/fulltext/vec-<題組>.json`、`.cache/research/fulltext/equivalence.py`、`.cache/research/fulltext/equivalence.json`

**Interfaces:**
- Consumes: Task 1 的三份基準報告

- [ ] **Step 1: 複製舊評測資料庫為 `vec.sqlite3`，用 Task 5 的程式重建正文與摘要索引，以 Task 1 Step 3 同一組指令跑三套題組，輸出 `vec-<題組>.json`**

- [ ] **Step 2: 寫 `equivalence.py` 逐題比對 `baseline-json-*` 與 `vec-*`**

比對 `keyword`、`hybrid`、`hybrid_evidence_exact` 三種模式的每題 `hits` 順序、`primary_evidence`、各命中欄位。差異只在 Global Constraints 允許的兩種邊界情況時列為「允許」，其餘列為「不一致」。同時輸出兩邊的 p50／p95。

- [ ] **Step 3: 執行**

Run: `python .cache/research/fulltext/equivalence.py`
Expected: 「不一致」為 0；若不為 0，停下來回報逐題差異，不進入 Task 7。

---

### Task 7: 建新快照並評測

**Files:**
- Create（不進版控）：`.cache/research/fulltext/snapshot/`（快照輸出）、`.cache/research/fulltext/new.sqlite3`、`.cache/research/fulltext/new-<題組>.json`、`.cache/research/fulltext/compare.json`
- Modify: `docs/superpowers/plans/2026-11-30-full-text-fetch-sqlite-vec.md`（文末加「實測結果」）

- [ ] **Step 1: 建新快照（真實連網，OpenAI 約 395 篇，預估 7 分鐘以上）**

Run: `python -m news_rag.prepare_research_news --config data/news/ai-research-pilot.json --output .cache/research/fulltext/snapshot`
Expected: 印出新的 snapshot ID；`snapshot/body-failures.jsonl` 存在；`coverage.json` 有 `bodies` 區塊。

- [ ] **Step 2: 確認可重現**

先設 `$env:HTTPS_PROXY = 'http://127.0.0.1:9'`、`$env:HTTP_PROXY = 'http://127.0.0.1:9'`，讓任何連網嘗試都會失敗，再跑一次同一指令。Expected: snapshot ID 與 Step 1 相同（代表成功內容、robots 結果與失敗紀錄都來自快取，失敗條目沒有重試）。跑完清掉這兩個環境變數。

- [ ] **Step 3: 以 backup 複製 `.cache/research/news-citation-evidence.sqlite3` 為 `new.sqlite3`，用 `python -c` 呼叫 `import_research_news` 匯入新快照，重建正文與摘要索引，記錄建索引時間與段落數**

- [ ] **Step 4: 以新 snapshot ID 跑三套題組，輸出 `new-<題組>.json`**

- [ ] **Step 5: 比較 `vec-*`（舊快照）與 `new-*`（新快照）**

逐題列出 Recall@5、摘要命中、實際顯示摘要、原文命中、前 20 召回、無答案判空、截止日後命中、p50／p95 的變化。Expected: 截止日後命中為 0；`hybrid_evidence_exact` 的 p95 ≤ 1.0 秒。p95 超過時進 Task 8，否則略過 Task 8。

- [ ] **Step 6: 在本計畫文末寫「實測結果」**

內容：抓取成功／失敗筆數（依來源、依原因）、日期核對通過與未核對筆數、新增段落數、建索引時間、等價檢查結果、新舊快照比較表，以及每個排名變動的原因。

- [ ] **Step 7: commit**

```bash
git add docs/superpowers/plans/2026-11-30-full-text-fetch-sqlite-vec.md
git commit -m "記錄補抓正文後的檢索評測，作為拿掉摘要前的依據"
```

---

### Task 8（條件式）: 預存語料 digest

只在 Task 7 Step 5 的 p95 超過 1.0 秒時執行。

**Files:**
- Modify: `news_rag/embeddings.py`、`news_rag/research_corpus.py`、`news_rag/import_news.py`
- Test: `tests/test_vector_store.py`

**Interfaces:**
- Produces: 新表 `news_corpus_digest(strategy TEXT PRIMARY KEY, digest TEXT NOT NULL)`，由匯入新聞、匯入或切換研究快照的同一個寫入交易更新；`vector_rank` 改讀這個值，不再每次查詢重算。

- [ ] **Step 1: 先量測**

用 `cProfile` 對新快照跑 `eval-news-passage-rerank`，確認 `_corpus` 是最大的耗時來源。若不是，停下來回報實際的瓶頸，不做本任務。

- [ ] **Step 2: 寫失敗測試**

```python
def test_stored_digest_matches_recomputed(tmp_path):
    # 匯入新聞與快照後，存好的 digest == _corpus(db, strategy)[0]

def test_import_without_rebuild_marks_index_stale(tmp_path):
    # 建索引後再匯入一筆新聞 → vector_rank 回傳 None（過期檢查沒有放寬）

def test_snapshot_switch_updates_digest(tmp_path):
    # 切換 current_research_snapshot 後 digest 跟著更新
```

- [ ] **Step 3: 執行確認失敗 → 實作 → 執行確認通過**

Run: `python -m pytest tests/test_vector_store.py -q`

- [ ] **Step 4: 重跑 Task 7 Step 4–5，更新「實測結果」；全套測試、ruff，commit**

```bash
git add news_rag/embeddings.py news_rag/research_corpus.py news_rag/import_news.py tests/test_vector_store.py docs/superpowers/plans/2026-11-30-full-text-fetch-sqlite-vec.md
git commit -m "語料 digest 改在寫入時計算，避免每次查詢都讀完整份正文"
```

## 實測結果

2026-11-30 以 `data/news/ai-research-pilot.json`（`fetch_bodies: true`）建新快照
`d6d4c9c626562f07196dded7a46ad1ff1ed63d3ae093d74cf20b6701005baa45`，連網建置約 9 分鐘。
設 `HTTPS_PROXY` 指向無效位址後重建，快照 ID 與 `news.jsonl` 完全相同，確認重建不連網。

### 補抓正文

| 結果 | 筆數 |
|---|---:|
| 補上正文（全部通過頁面日期核對，未核對 0） | 393 |
| 日期不符（openai.com 10、鴻海、台達電、證交所 PDF 各 1～2） | 14 |
| HTTP 403（pr.tsmc.com 全部 7 筆） | 7 |
| SEC 由申報來源提供 | 6 |
| 內容過短（openai.com） | 3 |

正文段落從 2,136 增為 4,099。失敗清單在 `.cache/research/fulltext/snapshot/body-failures.jsonl`。

### sqlite-vec 等價檢查（舊快照）

三套題組、三種模式逐題比對 JSON 版與 sqlite-vec 版：**不一致 0 題**（含 float32 邊界情況也沒有發生）。
`hybrid_evidence_exact` 的 p95 從 0.60～0.62 秒降到 0.15～0.18 秒。

### 新舊快照比較（同為 sqlite-vec）

| 題組／模式 | 指標 | 舊快照 | 新快照 |
|---|---|---:|---:|
| 主題組 `hybrid_evidence_exact` | Recall@5 | 68/78 | 69/78 |
| 同上 | 顯示摘要命中 | 20/20 | 20/20 |
| 同上 | 前 20 召回 | 75/78 | 76/78 |
| 主題組 `hybrid`（不選引文） | 顯示摘要命中 | 15/20 | 9/20 |
| 主題組 `keyword` | Recall@5 | 73/78 | 72/78 |
| 段落組 `hybrid_evidence_exact` | 原文命中 | 8/14 | 8/14 |
| 補充組 `hybrid_evidence_exact` | 無答案判空 | 3/6 | 3/6 |
| 全部 | 截止日後命中 | 0 | 0 |
| 三套 `hybrid_evidence_exact` | p95 | 0.15～0.18 秒 | 0.26～0.37 秒 |

p95 都低於 1.0 秒，Task 8（預存語料 digest）不執行。

逐題變化：

- `news-bis-en`：BIS 指引 PDF 補上正文後，正確文件從前 5 名外升到第 1 名。
- `filing-1-en`：前 20 候選多找回正確文件。
- `filing-15-en`（只用全文搜尋）：正確文件跌出前 5，被 SEC 申報擠下。該文件本身沒有改變，推測是新正文改變了全文索引的詞頻統計（未逐項驗證）。
- `hybrid` 模式顯示摘要命中 15 → 9：`filing-1-zh`、`filing-3-zh`、`news-bis-zh`、`news-gpt56-zh`、`news-haiku-zh`、`news-rubin-zh` 這 6 篇補上正文後，畫面改顯示正文段落，而不是人工中文摘要。逐篇核對後，**答案都在新正文裡**（例如 Haiku 頁面有「around 75% less」，鴻海月營收 PDF 有「45.73%」），但 E5 選中的段落不是含答案的那一段；6 篇中有 4 篇是中文問題對英文正文。開啟引文選擇（`hybrid_evidence_exact`）時仍會改用摘要，所以仍是 20/20。

### 後續要處理的發現

- 拿掉摘要前，要先解決「答案在正文裡、但沒選到那一段」：可以擴大候選段數，或接上已評測過的 Cohere 段落重排。
- 人工條目的 `language` 欄位記的是摘要語言（`zh`），補上的正文卻常是英文，跨語言統計會因此算錯。
- 台積電新聞稿對本工具的 User-Agent 一律回 403，需要另外討論取得方式。
