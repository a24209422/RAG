# 新聞正文切段與檢索實作計畫

> **執行技能**　依使用者選擇，以 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐項執行。

**目標**　保存各新聞版本的完整正文，讓問答能找回摘要未收錄的證據，並沿用原有的來源引用與歷史截止日。

**架構**　JSONL 匯入正文，SQLite 保存原文。建索引時切段、記錄起訖位置，並讓片段向量連回文章版本。檢索先選出可見版本，再以每篇最佳命中片段參與排序。

**技術**　Python、Pydantic、SQLite、現有本機 `multilingual-e5-small`、pytest。

**設計依據**　對話已選擇按自然段落分組、按句拆長段、第一版零重疊。新聞版本、引用與日期規則沿用 [Demo 設計](../specs/2026-11-27-ai-news-rag-demo-design.md)。

## 全域規則

- 保留完整正文與原始段落。長度目標為 200–300 tokens，硬上限為 400 tokens，包含 `passage:`、標題、小標及模型特殊 token。使用本機模型的 tokenizer 計算未截斷的長度。
- `seed.jsonl` 和 `update.jsonl` 都能含正文，原有摘要資料仍可匯入。正文補錄限有證據能確認屬於該歷史版本的原文。若只能取得後續修訂版，使用新 ID 與可證明的 `revision_public_at`。
- 引用仍使用新聞版本 ID。來源 URL、公開時間、時區、主題、版本選擇和轉載去重沿用既有規則。首版正文檢索走向量路徑，關鍵字搜尋沿用既有全文欄位。
- 使用相同資料快照、模型、查詢與排序規則比較摘要向量和正文向量。依題組檢查切段效果後，再決定是否調整大小、重疊或分數門檻。
- 依 `AGENTS.md` 使用中文註解與 commit 訊息。各項依測試先紅後綠的順序執行。

## 審查重點

- 舊資料庫重跑原批次仍計為 `unchanged`，補錄後重跑摘要批次也會保留正文。由任務 1 測試。
- 中文長句、CRLF 換行和極長標題仍符合 400-token 上限，且切片可回讀原文。由任務 2 測試。
- 補錄正文時若正好在建索引，新的向量快照必須拒絕提交。由任務 3 測試。
- 同篇多塊只占一個搜尋名額，截止日後版本的片段與相鄰段落都不可進入答案。由任務 4 測試。
- 只命中文章 ID、卻沒有找出包含答案的段落時，正文證據指標計為未命中。由任務 5 測試。

## 檔案分工

| 檔案 | 職責 |
| --- | --- |
| `news_rag/models.py`、`news_rag/import_news.py` | 正文欄位、向下相容、同版本補錄與交易 |
| `news_rag/chunking.py` | 切段、token 預算、原文位置 |
| `news_rag/embeddings.py` | 模型 tokenizer、策略選擇、索引快照與片段排序 |
| `news_rag/retrieval.py`、`news_rag/answer.py` | 文章排序、證據選取與回答 |
| `news_rag/evaluate.py`、`data/news/eval-body.jsonl` | 比較兩種向量策略與正文證據 |
| `data/news/seed.jsonl`、`data/news/update.jsonl`、`README.md`、`docs/design-notes.md` | 可核對的示範資料、操作與驗收說明 |

## 任務 1　保存正文並支援既有資料庫

**介面**　`NewsRecord.body: str | None = None`。沿用 `import_jsonl(store: NewsStore, path: Path) -> ImportResult`，新增計數 `backfilled: int = 0`。CLI 只在有補錄時輸出 `backfilled`，保留舊版無補錄時的 JSON 輸出。

- [ ] 在 `tests/test_news_import.py` 新增 `test_legacy_record_can_be_replayed_and_backfilled`。直接植入省略 `body` 的舊 SQLite payload，斷言原批重跑為 `unchanged == 1`、補錄為 `backfilled == 1`、原批再次重跑為 `unchanged == 1`，存下的原文包含原本的換行及首尾空白。
- [ ] 新增 `test_conflicting_body_rolls_back_backfill_batch`。同批先補錄一筆，再用同 ID 改寫另一筆已有正文，斷言衝突包含檔名與行號，且第一筆也未寫入。另驗證空白正文報錯、修改既有摘要仍報錯，以及新版本可以獨立保存正文。
- [ ] 執行 `python -m pytest -q tests/test_news_import.py`，確認新案例因正文欄位或補錄行為尚未實作而失敗。
- [ ] 在 `models.py` 用欄位級設定保留 `body` 原始字元，拒絕全空白。沿用 `news.record` 的 JSON 欄位保存正文。`import_news.py` 比較已解析的 `NewsRecord`，允許其他欄位相同時由無正文補成有正文。摘要舊批次重送時保留既有正文。兩份不同正文報同 ID 衝突，由現有交易整批回滾。
- [ ] 執行 `python -m pytest -q tests/test_news_import.py tests/test_news_cli.py`，預期全數通過。提交訊息 `保留新聞原文並支援歷史語料補錄`。

## 任務 2　切段並保留原文位置

**介面**　建立 `news_rag/chunking.py`。`BodyChunk` 包含 `ordinal: int`、`start: int`、`end: int`、`heading: str | None`、`text: str`。`chunk_body(title: str, body: str, count_tokens: Callable[[str], int]) -> list[BodyChunk]`。`text` 是送進文檔 embedding 的文字，`start` 與 `end` 是原文的 Python 字元索引，採左閉右開。

- [ ] 建立 `tests/test_news_chunking.py`。`test_short_article_stays_in_one_chunk` 驗證兩個相鄰短段合為一塊，原文切片含段間換行。`test_chunks_preserve_sections_and_offsets` 驗證小標切開小節、CRLF 可還原及 `left.end <= right.start`。`test_long_chinese_sentences_respect_full_token_budget` 驗證句尾優先和單一長句的分割備援，並對每塊斷言 `count_tokens(f"passage: {chunk.text}") <= 400`，重組後保留全部非空白正文。`test_long_context_prefix_leaves_room_for_body` 用超長標題與小標證明可產生正文片段。
- [ ] 執行 `python -m pytest -q tests/test_news_chunking.py`，確認因切段模組尚未實作而失敗。
- [ ] 以空白行辨識段落，辨識正文中獨立成行的 Markdown `#` 至 `######` 小標。保留小標原文，僅在 chunk 的 embedding 文字加上當前小標。同一小節併段至接近 300 tokens，保留能放進 400 tokens 的完整單段。超長段以中文和英文句尾作邊界，單句仍太長時按原文字元逐步縮短至上限內。極長標題或小標只截短 embedding 用的前綴，將前綴限制在 100 tokens 並保留原文與 metadata。每次輸出檢查完整輸入長度，依原文順序從 `ordinal=0` 編號，正文片段零重疊。
- [ ] 執行 `python -m pytest -q tests/test_news_chunking.py`，預期全數通過。提交訊息 `讓正文片段保留段落與可信引用位置`。

## 任務 3　建立兩種可重現的向量快照

**介面**　`IndexStrategy = Literal["summary", "body"]`。`LocalEmbedding.count_tokens(text: str) -> int` 以同一模型 tokenizer 計算，含特殊 token 且 `truncation=False`。`rebuild_vectors(store: NewsStore, provider: EmbeddingProvider, *, strategy: IndexStrategy = "body") -> int` 回傳向量筆數。`vector_rank(db, allowed: set[str], provider: EmbeddingProvider, query: str, *, strategy: IndexStrategy = "body") -> list[VectorHit] | None`。`VectorHit` 包含 `id: str`、`ordinal: int | None`、`score: float`、`start: int | None`、`end: int | None`，其中 `id` 是新聞版本 ID。`None` 的 `ordinal` 及位置代表摘要向量。

- [ ] 擴充 `tests/test_news_retrieval.py` 的測試向量器，加上可重現的 token 計數。新增測試斷言同一資料庫可分策略建索引、有正文的版本產生多個向量、缺正文時只產生摘要向量、重建 `summary` 仍能查 `body`。補錄正文後斷言摘要索引可用、正文索引失效。建索引時插入或補錄正文，斷言寫入中止。刪除一個既有 chunk，斷言正文向量查詢退回全文搜尋。擴充 `test_e5_cli_rebuilds_searchable_vectors` 驗證 `--strategy summary` 與預設 `body`。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py tests/test_news_cli.py`，確認新案例因索引仍為單一策略而失敗。
- [ ] `summary` 使用原有「標題＋摘要」，`body` 對有正文的文章使用片段，對缺正文的文章使用「標題＋摘要」。在 `embeddings.py` 使用新表保存 profile、策略、文章版本 ID、片段序號、原文位置與向量，摘要列以儲存層的 `-1` 作序號。保留舊表資料，新版缺快照時回到關鍵字搜尋。
- [ ] 使用模型 profile、策略、索引格式與切段規則版本區隔快照。語料指紋使用按 ID 排序的策略輸入，正文策略用標題和原文，缺正文時用標題與摘要。摘要策略只用 ID、標題和摘要。記錄每個文章版本的預期向量數，查詢用數量與連續序號辨識缺片。重建沿用交易內再次檢查語料指紋的做法，同一交易替換該策略快照。查詢沿用 cosine `0.82` 門檻，按分數降序、ID 與序號升序排序。CLI 加上 `--strategy {summary,body}`。
- [ ] 調整 `retrieve`，將 `VectorHit.id` 轉成按首次出現去重的文章排名。讓既有 `test_damaged_vector_index_uses_keyword_results` 改為破壞新快照中的向量，保留它原有的降級斷言。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py tests/test_news_cli.py`，預期全數通過。提交訊息 `讓向量快照隨正文和切段規則重建`。

## 任務 4　把命中段落傳進回答

**介面**　`retrieve(..., strategy: IndexStrategy = "body") -> RetrievalResult`。`RetrievalResult.passages: dict[str, PassageEvidence]` 預設空字典。`PassageEvidence` 包含 `match: str`、`context: str`、`start: int`、`end: int`。`neighbor_span(db: sqlite3.Connection, profile: str, strategy: IndexStrategy, hit: VectorHit) -> tuple[int, int]` 由索引讀取同版本相鄰片段的合併範圍。保留 `AnswerGenerator.generate(question, evidence)` 的兩參數呼叫，透過保有文章序列行為的 `AnswerEvidence(records: Sequence[NewsRecord], passages: Mapping[str, PassageEvidence])` 傳遞段落。

- [ ] 在 `tests/test_news_retrieval.py` 新增 `test_body_hits_are_grouped_by_visible_article`。讓同篇三塊得分最高，另有第二篇合格文章和截止日後才公開的版本。斷言前兩個名額是兩篇不同文章，段落屬於當時可見版本，未來版本的原文未出現在 `match` 或 `context`。另測試首塊、末塊及文章只一塊時的補讀範圍。
- [ ] 在 `tests/test_news_api.py` 新增 `test_body_match_reaches_evidence_and_generator`。用測試向量器命中有獨特內容的正文，斷言離線 `statements` 顯示該段文字，模擬生成器收到同一段證據，兩種模式的引用都是新聞版本 ID。原摘要仍出現在時間軸，摘要舊資料的輸出契約由現有測試覆蓋。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py tests/test_news_api.py`，確認新案例因正文證據尚未傳遞而失敗。
- [ ] 沿用歷史截止日、版本與主題篩選，以文章最佳 chunk 的排名融合關鍵字結果，維持轉載去重。在同一個 SQLite 讀取交易內，對最後選中的文章從同版本各補讀至多一個前後片段，作為生成上下文。角色問題的證據篩選也讀取正文，避免正文才提到的職稱被先排除。
- [ ] 離線回答有正文命中時顯示命中片段，其餘沿用摘要。生成模式在既有證據 payload 加入命中片段與補讀上下文，摘要時間軸及來源驗證沿用現有欄位。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py tests/test_news_api.py`，預期全數通過。提交訊息 `讓回答引用當時已公開的正文段落`。

## 任務 5　用固定正文題驗收

**介面**　在 `news_rag/evaluate.py` 增加 `--compare-body`。只有明確開啟時才新增 `summary` 與 `body` 兩個混合檢索結果，使用同一模型與資料庫中的兩份快照。正文題可使用 `relevant_passages`，每項包含 `id` 與 `quote`。以 `evidence_hit_at_5` 報告有相關片段標註的題目中，至少一段命中標註引文的比例。

- [ ] 在 `tests/test_news_eval.py` 新增 `test_article_hit_does_not_count_as_passage_hit`。同一題兩策略都命中文章時，摘要策略的 `recall_at_5` 是 `1.0`、`evidence_hit_at_5` 是 `0.0`，正文策略兩項皆為 `1.0`。正文引文須在命中的 `match`，補讀的 `context` 不計入。再驗證缺任一策略索引時 CLI 回傳明確的重建錯誤。
- [ ] 執行 `python -m pytest -q tests/test_news_eval.py tests/test_news_cli.py`，確認新案例因比較模式尚未實作而失敗。
- [ ] 使用現有 `retrieve` 與 `metrics` 計算兩種策略的 `Recall@5`、重複命中及截止日後命中；加上正文證據命中率與逐題結果。測試模式沿用可注入向量器。輸出保留現有語料、模型與題組指紋。
- [ ] 在 `seed.jsonl` 和 `update.jsonl` 各選至少一筆來源能核對、可收錄全文的新聞，補入該版本的正文。`eval-body.jsonl` 至少加入三題，涵蓋摘要未提的細節、精確原文措辭，以及歷史截止日。用實際來源的逐字短引文作標註，每題驗證引文確實在對應正文。取不到特定歷史版本時，改用可核對的來源。
- [ ] 更新 `README.md` 和 `docs/design-notes.md`，記錄正文格式、補錄條件、索引重建和比較方式，以及正文關鍵字搜尋仍沿用現有欄位的範圍。
- [ ] 執行 `python -m pytest -q tests/test_news_eval.py tests/test_news_cli.py`，預期全數通過。提交訊息 `用固定新聞正文題驗證段落檢索`。

## 整體驗收

- [ ] 在專用本機資料庫匯入 `seed.jsonl` 和 `update.jsonl`，各以 `python -m news_rag.embeddings --db <db> --model-dir <model-dir> --strategy summary` 與 `--strategy body` 建立索引。對 `data/news/eval.jsonl` 及 `data/news/eval-body.jsonl` 執行 `python -m news_rag.evaluate --db <db> --questions <題組> --snapshot-date 2026-11-27 --model-dir <model-dir> --compare-body`。
- [ ] 確認兩種策略的 `after_cutoff_hits` 都為 `0`，原有離任、代理、復職與 Rubin 案例仍有支持證據。人工核對至少一題正文細節可從命中段落直接得到答案。記錄兩組 `Recall@5` 與 `evidence_hit_at_5` 的實測值，據此判斷是否需要調整參數。模型或可核對的正文未就緒時，明確標記實測缺項。
- [ ] 執行 `python -m pytest -q`、`python -m ruff check .`，以及在 `frontend/` 執行 `npm run lint` 與 `npm run build`。確認四項命令的實際結果再交付。
