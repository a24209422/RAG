# AI 新聞追蹤 RAG Demo 實作計畫

> 實作時使用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development`，逐項執行核取清單。

**目標**　做出可在本機重現的繁體中文新聞問答 Demo，涵蓋台灣 AI 伺服器與晶片供應鏈，以及全球 AI 重大事件。

**架構**　由 Git 追蹤的 JSONL 匯入獨立 SQLite 資料庫，保存新聞版本、全文索引與本機向量索引。檢索先選出截止日前可見的版本，再融合全文與向量排名、整理重複轉載，最後交給證據展示或模型生成模式。

**技術**　Python 3.13、FastAPI、React、TypeScript、SQLite FTS5、本機 Sentence Transformers、pytest。

**設計**　[AI 新聞追蹤 RAG Demo](../specs/2026-11-27-ai-news-rag-demo-design.md)。計畫採用規格後續討論的混合檢索。全文搜尋保留為基準組與缺少本機模型時的降級路徑。

## 共通條件

- 固定語料及手動批次匯入。首批以 20 至 40 筆真實資料為目標，每筆使用自寫摘要及可核對的原文連結。公司公告、監管申報與媒體報導均保留來源類型。
- 單題問答，可選主題和截止日。截止日以台北時間解讀，來源日期依其原始時區處理。初始批次與更新批次都能重跑。
- 本機預設模式使用固定語料。生成模式可配置；報告分別呈現離線、真實向量與真實模型的驗證結果。
- 實作從有已提交基礎的隔離工作區開始。這份計畫以 `24668e8` 為基準，不依賴目前工作目錄中未提交的掃描器改動。整合現有 FastAPI 路由與 React 入口時，先對照實際基礎版本，逐項提交指定檔案。
- 註解和 commit 訊息用中文，說明決策原因。交付前跑 `python -m pytest -q`、`python -m ruff check .`、`npm run lint` 和 `npm run build`，後兩項在 `frontend/` 執行。

## 檔案配置

| 職責 | 檔案 |
| --- | --- |
| 新聞模型、資料庫與批次匯入 | `news_rag/models.py`、`news_rag/store.py`、`news_rag/import_news.py`、`news_rag/__init__.py` |
| 初始與更新語料 | `data/news/seed.jsonl`、`data/news/update.jsonl` |
| 本機向量、日期及主題檢索、去重 | `news_rag/embeddings.py`、`news_rag/retrieval.py`、`requirements-news-embedding.txt` |
| 問答與 API | `news_rag/answer.py`、`api/news_settings.py`、`api/routers/news.py`、`api/main.py`、`.env.example`、`requirements.txt` |
| 新聞首頁 | `frontend/src/App.tsx`、`frontend/src/api.ts`、`frontend/src/components/NewsAsk.tsx`、`frontend/src/index.css`、`frontend/index.html` |
| 評估與操作文件 | `news_rag/evaluate.py`、`data/news/eval.jsonl`、`README.md`、`docs/design-notes.md` |

## 優先審閱

- 批次後段資料有錯或同一網址版本互相衝突時，先前資料和 FTS 索引一致（任務 1）。
- 美國來源只有日期時，以來源當地日終視為可見，並按台北截止日正確處理跨日（任務 1）。
- 同一 URL 的新版本改了主題時，歷史查詢選當時可見版本，較新的查詢依新版本的主題判斷（任務 2）。
- 匯入更新後，舊向量快照不會與新語料混排。介面顯示全文搜尋，評估明確標記向量未執行（任務 2、5）。
- 模型回傳未提供的證據 ID，或嘗試引用截止日後的資料時，畫面只呈現本次檢索允許的證據（任務 3、4）。

## 任務 1　匯入固定語料與新聞版本

**檔案**　新增檔案配置的資料模型、資料庫、匯入命令、`seed.jsonl`、`update.jsonl` 和 `tests/test_news_import.py`。在 `requirements.txt` 加入 `tzdata==2026.3`，供 Windows 上的 IANA 時區解析。

**介面**　`NewsStore(path: Path)` 提供 `connection() -> AbstractContextManager[sqlite3.Connection]`。`import_jsonl(store: NewsStore, path: Path) -> ImportResult` 回傳 `inserted`、`unchanged`。命令 `python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/seed.jsonl` 印出兩個計數，錯誤帶檔名及行號並以非零結束。

- [ ] 寫匯入測試。匯入同一批兩次，第二次 `inserted == 0`、`unchanged == len(seed)`，資料筆數與 FTS 命中 ID 相同。無效第二行或衝突版本令整批回滾。帶 `utm_source` 和片段的來源 URL 與原 URL 對應同一文章。美西 `2026-11-23` 的日期精度資料在台北 `2026-11-23` 日終仍不可見，隔日則可見。
- [ ] 執行 `python -m pytest tests/test_news_import.py -q`，先確認匯入介面缺失時失敗。
- [ ] 定義 `NewsRecord`。欄位為 `id`（穩定版本 ID）、`url`、`title`、`summary`、`publisher`、`source_kind`（`filing`、`company`、`media`）、`language`（`zh`、`en`）、`topics`（`Topic` 的值為 `taiwan_supply_chain` 或 `global_ai`）、`aliases`、`published_at`、`source_timezone`、`event_id`、`claim_status`（`confirmed`、`reported`、`unconfirmed`）及選用的 `event_date`、`event_stage`、`revision_public_at`、`syndication_key`。發布及修訂公開時間允許 ISO 日期或有時區的時間。保留原值與精度，轉換 `visible_at` 為 UTC，日期以來源當地日終計算。有修訂時間時以新版公開時間為準。驗證 HTTP(S) 原文連結、已知時區與欄位。正規化 URL 時去除片段、`utm_*` 等已知追蹤參數，保留其他查詢參數。
- [ ] 建立 SQLite 版本表、主題關聯及 trigram FTS5。以版本 ID、正規化 URL 與 `visible_at` 約束重試及衝突。同 ID 同內容可重入，改動已登錄版本或重複同一 URL 的可見時間則拒絕。先解析整批，再以同一個 SQLite 寫入交易更新版本、主題和全文索引。有效的後續舊稿補錄仍可作為較早版本使用。
- [ ] 整理可核對的種子資料。用兩則 8-K 及公告驗證黃仁勳離任、代理與復職，將復職資料置於更新批次。以 NVIDIA、台廠與產業媒體資料覆蓋 Vera Rubin，另包含可核對的全球模型發布與合作。`event_stage` 保存如「宣布」「開始量產」「已出貨」的原意；公司代工或合作角色依原始證據填寫。
- [ ] 重跑上述測試，再以一個空白資料庫依序匯入 seed、update、update。預期最後一次新增 0 筆。只提交本任務檔案，訊息 `讓新聞語料可重複匯入與回看`。

## 任務 2　日期篩選、混合排序與去重

**檔案**　新增 `news_rag/embeddings.py`、`news_rag/retrieval.py`、`requirements-news-embedding.txt`、`tests/test_news_retrieval.py`，擴充 `news_rag/store.py`。

**介面**　`rebuild_vectors(store: NewsStore, provider: EmbeddingProvider) -> int` 也以 `python -m news_rag.embeddings --db PATH --model-dir PATH` 提供。`retrieve(store: NewsStore, query: str, *, topic: Topic | None = None, as_of: date | None = None, limit: int = 5, provider: EmbeddingProvider | None = None, variant: Literal['baseline', 'filtered', 'demo'] = 'demo', now: datetime | None = None) -> RetrievalResult` 回傳 `hits: list[NewsRecord]` 與 `mode: Literal['keyword', 'hybrid']`。`EmbeddingProvider` 提供 `profile_key: str`、`embed_documents(texts: Sequence[str]) -> list[list[float]]` 和 `embed_query(text: str) -> list[float]`。

- [ ] 寫 `test_cutoff_applies_to_both_rankings`、`test_topic_filter_runs_after_revision_selection`、`test_syndication_keeps_new_stage`、`test_stale_vectors_fall_back`、`test_rebuild_rejects_concurrent_import`、`test_unknown_query_has_no_evidence`。測試用可注入的小型向量器，固定時鐘與證據 ID。即使復職向量相似度最高，查 `2026-11-20` 時，全文和混合結果的 ID 都只能包含離任及代理文件。更新後切換主題時，舊版只在歷史查詢命中。舊索引降級為 `keyword`，重建中有同步寫入則拒絕替換索引。轉載只留一筆，後續階段和相似的獨立報導都留下。`黃仁勳`／`Jensen Huang` 都命中離任資料，控制題回傳空結果。
- [ ] 執行 `python -m pytest tests/test_news_retrieval.py -q`，先確認新介面缺失時失敗。
- [ ] 實作日期和主題查詢。台北截止日換為隔天零時的排除上界，有效上界不超過目前時刻。先按時間選出各 URL 最新的可見版本，再套用主題，全文與向量都只排名這批 ID。使用中英別名擴充正規化查詢。FTS 詞條須轉義且以參數輸入，低於三字的詞以同一批合格資料作字面比對。`baseline` 保留主題與別名，以語料快照當時的最新版本做全文排名；`filtered` 加日期與去重；`demo` 在相同候選集額外加入向量分支。
- [ ] 實作小語料的平面向量索引。以 SQLite 表保存版本 ID、向量及模型指紋，對合格候選集精確計算 cosine，相同分數以 ID 排序。模型指紋包含模型版本、tokenizer 與權重雜湊及維度，索引指紋包含每個版本 ID 與標題、摘要。日期候選、全文和向量使用同一個資料庫讀取快照。遇到壞向量、索引陳舊或模型不可用時回到全文模式。重建採單一寫入交易，重新確認語料指紋才替換向量。實體模型使用固定 revision 的多語 MiniLM，鎖定 `sentence-transformers==6.0.1`，從本機目錄載入。 [模型卡](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) · [固定 revision](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)
- [ ] 合併全文與向量名次，使用 RRF `1 / (60 + rank)`。向量單獨命中先用 `cosine >= 0.50` 作 Demo 門檻，再用任務 5 的控制題報告誤召回。依排名保留可信 `syndication_key` 的代表來源。同事件、同階段、同事件日的同語言報導，若正規化摘要相同且標題完全相同或字元 trigram Jaccard 至少 `0.90`，也視為同稿。保留事實摘要有差異的報導。先去重再取前五筆。
- [ ] 重跑上述測試。用真實模型重建後確認 `mode == 'hybrid'`，更新語料後確認退回 `keyword`，重建後恢復 `hybrid`。只提交本任務檔案，訊息 `讓檢索尊重歷史截止日並保留事件更新`。

## 任務 3　附引用的回答 API

**檔案**　新增 `news_rag/answer.py`、`api/news_settings.py`、`api/routers/news.py`、`tests/test_news_api.py`，修改 `api/main.py`、`.env.example`、`requirements.txt`。

**介面**　`POST /news/ask` 接收 `{question, topic?, as_of?}`。`question` 去除前後空白後為 1 至 500 字，日期為 `YYYY-MM-DD`。回傳 `{status, answer_mode, retrieval_mode, statements, timeline, sources}`。`status` 為 `ok` 或 `insufficient`，`answer_mode` 為 `evidence` 或 `generated`。每條 `Statement` 包含 `{text, source_ids}`，時間軸項目含 `{event_date, stage, text, source_ids}`，缺事件日期可為 `null`。來源包含 `{id, title, url, publisher, source_kind, claim_status, published_at, visible_at}`。

- [ ] 寫 `test_two_nvidia_announcement_dates`、`test_cutoff_excludes_reinstatement_everywhere`、`test_empty_index_and_no_hit`、`test_invalid_generator_citations_fall_back`、`test_generator_timeout_falls_back`、`test_valid_generator_uses_retrieved_source` 及 `test_rejects_invalid_request`。斷言主要日期為 `2026-11-11` 與 `2026-11-22`，至少有一筆引用發布於 `2026-11-12`、一筆發布於 `2026-11-23`。查 `2026-11-20` 時，輸出含 Colette Kress，且 `statements`、`timeline`、`sources` 排除復職證據。空資料與無命中時 `status == 'insufficient'`，所有引用都存在於 `sources`。模型輸出未知 ID 或逾時則 `answer_mode == 'evidence'`，合法輸出則為 `generated`。使用 HTTP 模擬傳輸，測試以固定時鐘執行。
- [ ] 執行 `python -m pytest tests/test_news_api.py -q`，確認路由缺失時回應 404，讓測試先失敗。
- [ ] 實作 `build_answer(query: str, result: RetrievalResult, generator: AnswerGenerator | None = None) -> NewsAnswer`。`AnswerGenerator.generate(question: str, evidence: Sequence[NewsRecord]) -> list[Statement]` 只接收本次候選證據。證據模式以標明來源及確認程度的摘要呈現已知資訊，無證據則回傳 `insufficient`。時間軸依事件日及公開時間排序，未知事件日獨立標示。同事件、同階段及同日可共用一列並保留來源，日期歧異時呈現各自出處。來源 ID 與 URL 一律從後端候選對應，生成字串按純文字呈現。
- [ ] 實作設定與上游介面。`NEWS_DB_PATH` 預設 `data/ai-news.sqlite3`，`NEWS_EMBED_MODEL_DIR` 指向本機模型。`NEWS_CHAT_URL` 和 `NEWS_CHAT_MODEL` 同時設定時啟用生成。用 `httpx==0.28.1` 發送 Chat Completions 格式請求至設定的完整 URL，金鑰由選用的 `NEWS_CHAT_API_KEY` 提供，逾時 15 秒。要求 JSON 陳述與有效來源 ID。無效格式、未知引用、連線失敗或逾時回傳離線證據與實際模式。
- [ ] 將新聞路由掛在既有 FastAPI，沿用 CORS 與 `/health`。重跑上述測試，確認兩個旗艦案例和格式驗證。只提交本任務檔案，訊息 `以可核對證據回答新聞問題`。

## 任務 4　新聞首頁

**檔案**　修改檔案配置列出的前端檔案。`askNews(input: NewsAskRequest, signal?: AbortSignal): Promise<NewsAskResponse>` 沿用 `frontend/src/api.ts` 的 API URL 環境設定，型別欄位與任務 3 相同。

- [ ] 先開現有首頁記錄基準。確認新聞範例、日期篩選與引用流程目前不可用。
- [ ] 實作 `NewsAsk` 並由 `App` 顯示。畫面提供問題、主題、截止日、黃仁勳及 Vera Rubin 範例。結果區顯示實際檢索／生成模式、證據摘要、事件日期與發布日期、來源連結、資料不足和可重試錯誤。新請求取消舊請求，舊結果不得覆蓋新問題。引用由來源 ID 對應到 API 回傳的 HTTP(S) 網址。
- [ ] 在 `frontend/` 執行 `npm run lint`、`npm run build`。以本機後端和瀏覽器測試手機／桌面、成功與資料不足狀態。先查完整人事異動，再選 `2026-11-20`，確認畫面只顯示代理及可用舊來源。交叉查詢 Vera Rubin，並用快速切換的兩個問題驗證結果不串題。只提交本任務檔案，訊息 `讓使用者依日期追查新聞來源`。

## 任務 5　凍結題組與端到端驗收

**檔案**　新增 `news_rag/evaluate.py`、`data/news/eval.jsonl`、`tests/test_news_eval.py`，修改 `README.md`、`docs/design-notes.md`。

**介面**　`python -m news_rag.evaluate --db PATH --questions data/news/eval.jsonl --snapshot-date 2026-11-27 [--model-dir PATH]` 輸出各策略的 JSON 指標及逐題證據 ID。`--snapshot-date` 以台北當日最後一微秒注入檢索時鐘。配置 `--model-dir` 時，向量欠缺或過期應以非零返回，避免將全文降級誤認為混合檢索。

- [ ] 寫 `test_eval_metrics_on_known_rankings`，固定兩題其中一題召回全部、另一題召回一半，預期平均 `recall_at_5 == 0.75`；另以已知轉載與一筆晚於截止日的命中，驗證 `duplicate_hits` 和 `after_cutoff_hits`。寫 `test_eval_flags_missing_hybrid_index`，驗證未建向量及過期索引的結果。
- [ ] 執行 `python -m pytest tests/test_news_eval.py -q`，先確認評估介面缺失時失敗。
- [ ] 加入至少 12 道標註題。每題包含 `id`、`question`、`topic`、`as_of`、`relevant_ids`，另標註同稿群供計數，包含無關查詢、姓名別名、發布與生效日期不同、轉載及後續更新。固定從 seed 再匯入 update，比較 `baseline`、`filtered`，有正式向量時另報 `demo`。Recall@5 只平均有相關證據的題；空標註題另報無證據判定。報告語料雜湊、題組雜湊、模型指紋與使用的策略。
- [ ] 在 README 放可複製的安裝、匯入、重建與啟動命令。記錄 11 月 11 日／22 日的生效日期和 11 月 12 日／23 日的發布日期如何驗收，及兩個旗艦案例的證據。重跑評估測試，從新資料庫跑完整 Demo，記錄離線、真實向量與已設定的真實生成各自的結果。比較指標時以同一資料快照為準，至少確認 Demo 歷史題的 `after_cutoff_hits == 0`。
- [ ] 依共通條件跑四項 repo 驗證，檢查修改只在計畫範圍內。只提交本任務檔案，訊息 `固定 AI 新聞示範題組與驗收流程`。
