# 新聞引文選擇與 SEC 申報檢索實作計畫

> 依已選定的 Native 方式使用 `superpowers:executing-plans`，逐項執行並核對結果。

**目標**　讓新聞內容問答引用真正支持問題的原文段落或摘要，並讓明確指定的 SEC 申報進入前五筆來源。

**架構**　一般新聞沿用全文與 E5 的 RRF 排名，選出文章後才比較每篇的引文。明確指定單一公司、表單和申報日的題目，先依欄位收窄候選。跨語言文章重排獨立評測。

**技術**　Python、SQLite、現有 E5 正文及摘要索引、FastAPI、React、pytest。

**設計依據**　採用下方的設計決策及[正文分段與引用](../../design-notes.md#正文分段與引用)。[前次 BGE 實驗](2026-11-28-news-citation-rerank.md)提供比較流程與固定題組。

## 設計決策

| 固定研究快照 | RRF | RRF 前 20 篇交給 BGE 重排 |
| --- | ---: | ---: |
| 來源 Recall@5 | 68/78 | 67/78 |
| 摘要命中 | 20/20 | 19/20 |
| 正文命中 | 2/3 | 2/3 |
| SEC 題組 Recall@5 | 19/19 | 13/19 |
| 跨語言題組 Recall@5 | 29/39 | 35/39 |
| 本機 CPU warm p95 | 0.64 秒 | 23.39 秒 |

- **先選引文。** 台積電合併營收題的正確文章原本排名第三，摘要有「1.494 兆元」，E5 選出的正文卻在談「79%」先進製程。每篇保留一則摘要，並讓最多三段有位置的正文與它比較。只有摘要的文章也能提供有標示的證據。
- **辨識明確的 SEC 申報。** 中英文問題都須能解析出唯一申報人、完整表單代碼及與申報動詞相連的完整日期。三項都成立才比對文件欄位。用官方 `filingDate` 比對日期，沿用原本的公開時間計算可見性。
- **跨語言另做對照。** 台積電先進製程英文題的正確文章原本排第十。先量到引文選擇的效果，再測試讓有跨語言正文證據的文章進入前五。BGE 全批重排留作歷史對照。

## 共通限制

- 沿用 `POST /news/ask`、同一 SQLite 資料庫及本機 E5。新流程只由新聞內容分支與對應離線評測啟用。
- 主題、歷史截止日、可見版本及轉載去重先於引文選擇。一般新聞的 RRF 前五與前二十維持各自原有順序。股價反應及歷史類例使用原呼叫入口。
- 正文引文保存新聞版本 ID、`start`、`end` 與 `body[start:end]`。相鄰段落供補讀。摘要以「摘要」標示。
- 以既有 78 道來源題和 4 道無答案題保留歷史比較。新增的題目另外彙總分母。來源命中、實際顯示的引文命中及延遲各自計量。

## 審查重點

- 低於 RRF 向量門檻的正文只能供已入選文章挑引文，段落同分時排序固定（任務 1）。
- 摘要索引未建、過期或損毀時沿用原本的引用結果。摘要與正文索引一起重建後恢復新流程（任務 1）。
- 同日同公司 8-K、10-K，兩個公司、表單修訂、同時帶申報日和截至日期都要正確辨識（任務 2）。
- 舊研究快照仍可回放。SEC 日期與 UTC 受理日期不同時，文件欄位用申報日，公開時間繼續約束可見性（任務 2）。
- 生成器、離線回答及 UI 使用同一份主要證據選擇。要求逐字引述和查找原始申報連結有各自的行為（任務 4）。

## 檔案責任

| 檔案 | 責任 |
| --- | --- |
| `news_rag/embeddings.py`、`news_rag/citation_evidence.py` | 共用查詢向量、挑選正文或摘要並保留原文位置 |
| `news_rag/models.py`、`news_rag/research_sources.py`、`news_rag/sec_filing.py` | 寫入申報欄位、讀取可核對的舊紀錄、解析查詢 |
| `news_rag/retrieval.py` | 在同一讀取交易取得可見版本、現有排名與引文 |
| `news_rag/evaluate_stock_qa.py`、`data/news/eval-news-citation-evidence.jsonl` | 固定題組、消融比較與引用診斷 |
| `api/news_settings.py`、`api/routers/news.py`、`news_rag/answer.py`、`frontend/src/api.ts`、`frontend/src/components/NewsAsk.tsx` | 對外接入、證據標示與回歸驗證 |

## 任務 1　固定文章順序，比較每篇的引文

**介面**　`retrieve(..., select_citation_evidence: bool = False)`。新增 `citation_passages(db: sqlite3.Connection, hits: Sequence[NewsRecord], body_scores: Sequence[VectorHit], summary_scores: Sequence[VectorHit], profile: str) -> dict[str, PassageEvidence]`。回傳的對應表只包含入選正文。其餘文章由既有 `NewsRecord.summary` 提供證據。將 `PassageEvidence` 和共用的原文讀取移到 `citation_evidence.py`，由 `retrieval.py` 重新匯出 `PassageEvidence` 供既有呼叫使用。新增內部 `RetrievalResult.citation_candidates: dict[str, tuple[VectorHit, ...]] | None = None`，比較模式保存各入選文章的最多三段有效候選。索引可用但沒有候選時為空字典，舊流程或索引不可用時為 `None`。

- [ ] 在 `tests/test_news_retrieval.py` 新增 `test_citation_selection_preserves_rrf_and_selects_supporting_evidence`。以固定向量建立正文勝、摘要勝與無正文三種文章。低於 0.82 的第二段可成為已入選文章引文，測試斷言文章 ID 順序及查詢向量呼叫次數皆與基準相同，並核對原文切片與邊界。固定同分時保留正文，正文同分以段落序號由小到大。另測 `test_citation_selection_falls_back_on_unavailable_summary_index` 的缺少、過期與損毀索引。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py -k citation_selection`，確認新增行為先失敗。
- [ ] 在 `embeddings.py` 擴充 `vector_rank` 的 keyword-only 參數 `min_score: float = 0.82` 及 `query_vector: Callable[[], list[float]] | None = None`。新流程在同一讀取交易共用一次 E5 查詢向量，正文讀到 0.80，RRF 仍只使用分數至少 0.82 的索引命中。只有入選文章才查詢 `summary` 索引，以 `min_score=-1.0` 取其原分數。沿用各索引原有語料雜湊、向量完整性及正文位置檢查。
- [ ] 在 `citation_evidence.py` 取每篇 E5 分數最高的三個有效且有位置的正文段落，加上一則標題與摘要的索引分數。首版以 E5 cosine 比較，正文入選的分數底線暫定 0.80，最高分決定主要引文。缺有效摘要分數時，該篇沿用原 0.82 門檻的既有引用。缺有效正文索引時沿用全文模式。實際位置與相鄰段落沿用既有讀取邏輯。
- [ ] 執行 `python -m pytest -q tests/test_news_retrieval.py tests/test_news_chunking.py tests/test_news_reranking.py`。提交訊息用「保留文章排序並選擇支持問題的引文」。

## 任務 2　保存申報欄位並辨識明確查詢

**介面**　`SecFiling(cik: int, form: Literal["8-K", "10-Q", "10-K"], filing_date: date)`。新增 `NewsRecord.sec_filing: SecFiling | None = None`、`sec_metadata(record: NewsRecord) -> SecFiling | None`、`parse_sec_filing_query(query: str, records: Sequence[NewsRecord]) -> SecFiling | None` 及 `retrieve(..., exact_sec_filing: bool = False)`。

- [ ] 在 `tests/test_research_corpus.py` 核對匯入及還原 `sec_filing`、既有快照原檔的雜湊與重送結果。Amazon 案例斷言 `filing_date == date(2026, 7, 31)`，而 UTC 受理日仍為 7 月 30 日。加一筆長得像 SEC 標題的普通新聞確認無結構值。
- [ ] 在 `tests/test_news_retrieval.py` 加入 `test_exact_sec_filing_requires_unambiguous_fields` 與 `test_exact_sec_filing_respects_cutoff_and_topic`。固定同天 Microsoft 10-K 與 8-K，英文「Microsoft 10-K filed 2026-07-29」及中文「微軟在 2026 年 7 月 29 日申報的 10-K」只取 10-K。用兩家公司、兩個表單、10-K/A、日期無效、季度、僅寫「截至」及同一別名對應兩個 CIK 的題目，斷言維持一般檢索。申報日和截至日期並存時，只有與申報動詞綁定的日期用來比對文件。另測可見性排除、主題排除、同欄位多份所得結果以及完全無精確匹配。
- [ ] 執行 `python -m pytest -q tests/test_research_corpus.py tests/test_news_retrieval.py -k 'sec_filing or sec_metadata'`，確認新增行為先失敗。
- [ ] 在 `models.py` 新增選填欄位，在 `research_sources.py::_sec_item` 寫入 SEC submissions 原有的 CIK、`form` 和 `filingDate`。沿用新聞及研究文件的 JSON 儲存欄位。舊資料預設可讀，使用 Pydantic `Field(exclude_if=...)` 省略空值以保留舊序列化格式。新收錄由現有 manifest 產生新快照 ID。
- [ ] 在 `sec_filing.py` 實作舊資料讀取。只有 `source_kind=filing`、`sec-<accession>` ID 與 `www.sec.gov/Archives/edgar/data/<CIK>/<accession>/...` 相符，且標題完整符合既有收錄器的 `{publisher} {form} {filing_date}` 時，才從舊資料取得相同欄位。日期與公式都可由原始收錄器核對。其餘資料繼續使用一般檢索。
- [ ] 在 `sec_filing.py` 實作解析。將大小寫、全形括號、連字號和空白正規化。公司比對使用帶 SEC 欄位的來源之發行人名稱、別名和股票代號，拉丁名稱及代號須有詞界，依 CIK 去重後須唯一。先掃完整表單代碼以辨識有 `/A` 後綴的表單，再檢查是否在支援清單。日期接受 `YYYY-MM-DD` 或 `YYYY 年 M 月 D 日`，並直接出現在 `filed`、`filing date`、`申報` 或 `提交` 的日期位置。使用 `date` 驗證，整句有多個不同申報日即交回一般檢索。
- [ ] 在 `retrieve` 使用同批依截止日選出的可見版本解析公司，先辨識公司才套用本次的主題選項，以區分「沒有精確來源」與「無法辨識問題」。三項俱全時只在同一讀取交易內排序符合者，並保留已有欄位匹配但未因關鍵字或向量排名入選的文件。結果空集合沿用既有資料不足回應。以一般分支的現行規則處理未完成解析的題目。
- [ ] 重跑本任務兩個測試檔和 `tests/test_news_import.py`。提交訊息用「以申報欄位辨識使用者指定的 SEC 文件」。

## 任務 3　固定快照重跑引用評測

**介面**　`evaluate_news_citations(..., compare_evidence: bool = False)` 及 CLI `--compare-citation-evidence`。新增 `hybrid_evidence` 和 `hybrid_evidence_exact`，與同一次執行的 `hybrid` 比較。兩組的前二十與前五各自傳入同一組檢索選項。補充題組沿用 `--questions` 輸入，另跑一份報告。

- [ ] 在 `tests/test_stock_qa_eval.py` 新增 `test_citation_report_counts_only_the_primary_evidence`。前五含標註文章但摘要引文被正文蓋住時，`summary_hit` 仍能保留原本的來源診斷，`displayed_summary_hit` 必須為假。正文引文只出現在相鄰補讀段落時，`passage_hit` 為假。標註文件在前二十、前五以外時，報告應顯示是來源排序未進前五。測試新流程兩個索引缺失時的比較失敗，以及精確查詢空集合在索引可用時仍可正常計分。
- [ ] 執行 `python -m pytest -q tests/test_stock_qa_eval.py -k 'citation_report or news_citations'`，確認新計分案例先失敗。
- [ ] 在 `data/news/eval-news-citation-evidence.jsonl` 新增至少六題可用快照原文核對的正文題，涵蓋中英、同公司相鄰期、首段與較後段。再加同日不同 form、錯誤日期、日界及只要求原始連結的案例。人工核對各題的文件 ID、引文及截止日，先固定題組再調參。保留 `filing-10-zh` 及 `filing-10-en` 的舊標註。
- [ ] 在 `evaluate_stock_qa.py` 為各組記錄候選 ID、前五 ID、主要證據類型與正文位置，還有實際顯示的摘要命中、原文引文命中、無答案、截止日及 warm p50／p95。比較原題組、補充題組及 `sec_filing`、`cross_language` 等分類，逐題列出變化。檢查 `hybrid_evidence` 與 `hybrid` 所有文章 ID 和順序相同，並以最多三段中是否含標註原文區分「找不到段落」與「選錯段落」。
- [ ] 用下方命令重跑。首版驗收用同次基準，要求保住既有命中的正文題，至少多命中一題正文或實際顯示的摘要，並核對 `filing-10-zh` 選到「1.494 兆元」。合併精確查詢後，既有 19 題 SEC 來源全數命中，整體 Recall@5 和原四題無答案表現至少持平，截止日後來源為零。暫定本機 p95 增量不超過同次 RRF 的 25%。若有取捨，附逐題及延遲結果供決定接入範圍。
- [ ] 重跑 `python -m pytest -q tests/test_stock_qa_eval.py`，提交訊息用「分別驗證文章召回與顯示引文」。

### 離線執行

```powershell
$citationEvalDb = '.cache/research/news-citation-evidence.sqlite3'
$snapshot = 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4'
$model = '.cache/research/e5-small'
python -m news_rag.embeddings --db $citationEvalDb --model-dir $model --strategy summary
if ($LASTEXITCODE -ne 0) { throw '摘要索引建置失敗' }
$citationReport = python -m news_rag.evaluate_stock_qa --db $citationEvalDb --model-dir $model `
  --snapshot-date 2026-11-27 --research-snapshot $snapshot `
  --questions data/news/eval-ai-stock-qa.jsonl `
  --citation-negative-questions data/news/eval-news-citation-negative.jsonl `
  --news-citations --compare-citation-evidence
if ($LASTEXITCODE -ne 0) { throw '新聞引文評測失敗' }
$citationReport | Set-Content -Encoding utf8 .cache/research/news-citation-evidence.json
```

先以 SQLite `Connection.backup` 將 `.cache/research/pilot.sqlite3` 複製到命令使用的評測 DB。確認其現行研究快照為指定 ID，且正文向量已用相同權重建立。用新補充題組另跑一次並另存 JSON。確認命令成功以及報告記錄快照 ID、雙索引策略、E5 profile 和題組雜湊。

## 任務 4　接入新聞內容問答

**介面**　`NewsSettings.citation_evidence: bool = False`，透過 `NEWS_CITATION_EVIDENCE` 啟用通過評測的流程。`build_answer(..., label_citation_evidence: bool = False)` 控制選填欄位 `evidence_kind: Literal["passage", "summary"] | None`，用 Pydantic `Field(exclude_if=...)` 省略空值。生成的文字沿用來源 ID。

- [ ] 在 `tests/test_news_api.py` 新增 `test_content_citation_evidence_reaches_api`。對照設定開關，確認正文與摘要分別回傳對應類型和相同來源 ID，且可用生成器收到指定的主要證據。再測逐字引用請求只使用有效正文，缺正文時回傳資料不足。查找申報原始連結時，只有摘要的文件仍可提供官方連結。既有股價及歷史類例測試確認擴充的檢索選項只由內容分支傳入。
- [ ] 執行 `python -m pytest -q tests/test_news_api.py -k citation_evidence`，確認新行為先失敗。
- [ ] 在 `api/routers/news.py` 由最後一個 `ask` 分支傳入通過評測的選項。在 `answer.py` 讓證據模式陳述使用 `passage` 或 `summary` 類型，並讓生成器的來源資料識別主要證據。以「逐字引用」、「直接引用原文」及 `quote verbatim` 辨識原文引述。在啟用的新流程中，這類題目直接用有已選正文的來源生成證據模式的陳述，沒有可用正文就回傳資料不足。一般的「找出 10-Q 原文」屬文件查找。時間軸沿用既有摘要及來源。
- [ ] 在前端讓新聞陳述顯示「原文片段」或「摘要」。缺少欄位的回應維持現有呈現。補上 README 與 `.env.example` 的設定和索引指令。
- [ ] 執行 `python -m pytest -q`、`python -m ruff check .`，並在 `frontend/` 執行 `npm run lint`、`npm run build`。經 `POST /news/ask` 抽查台積電中文題、Microsoft 同日申報以及一題錯誤申報日。提交訊息用「讓新聞問答標明引文來源類型」。

## 後續離線實驗　跨語言文章排序

- [ ] 以任務 3 的固定 RRF 前二十候選做對照。只在規則辨識出單一公司、問題和候選語言不同、且有有效正文的時候，試用此次已計算的最佳段落 E5 分數。以原 RRF 名次與正文分數名次做第二次 RRF，正文分數名次初始權重設 0.5。保留精確 SEC 查詢及第一階段的上下文過濾。記錄有哪些第 6 至 20 名文章升入前五，以及原本前五被擠掉的文章。
- [ ] 單獨報告原跨語言 39 題、其中的逐字引文題及整體題組。核對 `filing-10-en` 是否同時找到 `tw-2330-2026-q3` 和含 79% 的原始段落。量測整體 Recall@5、原 SEC 題組、無答案及 p95，再依結果決定是否另立接入計畫。

## Native 實作決策

- API 提供兩個預設關閉的選項。`NEWS_CITATION_EVIDENCE` 控制主要引文選擇與類型標示，`NEWS_EXACT_SEC_FILING` 控制 SEC 欄位比對。兩項可分別試用或關閉。
- 精確比對在辨識發行人後處理主題，混合表單、修訂表單或多個申報日交回一般檢索。跨語言實驗只用研究清單的發行人名稱、別名及股票代號辨識公司。
- 離線報告保留文章召回，並獨立記錄逐字引述篩選後會顯示的主要引文。原始 E5 查詢向量由正文及摘要共同使用，摘要向量只讀取入選文章。

## 固定快照結果

本次使用 78 道來源題與 4 道無答案題。完整結果在本機 `.cache/research/news-citation-evidence-final.json`。

| 做法 | 來源 Recall@5 | 實際顯示的摘要命中 | 原文命中 | warm p95 |
| --- | ---: | ---: | ---: | ---: |
| RRF | 68/78 | 15/20 | 2/3 | 1.20 秒 |
| RRF 加引文選擇 | 68/78 | 20/20 | 2/3 | 1.12 秒 |
| 再加 SEC 欄位比對 | 68/78 | 20/20 | 2/3 | 1.02 秒 |
| 離線跨語言排序 | 66/78 | 18/20 | 2/3 | 1.04 秒 |

只改引文時，82 題的前五與前二十篇順序完全相同。SEC 原題仍命中 19/19，四組的截止日後命中為零、無答案題正確判空為 1/4。台積電中文題選到「1.494 兆元」的摘要。

補充題組的正文命中維持 5/6。加上 SEC 欄位比對後，無答案正確判空從 1/6 增至 3/6，新增判對的是 Microsoft 錯誤申報日以及 Amazon 的台北日期截止案例。逐題結果在 `.cache/research/news-citation-evidence-supplement-final.json`。

跨語言題組仍是 29/39。台積電英文題的正確 Q3 正文分數為 0.7990，低於段落候選的 0.80 門檻。跨語言排序將同公司的 Q2 資料升入前五，整體少命中兩題，實驗保留在離線評測。
