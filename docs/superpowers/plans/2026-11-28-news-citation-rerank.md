# 新聞引用重排實作計畫

> 執行時使用 superpowers:executing-plans，或依作者選擇使用 superpowers:subagent-driven-development。以核取方塊追蹤各步驟。

**目標**　讓新聞內容問答的前五筆來源包含更多能直接支持答案的引文。

**架構**　沿用 FTS5 與 E5 的混合檢索，並從 RRF 排名取得最多 20 篇去重候選。以本機 cross-encoder 重排，取前五篇並帶回各篇原有的引用證據。先在固定研究快照比較，再依驗收結果決定是否接到 API。

**技術**　Python、SQLite、既有 E5 正文索引、sentence-transformers、BAAI/bge-reranker-v2-m3、pytest。

**設計依據**　作者指定先改善新聞引用。現有流程及基準見 [設計筆記](../../design-notes.md#台美股-ai-新聞研究驗收)。本文的「設計決策」記錄本次實作範圍。

## 設計決策

- **先做文章級重排。** 每篇優先用「標題＋E5 命中的原文片段」，否則用「標題＋摘要」。對相同候選比較 RRF 與 BGE，可直接觀察文章順序對引用的影響。只輸出原有的 `PassageEvidence` 或摘要。
- **段落級重排是後續選項。** 若文章已在前五而引用仍落在錯誤段落，再試每篇最多三段並比較段落命中率。目前每篇只送一組文字，推論量有明確上限。
- **召回不足時先調查第一階段。** 若標註文章在 RRF 前 20 完全缺席，報告同時列出全文回傳的前 20，供判斷候選來源或融合排序哪裡值得檢查。

## 共通限制

- 只在新聞內容問答啟用重排。股價反應與歷史類例沿用既有的檢索呼叫。
- 沿用日期、版本、主題、角色證據及轉載去重規則。維持 API 的 `keyword`／`hybrid` 回應格式與現有引用 ID。
- 本機權重採明確路徑、固定 revision。沿用選裝的 `requirements-news-embedding.txt`。預設停用，索引缺失時沿用全文降級。模型失敗時保留當次完整 RRF 順序。

## 審查重點

- 歷史截止日後的新聞或替代版本不得進入模型輸入（任務 2）。
- 同分、分數數量錯誤、非有限數值與推論錯誤均有確定的回傳行為（任務 2）。
- 純全文降級、空候選及一筆候選不呼叫 cross-encoder（任務 2）。
- 引用文字與原始段落位置隨文章一起重排。摘要不得當成原文命中（任務 1、2）。
- 已設定模型時，股價反應與歷史類例仍不載入或呼叫重排模型（任務 3）。

## 任務 1　固定快照並建立候選與引用基準

**檔案**　修改 `news_rag/evaluate_stock_qa.py`、`tests/test_stock_qa_eval.py`。新增 `data/news/eval-news-citation-negative.jsonl`；沿用 `news_rag/evaluate.py` 的 `_snapshot_store`。

**介面**　新增 `evaluate_news_citations(store: NewsStore, questions: list[ResearchQuestion], now: datetime, snapshot_id: str, provider: EmbeddingProvider, *, reranker: Reranker | None = None) -> dict`。本任務只實作全文與混合基準及其 CLI。任務 2 再加入 `reranker` 參數與比較組。

- [ ] 增加 `test_news_citations_separates_candidate_and_passage_misses`。以固定研究題組和假檢索結果確認：第六名標註文章計入 `candidate_recall_at_20`、不計入 `recall_at_5`。文章在前五但標註引文只在相鄰補讀段落，`passage_hit` 為 `False`。無標註題只有回傳空集合才計入 `empty_correct`。
- [ ] 執行 `python -m pytest -q tests/test_stock_qa_eval.py -k news_citations`，確認新增案例先失敗。
- [ ] 固定四題無答案案例：不在語料範圍的問題、截止日後才公布的事件、同公司相鄰季度干擾、同一事件的錯誤階段。原研究題組的 78 筆非類例題均有標註來源，所以無答案另以 `ResearchQuestion` 格式記錄 `expected_ids=[]`。先以指定快照人工確認截止日內沒有支持答案的證據。比較前固定題組，保留基準已誤召回的案例。
- [ ] 用同一份 SQLite 備份執行全文與混合檢索。沿用研究題組中 `analog is None` 的題目，排除會被辨識為股價反應的問題，加入四題無答案案例。每組用 `research_only=True`、明確快照 ID、各題 `as_of` 與共同的 `now`。個別取得前 20 與前 5，沿用既有研究題組的摘要、正文引文比對及截止日計分口徑。每題只記前五名查詢的耗時，排除候選診斷查詢。
- [ ] 報告逐題的候選 ID、前五 ID、未進候選的標註 ID、排在第 6–20 名的標註 ID、摘要與正文引文命中。彙總候選 Recall@20、Recall@5、摘要命中、正文命中、無答案題正確空結果、截止日後命中和 warm p50／p95。帶上快照 ID、題組雜湊及 E5 profile。全文組可正常沒有原文證據。混合組如果回退全文，評估應明確失敗。
- [ ] 新增 `--news-citations`，要求同時提供 `--research-snapshot`、`--model-dir` 與 `--citation-negative-questions`。兩個題組沿用研究題組載入，各自記錄雜湊。執行 `python -m pytest -q tests/test_stock_qa_eval.py`。
- [ ] 用下方命令先跑基準。逐題核對混合前五漏掉的標註，有多少仍在候選內。歷史文件的 73/78 與 68/78 以原研究題組計算，本次過濾後以新報告的分母為準。留下 JSON 報告及命令。

## 任務 2　加入本機文章重排與離線 A/B

**檔案**　新增 `news_rag/reranking.py`、`tests/test_news_reranking.py`。修改 `news_rag/retrieval.py`、`news_rag/evaluate_stock_qa.py`、`tests/test_news_retrieval.py`、`tests/test_stock_qa_eval.py`。

**介面**　`Reranker.score(query: str, texts: Sequence[str]) -> list[float]`；`LocalReranker(model_dir: Path)` 實作該介面。`retrieve(..., reranker: Reranker | None = None, strict_rerank: bool = False)`；`evaluate_news_citations` 使用 `strict_rerank=True`。

- [ ] 加入測試 `test_rerank_promotes_candidate_and_preserves_evidence`，以假模型讓 RRF 第六名升至第一。驗證轉載只送一篇，模型輸入不含晚於截止日的文件，引用 `match` 等於原文 `body[start:end]`，只回傳最終命中文章的證據。另一筆只有摘要的候選應送「標題＋摘要」。
- [ ] 加入 `test_rerank_preserves_rrf_on_invalid_scores`，覆蓋長度不符、NaN、Infinity 和模型推論例外。一般請求對每項都等於原本的 RRF 前五。嚴格評估同樣輸入需拋出錯誤。同分保留 RRF 順序；零筆、一筆及向量回退時模型呼叫次數為零。
- [ ] 加入本機載入器測試，以替身確認載入本機路徑、不查遠端，批次送入 `(query, text)` 並回傳一對一分數。執行 `python -m pytest -q tests/test_news_reranking.py tests/test_news_retrieval.py -k rerank`，確認新增測試先失敗。
- [ ] 用 `CrossEncoder` 載入本機 BGE 權重，設 `local_files_only=True`、`max_length=512`、`batch_size=8`。僅在混合分支收到模型且 `0 < limit <= 20` 時，以既有 `_top` 取得最多 20 篇去重候選，並在原 SQLite 讀取交易內擷取引用。離開交易後才推論，以穩定排序依分數降冪，取前 `limit` 篇後裁掉未採用的證據。其餘情況直接沿用原查詢路徑。
- [ ] 新增 `--rerank-model-dir`，限 `--news-citations` 使用。報告新增 `hybrid_rerank` 組及重排模型識別。這組使用與混合組相同的前 20 候選及 E5 索引。模型載入、向量降級及重排錯誤須讓比較以非零狀態結束。重排前先用一題暖機，暖機耗時獨立記錄。
- [ ] 執行 `python -m pytest -q tests/test_news_reranking.py tests/test_news_retrieval.py tests/test_stock_qa_eval.py`。執行下列 A/B，附逐題得失、兩個模型 revision、執行裝置與 p95 增量。

### 離線執行

```powershell
$newsCitationDb = '.cache/research/pilot.sqlite3'
$newsCitationSnapshot = 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4'
$newsCitationArgs = @(
    '--db', $newsCitationDb,
    '--questions', 'data/news/eval-ai-stock-qa.jsonl',
    '--research-snapshot', $newsCitationSnapshot,
    '--snapshot-date', '2026-11-27',
    '--model-dir', $env:NEWS_EMBED_MODEL_DIR,
    '--citation-negative-questions', 'data/news/eval-news-citation-negative.jsonl',
    '--news-citations'
)
python -m news_rag.evaluate_stock_qa @newsCitationArgs
python -m news_rag.evaluate_stock_qa @newsCitationArgs --rerank-model-dir $env:NEWS_RERANK_MODEL_DIR
```

**接入條件**　相較未重排的混合組，至少多命中一題標註正文，或在維持每題既有正文命中的同時多命中一題標註摘要。整體 Recall@5、正文命中和無答案題表現不得下降，截止日後命中為零。這是小題組的接入門檻，報告須呈現各項分母及耗時。本計畫未設定線上延遲上限，功能接入後仍採設定啟用，由實際部署環境的延遲預算決定是否開啟。若品質門檻未達，只交付離線結果和未達原因。

## 任務 3　由新聞內容問答選擇性啟用

**檔案**　修改 `api/news_settings.py`、`api/routers/news.py`、`tests/test_news_api.py`、`README.md`、`.env.example`。

**介面**　`NewsSettings.rerank_model_dir: Path | None = None`，對應 `NEWS_RERANK_MODEL_DIR`。`_reranker(path: Path) -> LocalReranker` 沿用現有模型的程序內快取形式。

- [ ] 增加 `test_news_citation_rerank_reaches_api`，以假模型提高有正文的結果，斷言首筆來源與引用文字一致，生成模式收到相同證據。另測 unset、不存在的權重路徑及推論錯誤均維持原回答；股價反應和歷史類例兩條路徑均未呼叫模型載入器。執行 `python -m pytest -q tests/test_news_api.py -k rerank`，確認新增功能案例先失敗。
- [ ] 只在 `ask` 的最後一個分支且已有向量 provider 時讀取重排設定。權重路徑解析或載入失敗時記錄原因並沿用既有檢索。把模型傳給 `retrieve`，沿用 `build_answer`。README 和 `.env.example` 說明本機權重、啟用條件、降級行為及離線比較命令。
- [ ] 執行 `python -m pytest -q`、`python -m ruff check .`，並在 `frontend/` 執行 `npm run lint` 與 `npm run build`。用同一研究快照和本機權重經 `POST /news/ask` 抽查一題原文命中、一題截止日及一題無答案，核對引用與未啟用版本的差異。

## 執行結果

固定快照納入 78 題有標註來源的內容題及 4 題無答案題。E5 權重 revision 為
`614241f622f53c4eeff9890bdc4f31cfecc418b3`。逐題結果在本機
`.cache/research/news-citation-ceiling.json`。

| 階段 | 來源命中 | 摘要引文 | 正文引文 |
| --- | ---: | ---: | ---: |
| 全文前 5 | 73/78 | 19/20 | 0/3 |
| 混合前 5 | 68/78 | 20/20 | 2/3 |
| 混合前 20 | 75/78 | 20/20 | 2/3 |

混合前五漏掉的十題，有七題的標註來源仍在前二十，另三題缺席。正文題
`filing-10-en` 的台積電第三季財報排第十，E5 選中的段落缺少標註引文。
在固定每篇證據的條件下，前 20 的摘要與正文引文命中均等於目前前 5，
任何重排都無法增加引文命中。兩組皆有 1/4 題無答案題正確回傳空集合，
且截止日後的來源命中均為零。

候選診斷基準已完成，BGE 離線介面及替身測試已實作。候選引文上限已足以
判定未達接入條件，因此停止下載 BGE 權重。這次沒有真實 BGE 分數或延遲，
也沒有接入新聞問答 API。上方命令可供持有本機權重的環境重跑。
