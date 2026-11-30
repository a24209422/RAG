# 新聞段落重排離線評測實作計畫

> 依先前選擇，實作時用 `superpowers:executing-plans` 以 Native 方式逐項完成。

**目標**　測量本機 BGE 能否把檢索已選出的正確正文 chunk 排得更前，以及多花多少 CPU 時間。

**架構**　沿用現有檢索，將 RRF 前五篇已選出的 E5 正文 chunk 合成一個候選池。兩組分別以 E5 原分數和 BGE 分數排列同一批 chunk，直接比較全池的 chunk 名次。RRF 文章清單仍供診斷及追查來源。

**技術**　Python、SQLite、現有 E5 正文及摘要索引、`BAAI/bge-reranker-v2-m3`、pytest。

**設計依據**　沿用[新聞引文選擇與 SEC 申報檢索](2026-11-29-news-citation-evidence.md#固定快照結果)的快照、可見性和引用口徑，以及[前次 BGE 實驗](2026-11-28-news-citation-rerank.md)的本機模型與固定題組。

## 實驗設計

1. **先確認候選上限。** 對每筆標註原文記錄來源是否在前五、包含引文的完整索引片段是否存在、該片段是否進入該篇的 E5 前三段。確認正確片段已進候選才有機會用重排修正。現有三題原文題命中 2/3，補充六題命中 5/6。台積電英文題的正確文章排第十。Amazon 題的正確文章已在前五，原文在第零段且已索引，但該段未進候選。保留這兩題用來確認評測能辨識不同的漏失。
2. **對相同 chunk 做 A/B。** A 依現有 E5 cosine 排列全池。B 以 BGE 對每個 `(問題, body[start:end])` 配對評分，再依分數排列全池。模型的文字輸入限單一 chunk 原文。每個結果保留新聞 ID、chunk 序號與起訖位置。
3. **用有選擇空間的題組補足樣本。** 先寫至少 12 題有精確原文標註的新題，涵蓋中文、英文、跨語言、同篇相鄰段落及容易混淆的數字。至少六份不同來源，單一文件最多兩題。以索引位置人工核對，凍結題組後跑 E5。從中診斷哪些是「正確段落已入候選但 E5 選錯」，保留完整題組一起評分。若新增題組沒有這類題，在看到任何 BGE 分數前補寫一批，舊題與結果照樣留存。

## 共通限制

- 使用固定研究快照和同一 E5 profile。兩組使用現有的 SEC 欄位比對、歷史截止日、新聞版本及去重。分別使用原始和補充題組，避免把分母相加後混稱同一批。
- 每篇沿用目前 E5 正文門檻 0.80 和前三段。最多五篇、共 15 個 BGE 配對。全池只有零或一段時直接回傳。沿用 BGE 的 512 token 上限與 batch size 8。
- 引文以同一版本的 `body[start:end]` 計分。現有摘要索引照常提供基準檢索所需的資料。新增範圍限離線評測與測試。
- 缺少或過期的 E5 索引、模型載入失敗、無效 BGE 分數或推論錯誤，讓有關評測命令以非零狀態結束。正常空結果及單候選可完整計分。

## 審查重點

- 文章 ID 與順序在 A/B 完全一致。SEC 同日不同表單與截止日照原規則排除（任務 2）。
- 同分保留 E5 chunk 順序。只有摘要的文章提供零個候選，全池零段或一段時直接完成（任務 2）。
- 驗證模型收到的字串逐字等於 `body[start:end]`。引文只存在相鄰段落時記作未命中（任務 1、2）。
- 正確文章落在第六至二十名、原文未被 E5 選入、原文已入池卻選錯，分別能從報告辨識（任務 1）。
- 推論例外、NaN、分數數量不合均測試嚴格失敗。標註 chunk 被排出前 k 時，記錄該題退步（任務 2、3）。

## 檔案責任

| 檔案 | 責任 |
| --- | --- |
| `news_rag/passage_reranking.py` | 在評測副本中把段落位置轉成候選，使用既有模型介面排列全池 chunk |
| `news_rag/evaluate_stock_qa.py` | 提供離線 CLI，固定 A/B 候選，計算逐題漏失、引文命中與耗時 |
| `data/news/eval-news-passage-rerank.jsonl` | 固定補充的原文標註題 |
| `tests/test_news_passage_reranking.py`、`tests/test_stock_qa_eval.py` | 驗證候選、排序、錯誤和評測口徑 |

## 任務 1　固定候選並計算可命中的上限

**檔案**　新增 `data/news/eval-news-passage-rerank.jsonl`。調整 `news_rag/evaluate_stock_qa.py`，測試寫在 `tests/test_stock_qa_eval.py`。

**介面**　`passage_candidate_diagnostics(question: ResearchQuestion, top_five: RetrievalResult, top_twenty: RetrievalResult) -> list[dict]`。每筆原文標註包含 `news_id`、`article_rank`（前二十中的一基名次或 `None`）、`in_top5_pool`、`in_top20_pool`、`baseline_selected`。CLI 提供 `--passage-candidate-report`，沿用 `--news-citations` 的必要參數，單獨跑 `hybrid_evidence_exact` 及候選診斷。

- [x] 加入 `test_passage_candidate_coverage_separates_article_and_quote_misses`。以三個標註案例確認第六名文章的 `article_rank == 6` 且 `in_top5_pool is False`，前五文章的相鄰補讀引文不算入池，已入池但 E5 選錯的案例為 `in_top5_pool is True` 且 `baseline_selected is False`。
- [x] 執行 `python -m pytest -q tests/test_stock_qa_eval.py -k passage_candidate_coverage`，確認尚缺新診斷。
- [x] 沿用 `RetrievalResult.citation_candidates`，從前五及前二十之 `NewsRecord.body` 依索引位置做現有的空白正規化比對。缺正文或無效索引位置不計為候選。前二十只供診斷。段落候選上限以每筆標註衡量，另記同一篇有多筆標註但單一段落無法同時包含的情況。首輪用下方的共同參數及 `--passage-candidate-report` 取得候選報告，與文章或段落的模型目錄旗標互斥。
- [x] 增加前述 12 題，沿用 `ResearchQuestion` 及 `QuoteLabel`。在固定快照上核對標註內容、文件 ID、可見性，以及引文是否完整落在某個既有索引段落。每份報告固定題組 SHA-256。
- [x] 重跑上述測試及 `python -m pytest -q tests/test_stock_qa_eval.py`。提交訊息用「區分新聞召回與引文候選漏失」。

## 任務 2　實作正文 chunk 重排

**檔案**　新增 `news_rag/passage_reranking.py` 和 `tests/test_news_passage_reranking.py`。沿用 `news_rag/reranking.py` 的 `Reranker` 與 `rerank_order`。

**介面**　`ChunkCandidate(news_id: str, ordinal: int, start: int, end: int, text: str, e5_score: float)`。以 `selected_chunks(baseline: RetrievalResult) -> list[ChunkCandidate]` 取得 E5 順序的候選。以 `rerank_chunks(query: str, candidates: list[ChunkCandidate], reranker: Reranker) -> list[ChunkCandidate]` 得到 BGE 順序。

- [x] 新增 `test_passage_rerank_orders_chunks_across_documents`。用兩篇文章、三段原文的假模型測試，讓文章 B 的段落排到文章 A 的段落之前。確認輸入只有三段本來就已入池的原文，每個 chunk 的 ID 和位置保持相同。另測 E5 同分順序、無正文、無效位置、全池零段及單段。以參數化測試驗證錯誤分數數量、非有限值及推論例外。
- [x] 執行 `python -m pytest -q tests/test_news_passage_reranking.py`，確認新行為先失敗。
- [x] 從 `baseline.hits` 和 `baseline.citation_candidates` 形成全池。驗證每段都來自同版本、具有序號且符合 `0 <= start < end <= len(body)`，以 `body[start:end]` 原樣建立文字。依 E5 cosine 降冪排序，平手依 RRF 文章名次及 chunk 序號由小到大。
- [x] 檢索交易結束後，把全池的 chunk 原文送入現有 `rerank_order(..., strict=True)`。保留 E5 順序作同分依據，依返回名次排列同一批 `ChunkCandidate`。把兩份排名交予評測，兩組的檢索結果共用原來的文章順序。
- [x] 重跑本任務與 `python -m pytest -q tests/test_citation_evidence.py tests/test_news_reranking.py`。提交訊息用「用本機模型比較同篇文章的引文」。

## 任務 3　執行固定 A/B 並回報逐題結果

**檔案**　修改 `news_rag/evaluate_stock_qa.py` 和 `tests/test_stock_qa_eval.py`。

**介面**　在現有 `--news-citations` 評測入口增加 `--passage-rerank-model-dir PATH`。增加 `evaluate_news_citations(..., passage_reranker: Reranker | None = None, passage_candidate_report: bool = False)`。指定模型後使用任務 1 的基準組 `hybrid_evidence_exact` 及實驗組 `hybrid_passage_rerank`。

- [x] 增加 `test_passage_rerank_comparison_uses_one_fixed_article_list`。斷言 A/B 共用一份前五檢索輸出，候選的 `(news_id, ordinal, start, end)` 集合相等。用第 4 名升到第 1 名及第 1 名降到第 4 名各一題，核對 `chunk_hit_at_3` 的新增和失去命中。另測索引不可用、空池及錯誤旗標。
- [x] 執行 `python -m pytest -q tests/test_stock_qa_eval.py -k passage_rerank`，確認尚缺 CLI 或比較行為。
- [x] `--passage-rerank-model-dir` 要求 `--news-citations`，與候選報告、文章級 `--rerank-model-dir` 及既有多組 `--compare-citation-evidence` 互斥。沿用 `_snapshot_store` 與 `LocalReranker`。以 `select_citation_evidence=True`、`exact_sec_filing=True` 取得前五，前二十只供診斷。兩組使用相同位置及空白正規化規則核對 chunk 是否包含標註引文。
- [x] 每題寫出原文章順序、兩組 chunk 順序和原文位置、標註引文第一次命中的名次、晚於截止日來源數、實際 BGE 配對數。正文題以 `chunk_hit_at_1`、`chunk_hit_at_3`、`chunk_hit_at_5`（前 k 段涵蓋每筆標註）和首個命中名次比較。彙總全正文題及「正確 chunk 已入池」子集，並列出中英與跨語言分母。無原文標註的題用來檢查候選及來源，正文命中率各自使用有原文標註的分母。
- [x] 暖機用首道確實有多候選的題，暖機耗時獨立記錄。A 計入前五檢索時間，B 計入同一筆前五檢索、候選正文讀取及 BGE 推論時間。前二十診斷和評分統計均排除。回報 warm p50／p95、BGE 單獨耗時、裝置、執行緒數及兩個模型的識別。
- [x] 先跑一小批核對輸入位置、單候選、配對上限及 A/B 候選一致，再用下方命令跑凍結題組。以新段落題的 `chunk_hit_at_3` 判斷新增和失去的命中，原有題組用於回歸比較。確認截止日後命中為零，並報出 p95 增量。是否把 chunk 排名用於正式引文另依結果決定。
- [x] 執行 `python -m pytest -q`、`python -m ruff check .`，並在 `frontend/` 執行 `npm run lint` 和 `npm run build`。提交訊息用「以固定候選比較 E5 與 BGE 的段落選擇」。

### 離線命令

使用已建正文與摘要索引的評測備份，現行研究快照必須和命令所選 ID 一致。前三組依序為原始題組、前次補充題組和本次新增的段落題組。四道共用無答案題在各份報告各自計分。

```powershell
$citationDb = '.cache/research/news-citation-evidence.sqlite3'
$e5 = '.cache/research/e5-small'
$bge = 'D:/machine learning/.hf-cache/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
$snapshot = 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'

foreach ($set in @('eval-ai-stock-qa', 'eval-news-citation-evidence', 'eval-news-passage-rerank')) {
    $report = python -m news_rag.evaluate_stock_qa --db $citationDb --model-dir $e5 `
        --questions "data/news/$set.jsonl" --snapshot-date 2026-11-27 `
        --research-snapshot $snapshot --citation-negative-questions data/news/eval-news-citation-negative.jsonl `
        --news-citations --passage-rerank-model-dir $bge
    if ($LASTEXITCODE -ne 0) { throw "段落重排評測失敗：$set" }
    $report | Set-Content -Encoding utf8 ".cache/research/passage-rerank-$set.json"
}
```

前次 BGE 以文章為排序單位，每篇用標題加一段正文或摘要評分，CPU p95 為 23.39 秒。本次改以單一正文 chunk 為排序單位，用同次 A/B 的時間與配對數判讀成本。若主要漏失集中在候選池之外，報告記下是文章順位還是段落候選造成，再用單獨實驗檢驗放寬 E5 門檻或增加候選段數的影響。

## 固定快照評測結果

使用 2026-11-27 研究快照與本機 CPU 四執行緒。E5 和 BGE 共用每題的 RRF 文章順序和正文區間。BGE 以每題的問題搭配各區間原文評分。p95 包含每份報告的所有內容題和無答案題，模型載入、暖機與前二十診斷另計。

| 題組 | 正確 chunk 已入池 | Top 1 E5 → BGE | Top 3 E5 → BGE | Top 5 E5 → BGE | p95 E5 → BGE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新增段落題 | 11/14 | 8/14 → 11/14 | 11/14 → 11/14 | 11/14 → 11/14 | 0.64 → 9.44 秒 |
| 前次補充題 | 5/6 | 5/6 → 4/6 | 5/6 → 5/6 | 5/6 → 5/6 | 0.63 → 16.15 秒 |
| 原始研究題 | 2/3 | 0/3 → 2/3 | 1/3 → 2/3 | 2/3 → 2/3 | 0.66 → 16.16 秒 |

- 新題組有 14 題、9 份文件和 3 題跨語言引文。兩題 AMD 和一題 Microsoft 的正確段落均從第 2 名升到第 1 名。BGE 進行 64 次配對。
- Microsoft 消費者訂閱、NVIDIA 供應承諾、Alphabet 營收認列三題的正確文章都排第 1 名，原文也已索引。所需的 chunk 均為該篇索引序號 3，未入 E5 候選。新題的 E5 Top 3 已命中全部 11 道有完整候選的題目。
- 同一份 Microsoft 10-K 中，BGE 在兩道前瞻聲明題都把索引段落 1 排到段落 0 前面。新題問聲明適用日期，所需引文在段落 1，由第 2 名升至第 1 名。舊題問 MD&A 開頭的法律依據，所需引文在段落 0，由第 1 名降至第 2 名。
- 原始研究題中，台積電第二季英文題從第 5 名升至第 1 名，NVIDIA 英文題從第 2 名升至第 1 名。台積電第三季英文題的正確文章仍排第 10 名。補充題的 Amazon 正確文章排第 1 名，已索引的所需原文仍未入池。
- 三份報告分別執行了 18、13 和 82 題。逐題核對確認相同的文章和段落身份、每篇最多三個 chunk、每題最多 15 個，以及截止日後的命中為零。逐題 JSON 存於 `.cache/research/passage-rerank-eval-*.json`。
- 兩套回歸題共只有 9 道正文標註題，結論依各題組分母解讀。BGE 能把部分入池引文推到第一段。這次實驗維持在離線評測，若後續評估正式引文排序，需權衡首段命中的增益與本機 CPU p95 增加約 9 至 16 秒。
- pytest 為 162 通過、1 跳過。Ruff、前端 lint 與 build 均通過。CRAP 報告仍有函式超過原門檻，詳見 `.quality/report.json`。新增的 chunk 擷取與重排函式均通過該檢查。

本次在原有功能分支完成，相關檔案保留為本機變更。計畫中的提交訊息供後續提交時使用。
