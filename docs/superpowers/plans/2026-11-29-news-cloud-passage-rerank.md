# 新聞段落雲端重排實作計畫

> **實作流程**　使用 superpowers:executing-plans 就地執行，各項以先失敗再通過的測試驗證。

**目標**　在固定 E5 候選上評測 Cohere Fast，回報引用命中、端到端延遲、失敗及計費用量。

**架構**　沿用 `evaluate_stock_qa` 的候選、排名指標與快照檢查。雲端重排模組處理 OpenRouter HTTP、三輪彙整與門檻判讀。

**工具**　Python、httpx、pytest。

**設計**　[新聞段落雲端重排](../specs/2026-11-29-news-cloud-passage-rerank-design.md)

## 任務

- [x] 先測 `tests/test_cloud_passage_reranking.py` 的請求、完整索引排序、429 與逾時，再實作 `news_rag/cloud_passage_reranking.py` 的 `OpenRouterReranker.rank`。
- [x] 先測錯誤候選雜湊時零請求，再將雲端分支接入 `news_rag/evaluate_stock_qa.py`。每輪重用同題 E5 時間與候選。API 失敗以錯誤分類呈現，品質未測題不視為模型命中。
- [x] 先測三輪 p95、命中波動及失敗的判讀，再輸出逐題資料、三輪摘要、BGE 對照及計費估算。加入執行方式，跑全套測試及品質檢查。
- [ ] 設定 `OPENROUTER_API_KEY` 後執行 Fast 雲端實測。

## 執行固定快照評測

環境變數 `OPENROUTER_API_KEY` 須由執行者預先設定。確認該研究快照的題目與新聞段落可經 OpenRouter 送往 Cohere，再從 repo 根目錄執行。每個命令會串行跑三輪，第一輪請先使用 Fast。[OpenRouter 模型與價格](https://openrouter.ai/cohere/rerank-5-fast)

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$sets = @('eval-news-passage-rerank', 'eval-news-citation-evidence', 'eval-ai-stock-qa')
foreach ($set in $sets) {
    $reference = ".cache/research/passage-expansion/ab-$set-8-0.80-1.json"
    $bge = Get-Content -Raw -Encoding UTF8 -LiteralPath $reference | ConvertFrom-Json
    $primary = @()
    if ($set -eq 'eval-news-passage-rerank') { $primary = @('--passage-cloud-primary') }
    $report = python -m news_rag.evaluate_stock_qa --news-citations `
        --questions "data/news/$set.jsonl" --db '.cache/research/news-citation-evidence.sqlite3' `
        --model-dir '.cache/research/e5-small' --snapshot-date $bge.snapshot_date `
        --research-snapshot $bge.corpus_id `
        --citation-negative-questions 'data/news/eval-news-citation-negative.jsonl' `
        --passage-cloud-model cohere/rerank-5-fast --passage-bge-reference $reference `
        --expected-passage-pool-digest $bge.passage_pool_digest @primary
    if ($LASTEXITCODE -ne 0) { throw "雲端評測失敗 $set" }
    $report | Set-Content -Encoding utf8 ".cache/research/passage-expansion/cloud-fast-$set.json"
    ($report | ConvertFrom-Json).cloud_summary
}
```

三個題組的 `cloud_summary` 都要滿足延遲、完整性與原有命中檢查。若延遲及完整性通過，但有品質未達門檻的題組，改用 `cohere/rerank-5-pro` 跑同一批題組並另存結果。報告彙整 OpenRouter 回傳的費用與 `total_tokens`，同時列出各欄位的回傳筆數與依公開單價計算的估價。
