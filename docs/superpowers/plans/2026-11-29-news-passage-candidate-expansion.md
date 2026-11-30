# 擴大 E5 正文候選與 BGE 段落重排評測計畫

> 實作時使用 `superpowers:executing-plans`，沿用前次段落評測的 Native 執行方式。

**目標**　量出放寬 E5 正文候選限制多找回多少正確 chunk，再量 BGE 能否把新找回的證據推進前三，以及增加多少 CPU 時間和查詢延遲。

**方法**　第一階段只用 E5，測試每篇段落上限與正文相似度門檻。第二階段鎖定一組擴大設定，兩個模型對每題的同一批 chunk 分別排序。兩階段共用前五篇文章及其 RRF 順序。

**工具**　Python、SQLite 固定研究快照、`multilingual-e5-small`、`BAAI/bge-reranker-v2-m3`、pytest。

**設計依據**　承接前次固定候選 A/B，使用同一份快照、題組、模型及正文索引。[前次段落評測與結果](2026-11-29-news-passage-rerank-evaluation.md#固定快照評測結果)

## 基準與實驗矩陣

前次每篇最多 3 段、正文 cosine 至少 0.80。新增段落題有 11/14 題的完整證據已入池，改用 BGE 後 Top 3 仍為 11/14。Microsoft 消費者訂閱、NVIDIA 供應承諾及 Alphabet 營收認列三題的正確文章都在第 1 名，所需原文均在索引序號 3。補充題的 Amazon 文章也在第 1 名，所需原文在索引序號 0。這四題用來檢查新候選，逐題記錄 E5 分數、篇內分數名次及哪項限制擋住它。原始題的台積電第三季英文題文章排第 10，保留作為文章漏失的對照。[前次逐題結果](2026-11-29-news-passage-rerank-evaluation.md#固定快照評測結果)

| 每篇上限 | 門檻 0.80 | 門檻 0.78 | 門檻 0.76 | 每題最多 chunk |
| ---: | --- | --- | --- | ---: |
| 3 | 現行基準 | 只放寬門檻 | 只放寬門檻 | 15 |
| 5 | 只放寬上限 | 同時放寬 | 同時放寬 | 25 |
| 8 | 只放寬上限 | 同時放寬 | 同時放寬 | 40 |

這組試跑值用來量單一限制的影響，也檢查同時放寬時才會入池的 chunk。正文門檻含等於下限的分數。參與文章 RRF 的向量分數下限維持 0.82。前二十名沿用現行設定，供診斷文章順位。

## 共通限制

- 固定 2026-11-27 台北日終研究快照、每題自己的 `as_of`、新聞版本、去重、SEC 欄位篩選及正文與摘要索引。實驗由離線評測 CLI 啟動，線上 API 繼續使用既有預設。
- 新增段落題為主要題組（14 道正文標註題），補充題（6 道）及原始研究題（3 道）各自用於回歸比較。每組附同一份四題無答案控制組，分開報各組分母，不跨組加總。正文主指標只納入有正文標註的題。無答案控制另外報原始控制題 ID，避免和題組自帶的無答案題混算。
- 正確 chunk 以索引中的單一區間為單位。該版本 `body[start:end]` 必須包含同一 `news_id` 的標註引文，比對只正規化空白。每題若有多筆標註，Top 3 成功表示前三段合計覆蓋全部標註。
- E5 以 cosine 降冪排序，依現行 RRF 文章順位與 chunk 序號處理同分。BGE 每次評分收到 `(問題, body[start:end])`，同分沿用 E5 順序，沿用 512 token 與 batch size 8。候選為零或一段時跳過 BGE。
- A/B 讀取同一評測副本。無法確認快照、索引、候選身分或評分結果時，該次評測以非零狀態結束。報告中的截止日後來源數須為 0。

## 任務 1　參數化離線正文候選

**檔案**　`news_rag/citation_evidence.py`、`news_rag/retrieval.py`、`news_rag/evaluate_stock_qa.py`。測試放在 `tests/test_citation_evidence.py`、`tests/test_news_retrieval.py` 和 `tests/test_stock_qa_eval.py`。

- [ ] 加入門檻與上限的測試。用有 0.80、0.79、0.78 及更多高分段落的合成文章，斷言上限 3→5 只新增原門檻內段落，門檻 0.80→0.78 只在尚有名額時新增低分段落，0.78 本身可入池。另測同篇多段、只有摘要、SEC 同日不同表單及歷史截止日。
- [ ] 為 `citation_candidates(..., *, max_per_article: int = 3)` 與 `retrieve(..., citation_candidate_max_per_article: int = 3, citation_candidate_min_score: float = 0.80)` 加入參數。用新正文門檻擷取分數，文章 RRF 仍只用 `score >= 0.82`。擴大段落池寫入 `RetrievalResult.citation_candidates`。正文／摘要的原有引文選擇仍用 `>= 0.80` 且每篇前三段，以便保留既有引文指標口徑。
- [ ] 讓 `evaluate_news_citations` 的段落評測分支接收並轉傳相同設定。新增 `--passage-candidate-max-per-article`（`3`、`5`、`8`）與 `--passage-candidate-min-score`（`0.80`、`0.78`、`0.76`），只在 `--news-citations` 搭配 `--passage-candidate-report` 或 `--passage-rerank-model-dir` 時接受。舊命令沿用 `3 / 0.80`。
- [ ] 跑 `python -m pytest -q tests/test_citation_evidence.py tests/test_news_retrieval.py tests/test_stock_qa_eval.py`。確認每種設定的有序文章 ID 都和基準一致，放寬後的正文候選包含原池，無效 CLI 值會報錯。

## 任務 2　量出段落召回增量並鎖定候選

**檔案**　`news_rag/evaluate_stock_qa.py`、`tests/test_stock_qa_eval.py`。逐題 JSON 放在 `.cache/research/passage-expansion/`。

- [ ] 擴充 `_indexed_quote_details` 和 `_passage_row` 的診斷。記錄題目 ID、文章順位、每筆標註對應的完整索引 chunk、E5 cosine、門檻前的篇內分數名次與各設定是否入池。用不受候選門檻影響的同一 E5 分數計算篇內名次，診斷查詢排除於計時。漏失分別記錄為文章未進前五、前五文章無完整索引 chunk、分數低於門檻、通過門檻但超出上限。多個索引 chunk 都含同一標註時逐段記錄原因，標註有任一段入池便算覆蓋。
- [ ] 每組設定回報基準與擴大後的正確 chunk 數、標註覆蓋數及完整覆蓋題數。正確 chunk 依 `(題目 ID, news_id, ordinal, start, end)` 去重，標註依題內標註序號計數。另列新增的正確 chunk、首次覆蓋的標註及首次完整覆蓋的題，並記錄總候選數、每題 p50／p95 候選數與預計 BGE 配對數（零或一段計 0）。
- [ ] 用 `passage_pool_digest(rows: list[dict]) -> str` 對依題目 ID 排列的題目、查詢文字與截止日、各題有序前五文章 ID、E5 順序的 chunk 識別與正文 SHA-256 產生穩定 JSON SHA-256。報告寫入 `passage_pool_digest`、候選設定、快照 ID、正文與摘要索引識別、E5 profile、題組及控制題的 SHA-256。測試同一正文同一位置產生相同雜湊，交換順序、改正文或用相同序號換文章時雜湊改變。
- [ ] 先以現行基準跑一輪，核對前次完整入池題數 11/14、5/6、2/3，以及正確文章在第 10 名的台積電題。核對逐題文章與 chunk 身分。再跑完整九組設定，回報四道前五文章內的漏段各由哪項調整找回，以及新增多少無答案控制題出現正文候選。
- [ ] 在看 BGE 結果前選定一組。排除違反文章順序、候選包含關係或可見性，以及各題候選池均與基準相同的設定。先在主要題組找有新增正確 chunk 的設定。若沒有，依序在補充題與原始題找。在第一個有新增的題組，依序最大化新增完整覆蓋題數、標註覆蓋數及正確 chunk 數，再取該組預計 BGE 配對最少者。同分時取較高門檻、較小上限。若各組都沒找回正確 chunk 但有候選擴大，依主要、補充、原始的順序逐組比較預計 BGE 配對數，取第一個分出高下的最低值，仍同分則沿用門檻與上限的順序。若所有候選池與基準相同，報告原因並結束。

## 任務 3　在同一批擴大候選上比較 E5 和 BGE

**檔案**　`news_rag/evaluate_stock_qa.py`、`tests/test_stock_qa_eval.py`。沿用 `news_rag/passage_reranking.py` 的 `selected_chunks` 和 `rerank_chunks`。

- [ ] 在 `--passage-rerank-model-dir` 下接受 `--expected-passage-pool-digest SHA256`。每題只擷取一次擴大候選。E5 使用原序，BGE 排列同一串 chunk。報告輸出前校驗雜湊與第一階段相同，再逐題驗證有序文章 ID、兩邊 chunk 身分集合與數量相等。測試雜湊錯配、兩個候選的同分、零段和單段、NaN、分數數量不符及推論錯誤。
- [ ] 回報三組比較。`現行 E5 → 擴大 E5` 量候選放寬對 Top 3 的影響。`擴大 E5 → 擴大 BGE` 量同池重排收益。`現行 E5 → 擴大 BGE` 量合併效果。每組各列 Top 1／3／5、Top 3 新增題與失去題 ID、差額及逐筆標註名次。
- [ ] 對基準未完整入池、放寬後首次完整入池的題另列 Top 3，並以 `false → true` 計算 BGE 新增、`true → false` 計算退步。另列新入池標註首次被推進前三的數量，涵蓋只補到部分標註的題。測試 E5 已把新證據排進前三時，該題只計候選擴大收益。另測新證據第 4→2、原本命中第 3→4，以及多標註題須全部進前三。
- [ ] 使用前次評測的 CPU 主機，固定 4 執行緒並串行執行。記錄 CPU 型號、兩個模型的實際裝置、PyTorch 執行緒數、模型 profile、批次大小及上限。裝置與執行緒不符的批次排除於 CPU 成本比較。每次啟動分開記錄模型載入和暖機，正式計時排除兩者及前二十診斷、標註比對、雜湊與輸出。逐題記錄從檢索到排好段落的 wall time（`perf_counter`）及 CPU time（`process_time`），BGE 推論另記一份。擴大 BGE 時間由同題 E5 擷取加上 BGE 階段得到，再對每組查詢取 p50／p95。報告另列兩組 p95 之差、逐題額外延遲的 p95、BGE 配對數及每新增一題 Top 3 的額外 CPU 秒數，淨增為零或負值時每題成本標示不適用。
- [ ] 小批抽查後，各題組以現行 E5 及鎖定設定下的 A/B 各跑三輪，用相同順序及分母，包含控制題。列出每輪 p50／p95 及三輪的 p95 中位數與範圍。Top 3 結果逐題一致才彙總。執行 `python -m pytest -q`、`python -m ruff check .`，並在 `frontend/` 執行 `npm run lint` 與 `npm run build`。

## 判讀與交付

每個題組各輸出一張含九組設定的候選矩陣及 A/B 逐題 JSON。整體摘要至少有正確 chunk 新增數、首次完整覆蓋題數、新找回證據進前三的題數、各題組 Top 3 新增／失去／淨增、查詢 p95 增量及額外 CPU 秒數。無答案控制逐題列出是否從空池變成有正文候選，以及新增候選數。它衡量暴露於排序的候選，另用現有無答案指標觀察來源回歸。

- 若 BGE 的 Top 3 淨增為零或負值，依擴大 E5 相對現行 E5 的覆蓋、Top 3 與成本決定是否值得保留擴大設定。
- 建議的下一步驗證門檻為主要 14 題中 BGE 淨增至少 2 題 Top 3，至少 1 題來自擴大後才完整入池的題，且任一題組都沒有同池 E5 的 Top 3 命中被排出前三、無答案控制新出現正文候選或晚於截止日來源。各題組以三輪 p95 中位數差計，BGE 相對同池 E5 的額外查詢延遲暫以 2 秒為預算。這些是本計畫的試驗判讀值，採用前應以未參與選參數的題組及實際服務延遲預算複驗。
- 若 BGE 有 Top 3 收益但超出判讀門檻，逐題保留收益、退步、配對數和耗時，供後續評估只在部分查詢重排的價值。

## 預定執行命令

下列新增旗標由任務 1、3 實作後可用。先準備既有的固定快照資料庫與兩個本機模型。`$bge` 使用前次評測所列的同一份本機模型快照。[前次執行環境](2026-11-29-news-passage-rerank-evaluation.md#離線命令)

```powershell
$reportDir = '.cache/research/passage-expansion'
$sets = @('eval-news-passage-rerank', 'eval-news-citation-evidence', 'eval-ai-stock-qa')
$bge = 'D:/machine learning/.hf-cache/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
$common = @(
    '--db', '.cache/research/news-citation-evidence.sqlite3',
    '--model-dir', '.cache/research/e5-small',
    '--snapshot-date', '2026-11-27',
    '--research-snapshot', 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4',
    '--citation-negative-questions', 'data/news/eval-news-citation-negative.jsonl',
    '--news-citations'
)
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
New-Item -ItemType Directory -Force -Path $reportDir | Out-Null

foreach ($set in $sets) {
    foreach ($cap in @(3, 5, 8)) {
        foreach ($score in @('0.80', '0.78', '0.76')) {
            $report = python -m news_rag.evaluate_stock_qa @common `
                --questions "data/news/$set.jsonl" --passage-candidate-report `
                --passage-candidate-max-per-article $cap --passage-candidate-min-score $score
            if ($LASTEXITCODE -ne 0) { throw "候選評測失敗 $set $cap $score" }
            $report | Set-Content -Encoding utf8 "$reportDir/e5-$set-$cap-$score.json"
        }
    }
}
```

把第一階段選定的 `$cap` 和字串 `$score` 設定好後，沿用同一個 PowerShell 工作階段執行。

```powershell
foreach ($set in $sets) {
    $frozen = Get-Content -Raw -Encoding utf8 "$reportDir/e5-$set-$cap-$score.json" |
        ConvertFrom-Json
    foreach ($round in 1..3) {
        $baseline = python -m news_rag.evaluate_stock_qa @common `
            --questions "data/news/$set.jsonl" --passage-candidate-report
        if ($LASTEXITCODE -ne 0) { throw "基準評測失敗 $set 輪次 $round" }
        $baseline | Set-Content -Encoding utf8 "$reportDir/baseline-$set-$round.json"

        $report = python -m news_rag.evaluate_stock_qa @common `
            --questions "data/news/$set.jsonl" --passage-rerank-model-dir $bge `
            --passage-candidate-max-per-article $cap --passage-candidate-min-score $score `
            --expected-passage-pool-digest $frozen.passage_pool_digest
        if ($LASTEXITCODE -ne 0) { throw "重排評測失敗 $set 輪次 $round" }
        $report | Set-Content -Encoding utf8 "$reportDir/ab-$set-$cap-$score-$round.json"
    }
}
```

## 固定快照實測

第一階段選定每篇 **8 段、cosine 0.80**。主題組多找回 3 個正確 chunk，完整候選從 11/14 到 14/14，E5 Top 3 仍為 11/14。每篇 5 段已找回 NVIDIA 和 Alphabet，8 段再找回 Microsoft。這三段篇內分數名次依序為 4、4、7。Amazon 段落 cosine 0.847、篇內第 12，台積電英文題的文章仍排第 10。門檻降到 0.78 或 0.76 在三套題組都沒有新增正確 chunk。

| 題組 | 基準完整候選 | 擴大完整候選 | E5 Top 3 基準 → 擴大 | BGE 配對基準 → 擴大 |
| --- | ---: | ---: | ---: | ---: |
| 新增段落題 | 11/14 | 14/14 | 11/14 → 11/14 | 64 → 136 |
| 前次補充題 | 5/6 | 5/6 | 5/6 → 5/6 | 49 → 96 |
| 原始研究題 | 2/3 | 2/3 | 1/3 → 1/3 | 366 → 837 |

九組候選矩陣從每題最寬設定的 E5 分數與順序推得，並與各組現行基準及選定設定的獨立擷取結果核對。三組的前五篇文章、有序前二十篇文章與截止日維持一致。四個共用無答案控制題皆無新出現的正文候選池。逐題資料與矩陣位於 `.cache/research/passage-expansion/`。

### 同池 A/B 首輪

| 題組 | Top 1 E5 → BGE | Top 3 E5 → BGE | Top 5 E5 → BGE | p95 E5 → BGE | BGE CPU 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新增段落題 | 8/14 → 12/14 | 11/14 → 13/14 | 13/14 → 14/14 | 0.67 → 21.31 秒 | 682.30 |
| 前次補充題 | 5/6 → 4/6 | 5/6 → 5/6 | 5/6 → 5/6 | 0.65 → 43.25 秒 | 436.80 |
| 原始研究題 | 0/3 → 1/3 | 1/3 → 2/3 | 2/3 → 2/3 | 0.68 → 40.83 秒 | 3,689.94 |

BGE 讓新入池的 Microsoft 從第 7 名升至第 1 名、NVIDIA 從第 4 名升至第 2 名，Alphabet 維持第 4 名。原始研究題新增的前三命中是原本就入池的台積電第二季英文題。三組都保留 E5 原有的 Top 3 命中，首輪額外 p95 均超過暫定的 2 秒預算。

### 三輪 CPU 計時

每個題組各跑三輪。逐題 Top 3 在三輪一致。下表時間為各輪分位數的中位數，括號內為最小與最大值，單位為秒。

| 題組 | 設定 | p50 | p95 |
| --- | --- | ---: | ---: |
| 新增段落題 | 現行 E5 | 0.19（0.18–0.19） | 0.76（0.70–0.77） |
| 新增段落題 | 擴大 E5 | 0.19（0.19–0.19） | 0.68（0.67–0.68） |
| 新增段落題 | 擴大 BGE | 10.65（10.59–10.96） | 19.55（19.20–21.31） |
| 前次補充題 | 現行 E5 | 0.60（0.59–0.61） | 0.70（0.65–0.80） |
| 前次補充題 | 擴大 E5 | 0.62（0.60–0.62） | 0.65（0.65–0.68） |
| 前次補充題 | 擴大 BGE | 1.11（1.09–1.11） | 42.01（41.33–43.25） |
| 原始研究題 | 現行 E5 | 0.60（0.60–0.60） | 0.66（0.64–0.67） |
| 原始研究題 | 擴大 E5 | 0.61（0.60–0.61） | 0.68（0.68–0.75） |
| 原始研究題 | 擴大 BGE | 9.02（8.47–9.77） | 40.83（38.17–43.61） |

| 題組 | 同池 Top 3 新增／失去 | 額外 p95 | 額外 CPU 秒 | 每新增命中 CPU 秒 |
| --- | ---: | ---: | ---: | ---: |
| 新增段落題 | 2／0 | +18.87 | 657.31 | 328.66 |
| 前次補充題 | 0／0 | +41.36 | 426.88 | 不適用 |
| 原始研究題 | 1／0 | +40.15 | 3,689.94 | 3,689.94 |

新找回的證據確實受益於 BGE。主要題組有兩題新證據進前三，達成命中門檻。三個題組的額外 p95 都超出暫定的 2 秒預算，這組設定的結果支持維持 BGE 於離線評估。

pytest、Ruff、前端 lint 與 build 已通過。CRAP 報告仍有若干函式超過既有門檻，詳細結果見 `.quality/report.json`。
