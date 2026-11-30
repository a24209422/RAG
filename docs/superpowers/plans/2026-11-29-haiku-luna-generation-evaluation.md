# Haiku 5.5 與 GPT‑6 Luna 新聞問答實作計畫

> 實作時用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐項完成。以下方核取方塊追蹤驗證結果。

**目標**　用同一批繁中新聞題，比較 `anthropic/claude-haiku-5.5` 與 `openai/gpt-6-luna` 是否答完問題、答對細節、引用支持答案的來源，以及證據不足時是否回傳空陣列。

**架構**　先離線固定題目和模型實際收到的證據，再用 OpenRouter 逐題重播。用現有回答格式驗證輸出，並以人工標註的答題要點盲評。每題同時保留檢索、生成和評分結果，讓漏答可以追到發生的位置。

**技術**　Python 3.13、SQLite、現有 E5 索引、httpx、Pydantic、pytest、OpenRouter Chat Completions。

**設計依據**　沿用[前次新聞段落評測](2026-11-29-news-passage-rerank-evaluation.md)的研究快照與檢索設定。本文件的「比較設計」固定本次實作口徑。

## 比較設計

- **首輪只測兩個生成模型。** 每題先檢索一次，兩個模型收到相同且同順序的 `messages`。正確答案、引用標註和截止日後的資料都留在本機。直接透過 `/news/ask` 輪替模型適合驗證上線流程，因為該路徑會在生成失敗時回傳證據，主評測採用請求重播以保留原始失敗原因。
- **首輪提案為 12 題。** 8 題有答案，至少 4 題要求兩個以上的要點，至少 3 題需要讀英文來源後用繁中回答，至少 1 題需要兩個來源。另有 4 題資料不足，涵蓋超出語料、時間截止及有相關證據卻缺少所問事實。兩組都用同一份凍結題組；題目或證據有更動就另開新版並重跑兩組。
- **固定證據來源。** 使用 2026-11-27 台北日終、前次研究快照、同一個 E5 profile、前五篇、正文與摘要選擇、SEC 欄位比對。每題可指定更早的 `as_of`。標註可作答性時只看送出的摘要、正文與相鄰補讀文字；整份申報中有答案但模型未收到時，記作檢索缺證據。
- **固定生成設定。** 使用非串流 Chat Completions、`reasoning: {"enabled": false}`、`max_completion_tokens: 512` 和現有的 15 秒 HTTP 逾時設定。只讓模型 ID 隨組別變動。維持現行以提示詞要求 JSON 陣列的方式，讓格式失敗能反映在評測結果。若試跑發現其中一組無法採用共用設定，先記錄拒絕原因並以新版設定重跑兩組。 [推理設定](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) · [Chat Completions 參數](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request)
- **付費規模。** 每個模型先跑 1 題有答案、1 題有證據的資料不足題，再各跑完整可送題組。每份凍結題組首輪最多 28 次 POST，逐題串行，失敗也計入次數。公開標準價均為每百萬輸入／輸出 US$0.10／$0.50。用每次 4,000 輸入與 512 計費輸出示例，28 次約 US$0.02；這是估算，實測金額以帳務回傳為準。 [Haiku](https://openrouter.ai/anthropic/claude-haiku-5.5) · [Luna](https://openrouter.ai/openai/gpt-6-luna)

## 題組與評分

以既有題組的 `citation-tsmc-q2-original-zh`、`citation-tsmc-q3-original-zh`、`citation-nvidia-original-zh`、`passage-amd-backlog-zh`、`passage-amzn-deferral`、`passage-nvda-capacity-zh` 和 `passage-goog-revenue` 為正例素材。改成直接提問，例如「台積電 2026 年第二季，2 奈米製程出貨佔哪一項銷售金額？比例是多少？」第 8 題可比較台積電第二季與第三季兩項不同的製程指標，各自要求分母、比例及來源。所有要點都回到固定快照核對。逐字引用、股價反應和歷史類例走專案其他路徑，本輪的 CLI 在準備階段拒絕這些題型。 [引文題組](../../../data/news/eval-news-citation-evidence.jsonl) · [段落題組](../../../data/news/eval-news-passage-rerank.jsonl)

保留 `citation-negative-out-of-domain` 和 `citation-negative-cutoff`。另外以相關文件提問其未揭露的結果，例如詢問 AMD 2026-11-04 的 10-Q 是否揭露合約在 2027 年 12 月實際認列的金額，或 NVIDIA 2026-08-26 的 10-Q 是否揭露 2027 年 12 月供應承諾的實際履約金額。凍結前須確認至少兩道無答案題確實檢索到相關證據，但送出的內容無法支持題目所問事實。沒有檢索結果的題保留在報告，走現有的 `insufficient` 路徑。 [無答案題組](../../../data/news/eval-news-citation-negative.jsonl)

| 指標 | 分母與評分規則 |
| --- | --- |
| 檢索證據覆蓋 | 8 道標註可答題。逐項記錄模型收到的證據是否足以作答，並列出涵蓋所有要點的題數 |
| **完整答題率** | 主指標。以證據涵蓋所有要點的可答題為分母，全部要點正確且無實質錯誤才算完整。另以 8 道可答題回報端到端完整率，檢索缺證據和生成失敗都計入分母 |
| 要點覆蓋率 | 已送出證據可支持的要點為分母。語義等價可得分，日期、幣別、單位、百分比和所指期間須一致。只答對部分要點時逐項計分。有實質錯誤另記，即使同句也寫出正確值 |
| 引用正確率 | 以通過格式驗證的生成陳述為分母，逐句核對該句引用的來源是否共同支持其主張。另列引用 ID 無效題數。分母為零時顯示無樣本 |
| 拒答正確率 | 以有證據可送的無答案題為分母，符合合約的 `[]` 得分。無命中直接回傳 `insufficient` 的題另報。可答題回 `[]` 記為誤拒答 |
| JSON、延遲、費用 | 以所有正式 POST 嘗試為分母回報 JSON 結構通過率及逾時率。p50／p95 使用 HTTP 2xx 回應的耗時，註明樣本數。逐題記錄 API 回傳的 token、費用與欠缺用量的筆數 |

人工評分先隱藏模型與提供者名稱，再依每題的標註要點逐項核對。原始回應中的錯誤、截斷或無效格式需可追溯，兩組均保留分母。正式結果以完整答題率為主，並列出成對勝／負／平的題目、無根據陳述和拒答錯誤。若勝負只出現在單題或操作失敗，先列出是哪幾題，再以新增難題或同設定重跑確認。

## 審查重點

- 同一來源只供應其中一個要點時，兩組仍保留相同的資料，主指標另以證據完整題計算（任務 1、3）。
- 空檢索和有相關證據的無答案題分開，只有後者產生模型請求並計入拒答比較（任務 1、2）。
- 格式有效但引用了錯篇、時間錯置或日期單位錯誤時，格式與語義分數各按其口徑記錄（任務 2、3）。
- `[]`、格式錯誤、截斷、429 和逾時各有不同結果，無效資料不會成為正常拒答（任務 2）。
- 磁碟上的原始結果能追到固定請求與模型，盲評資料不顯示組別，漏評或重複標註須在彙總前報錯（任務 2、3）。

## 檔案與責任

| 檔案 | 規劃 |
| --- | --- |
| `data/news/eval-news-generation.jsonl` | 新增固定題目、要點及可採用的來源標註 |
| `news_rag/answer.py` | 共用現行訊息組裝、JSON 解析與來源 ID 核對 |
| `news_rag/evaluate_generation.py` | 新增離線 `prepare`、雲端 `run`、離線 `summarize` 三個命令 |
| `tests/test_generation_eval.py`、`tests/test_news_api.py` | 驗證同輸入、錯誤分類、分母及既有回答模式 |
| `.cache/research/generation-eval/` | 放凍結輸入、逐題結果、盲評檔與摘要 |

## 任務 1　建立固定題組與重播輸入

**介面**　在 `news_rag/answer.py` 提取 `build_chat_messages(question: str, evidence: Sequence[NewsRecord]) -> list[dict[str, str]]`，由 `ChatGenerator.generate` 和評測共用。在 `news_rag/evaluate_generation.py` 定義 `prepare_cases(store: NewsStore, cases: list[GenerationCase], *, snapshot_id: str, snapshot_date: date, provider: EmbeddingProvider) -> FrozenRun`。

- [ ] 在 `tests/test_generation_eval.py` 寫 `test_prepare_cases_preserves_prompt_and_visibility` 和 `test_prepare_cases_distinguishes_empty_and_partial_evidence`。以固定檢索結果斷言組出的 `messages` 與 `ChatGenerator` 實際送出的一致，晚於截止日的來源不出現。兩個要點只找到一項時允許重播，並標記該題為缺部分證據。空結果保留在報告，`messages` 為 `None`。
- [ ] 跑 `python -m pytest -q tests/test_generation_eval.py -k prepare_cases`，確認測試先因缺新介面失敗。
- [ ] 建立 12 筆 JSONL。每筆有 `id`、`question`、`as_of`、`expected_status`。可答題有 `points`，每個要點有 `id`、`expected`、`source_ids`。無答案題以 `insufficient_reason` 說明缺少何種證據。拒絕重複題目／要點 ID、可答題無標註、無答案題帶正例標註及其他回答路徑。
- [ ] 實作 `prepare`。重用 `_snapshot_store`、`current_corpus_id`、`LocalEmbedding` 和 `retrieve`。檢索參數含 `research_only=True`、`research_snapshot_id`、`limit=5`、`select_citation_evidence=True`、`exact_sec_filing=True`。遇快照不符、正文或摘要索引不可用時回非零狀態。個別題無命中照樣寫入。凍結研究快照 ID、日期、向量 profile、題檔 SHA-256、每題 `messages`、有序來源 ID 及 `messages` SHA-256。
- [ ] 離線核對凍結檔的 `evidence_review`。每道可答題為各要點填入已送出的支持來源 ID，缺證據填空陣列。每道無答案題確認目前證據無法作答並寫簡短依據。審閱時沿用原有的 `messages` 與其雜湊。`run` 在發請求前驗證審閱已填、支持來源屬於該題、每題輸入雜湊相符，並把完整凍結檔的 SHA-256 寫進每筆結果。`summarize` 用該雜湊核對批次。
- [ ] 跑 `python -m pytest -q tests/test_generation_eval.py -k prepare_cases` 和 `python -m pytest -q tests/test_news_api.py`，確認新測試與現有生成／證據模式測試通過。使用下方命令產生固定輸入，核對 8／4 題分布及至少兩道有證據的無答案題。

## 任務 2　重播兩組生成請求並留存診斷

**介面**　在 `news_rag/answer.py` 共用 `parse_chat_statements(content: str) -> list[Statement]` 與 `validate_statement_sources(statements: list[Statement], source_ids: Collection[str]) -> None`。在 `news_rag/evaluate_generation.py` 定義 `run_comparison(frozen: FrozenRun, client: httpx.Client, *, api_key: str, smoke: bool = False) -> list[GenerationAttempt]`。

- [ ] 寫 `test_run_comparison_replays_identical_messages`、`test_run_comparison_classifies_failures`。以 `httpx.MockTransport` 斷言每個有輸入的題兩個 POST 除 `model` 外相同，無輸入題無請求。參數化測 `[]`、格式錯誤、未知 ID、`finish_reason=length`、429、逾時及缺 `usage`。費用不明須保留缺值，格式合格但 ID 無效須同時保留兩項判定。
- [ ] 跑 `python -m pytest -q tests/test_generation_eval.py -k run_comparison`，確認測試先因缺新介面失敗。
- [ ] 實作 `run`。依題序交替哪個模型先送。`--smoke` 取第一道證據足夠的可答題以及第一道有證據的無答案題。`OPENROUTER_API_KEY` 直接從程序環境讀取，現有 `.env` 可由啟動程序載入該變數。只把模型 ID 和 `messages`、共用生成設定送入 OpenRouter。原始產物保存題目 ID、輸入雜湊、請求及回傳模型名、回應 ID、HTTP 狀態、`finish_reason`、耗時、`message.content`、解析狀態、用量與費用；忽略回應中的推理欄位，檔案及日誌排除金鑰和授權標頭。
- [ ] 分別記錄 `ok`、`insufficient`、`invalid_json`、`invalid_citation`、`truncated`、`timeout`、`http_error`、`invalid_response` 與 `transport_error`。`insufficient` 只表示正常解析到 `[]`。逐題繼續，429／逾時都保留原結果；401／403 記下錯誤後結束當輪。CLI 將已取得的結果增量寫入 JSONL，以便檢查中止的執行。輸出檔已存在時拒絕追加，避免重複計費及混合試跑與正式結果。
- [ ] 跑 `python -m pytest -q tests/test_generation_eval.py -k run_comparison` 和 `python -m pytest -q tests/test_news_api.py`。用替代 transport 確認輸出有診斷且正式問答仍採既有降級行為。

## 任務 3　盲評、正式比較及驗證

**介面**　在 `news_rag/evaluate_generation.py` 定義 `summarize_comparison(frozen: FrozenRun, attempts: list[GenerationAttempt], grades: list[AnswerGrade]) -> dict`。`grades` 以隨機評分 ID 對應可供評分的回答，含逐要點是否正確、實質錯誤清單、逐陳述引用是否支持及評分依據。

- [ ] 寫 `test_summarize_comparison_keeps_failure_denominators` 和 `test_summarize_comparison_requires_complete_grades`。用四種題目固定分母，有完整證據的可答題遇逾時為未完整，缺證據題只進端到端可答分母，有證據的無答案題才進模型拒答分母，空檢索題產生零次請求。驗證只猜中一個要點分數為 1/2，語義錯誤或引用錯篇不給完整分。彙總前拒絕漏評、重複評分、異批次輸入及錯誤要點 ID。
- [ ] 跑 `python -m pytest -q tests/test_generation_eval.py -k summarize`，確認測試先因缺彙總介面失敗。
- [ ] 實作 `summarize`。未提供 `--grades` 時用 `--blind-output` 匯出匿名評分資料，提供 `--grades` 時以同一批資料產出比較。匿名檔包含題目、證據、答案及標註要點，隱去模型、提供者、延遲及費用。保留每題配對差異與每個指標分母。正式報告標明請求失敗與未跑件數，每組正式嘗試少於 20 筆時同時列出最慢的一筆，避免過度解讀 p95。
- [ ] 依下方命令先跑 4 次試跑。核對輸入雜湊相同、兩組都能接收共用參數、JSON 能正常解析且用量欄位可讀。試跑的答題正誤仍照實保留。確認通道可用後再跑正式題組，盲評、揭盲並產出比較表，列出完整答題率、拒答錯誤、引用錯誤、延遲和實際費用。
- [ ] 跑 `python -m pytest -q` 與 `python -m ruff check .`，確認兩者通過。若實作另涉及前端，在 `frontend/` 跑 `npm run lint` 與 `npm run build`。提交時只暫存本計畫對應的程式及題檔，中文訊息寫「用固定新聞證據比較 Haiku 與 Luna」。

## 實作完成後的執行命令

從 repo 根目錄執行。用 PowerShell 工作階段提供 `OPENROUTER_API_KEY`，避免將金鑰寫進命令歷史。`prepare` 與 `summarize` 可離線執行。完成凍結題組的引用核對再執行 `run`。

```powershell
$generationEval = '.cache/research/generation-eval'
$snapshot = 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4'
python -m news_rag.evaluate_generation prepare `
    --db '.cache/research/news-citation-evidence.sqlite3' `
    --model-dir '.cache/research/e5-small' `
    --snapshot-date 2026-11-27 --research-snapshot $snapshot `
    --questions data/news/eval-news-generation.jsonl --output "$generationEval/frozen.json"
python -m news_rag.evaluate_generation run --frozen "$generationEval/frozen.json" `
    --smoke --output "$generationEval/smoke.jsonl"
python -m news_rag.evaluate_generation run --frozen "$generationEval/frozen.json" `
    --output "$generationEval/attempts.jsonl"
python -m news_rag.evaluate_generation summarize --frozen "$generationEval/frozen.json" `
    --attempts "$generationEval/attempts.jsonl" --blind-output "$generationEval/blind.jsonl"
# 完成逐題盲評，讓每筆評分依匿名 ID 對回作答。
python -m news_rag.evaluate_generation summarize --frozen "$generationEval/frozen.json" `
    --attempts "$generationEval/attempts.jsonl" --grades "$generationEval/grades.jsonl" `
    --output "$generationEval/report.json"
```

## 首輪實測結果

12 題中有 11 題檢索到資料並送出，每模型各 11 次，另有 4 次試跑。8 道原先標註可答的題目中，AMD 的履約義務金額與 Amazon 的未實現收入未出現在送出的證據，兩題留在端到端分母。北極燕鷗題無檢索結果，直接走資料不足。

| 指標 | Haiku 5.5 | GPT‑6 Luna |
| --- | ---: | ---: |
| 證據完整題答對 | 3/6 | 6/6 |
| 端到端完整回答 | 3/8 | 6/8 |
| 有證據的答題要點 | 6/10 | 10/10 |
| JSON 格式通過 | 4/11 | 11/11 |
| 有結果的無答案題依合約回傳 `[]` | 0/3 | 2/3 |
| 已解析陳述的引用支持 | 4/4 | 7/8 |
| p50 / 最慢耗時（秒） | 1.23 / 1.78 | 0.94 / 1.69 |
| 正式請求回報費用（美元） | 0.0027094 | 0.001572955 |

Haiku 的 7 筆格式失敗都把 JSON 包在 Markdown 程式碼框內。Luna 在一題資料不足時加上另一類承諾的金額，且回傳了帶陳述的陣列，因此未通過該題的引用與拒答評分。首輪結果支持先用 Luna 驗證現有回答流程。原始資料與盲評存放於 `.cache/research/generation-eval/`，試跑與正式請求合計回報 US$0.00550363。

Amazon 題的標註來源 ID 在審查後已更正。首輪的實際請求一開始就使用正確來源，該來源沒有送出標註所需段落，修正不影響首輪分數。保留原凍結檔及其雜湊以重現首輪報告。
