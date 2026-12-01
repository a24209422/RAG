# AI 新聞追蹤 RAG

以繁體中文查詢台灣 AI 伺服器與晶片供應鏈，以及全球 AI 重大事件。首頁提供時間軸、公告發布日、來源連結與歷史截止日。固定語料可重建 SQLite 全文及本機向量索引。

## 啟動 Demo

在專案根目錄執行：

```powershell
python -m pip install -r requirements.txt
python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/seed.jsonl
python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/update.jsonl
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

另開一個終端啟動前端：

```powershell
cd frontend
npm ci
npm run dev
```

開啟 [新聞問答](http://localhost:5173/) 或 [API 文件](http://localhost:8000/docs)。重跑匯入命令會顯示已存在的筆數。要看更新前後的差異，可在匯入 update 批次之前先問一次。

API 以 `NEWS_DB_PATH` 選擇資料庫（預設 `data/ai-news.sqlite3`），每次請求重新讀取，改 `.env` 不必重啟；在終端用 `$env:` 設定則要重啟。API 不會自動建立資料庫，檔案不存在時回 503 並列出路徑，請先執行上方的匯入命令。

## 保存新聞正文

JSONL 的每筆新聞可以提供選填的 `body`，內容是正文文字。用空白行保留段落，若原文有小標可用 Markdown `##` 標示。Demo 的初始與更新批次各含一份 NVIDIA 8-K 的報告正文。

重跑匯入時，只要版本 ID 與其他欄位相同，就能替沒有正文的既有紀錄補錄，命令會回報 `backfilled` 筆數。補錄前請核對正文確實屬於該公開版本。來源有修訂時，用新 ID 與 `revision_public_at` 記錄可證明的公開時間；原版本會留給歷史查詢。

## 啟用混合檢索

預設使用本機 [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) 模型目錄（dense 向量取 [CLS]、1,024 維、查詢與文件都不加前綴）。也可改用 [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)：設定 `NEWS_EMBED_MODEL_FAMILY=e5`，命令列加 `--model-family e5`。e5 建索引快很多，適合先做實驗；兩者的比較見[設計說明](docs/design-notes.md#問答評測)。

```powershell
python -m pip install -r requirements-news-embedding.txt
$env:NEWS_EMBED_MODEL_DIR = 'D:/models/path/to/local/bge-m3-snapshot'
python -m news_rag.embeddings --db data/ai-news.sqlite3 --model-dir $env:NEWS_EMBED_MODEL_DIR
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

模型種類決定查詢前綴、池化方式與相似度門檻（bge-m3 為 0.45，e5 為 0.82），寫進索引的 profile 名稱。種類與索引不一致時視為索引缺失、退回全文搜尋，不會混用。bge-m3 約需 2 GB 記憶體，CPU 上每次查詢編碼約 0.16 秒，正文索引約 4,000 段時重建約需 1 小時；有 CUDA 版 PyTorch 時自動改用 GPU。

預設建置正文向量，有正文時以片段檢索，缺正文時使用標題與摘要。舊版向量索引及匯入或補錄後過期的索引，都會先退回關鍵字搜尋，直到重建。關鍵字搜尋使用標題、摘要與別名。更換本機模型目錄或更新權重時重建索引並重啟 API。首頁顯示本次使用的是混合檢索或全文搜尋。

向量以 float32 存在同一個 SQLite，相似度由 [sqlite-vec](https://github.com/asg017/sqlite-vec) 在資料庫內計算（`requirements-news-embedding.txt` 已包含）。未安裝 sqlite-vec，或資料庫裡還是舊版 JSON 格式的向量時，會退回全文搜尋；更新後請重建一次索引。

預設以本機證據模式呈現命中的正文片段，沒有正文命中時顯示摘要，時間軸沿用各來源摘要。若要用模型寫回答，設定 `NEWS_CHAT_URL`（相容 Chat Completions 的完整端點）、`NEWS_CHAT_MODEL`，以及端點要求的 `NEWS_CHAT_API_KEY`。設定範例見 [.env.example](.env.example)。

新聞內容問答可分別設定 `NEWS_EXACT_SEC_FILING=true` 及 `NEWS_CITATION_EVIDENCE=true`，兩者預設停用。前者在能辨識唯一發行人、完整表單及申報日時比對 SEC 欄位。後者用同一向量模型比較正文與摘要，並標示回應使用的證據類型。試用前沿用上方的正文建置指令，再以相同資料庫、權重加上 `--strategy summary` 建立摘要索引。任一索引不可用時沿用現有降級方式。離線比較步驟見[新聞引文實作計畫](docs/superpowers/plans/2026-11-29-news-citation-evidence.md#離線執行)。

## 固定題組

```powershell
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval.jsonl --snapshot-date 2026-11-27
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR
```

要用相同語料與模型比較摘要和正文向量，先照上節建立預設正文索引，再另外建立摘要索引：

```powershell
python -m news_rag.embeddings --db data/ai-news.sqlite3 --model-dir $env:NEWS_EMBED_MODEL_DIR --strategy summary
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval-body.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR --compare-body
```

- 黃仁勳人事案例應列出 11 月 11 日離任與 11 月 22 日復職，並分別引用 11 月 12 日及 11 月 23 日公開的資訊。查詢截至 11 月 20 日的代理 CEO 時，證據應指向 Colette Kress。
- Vera Rubin 案例應找得到台灣系統與晶片供應鏈的來源，並依引用區分平台宣布、量產與批量出貨的說法。

`POST /news/ask` 接收 `question`、選用的 `topic` 與 `as_of`（`YYYY-MM-DD`）。可用主題為 `taiwan_supply_chain` 和 `global_ai`。

## 開發驗證

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
cd frontend
npm run lint
npm run build
```

[設計與評估口徑](docs/design-notes.md)
## 從新聞查股價反應

在「新聞問答」可直接問「黃仁勳離職後，NVIDIA 股價怎麼走？」或「台積電公布 2026 年第二季財報後股價怎麼走？」。回答會引用已收錄公告，並附上公告後第 1、5 個正式收盤的漲跌幅、同期加權股價指數或 SPY，以及新聞和行情來源。找到多則相符公告時，可在回答內選擇。也可到「股價反應」用新聞標題、公司名稱或股票代號查詢。

截止日按台北時間解讀。可以從快速設定選日期，也可以直接在股價問題寫「截至 2026-11-24」或「截至 2026 年 11 月 24 日」。兩處都指定時採較早日期。

首批公告包含 2330、2317、NVDA、AMD。行情批次以 2026-11-27 為截止日，價格來源是臺灣證券交易所與 Yahoo Finance。準備工具透過 `curl` 取公開資料，行情檔保存在本機快取。

```powershell
python -m news_rag.prepare_market TW
python -m news_rag.prepare_market US
python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/stock-filings.jsonl
python -m news_rag.import_market --db data/ai-news.sqlite3 --batch .cache/stock-news/tw-2026-11-27.json
python -m news_rag.import_market --db data/ai-news.sqlite3 --batch .cache/stock-news/us-2026-11-27.json
```

新聞與行情可從相同批次重送。行情 JSON 含市場、批次 ID、資料截止日、交易日程、個股與基準的收盤價，以及可核對的價格調整資訊。重新下載到更正資料時，使用新批次 ID 並在 `replaces` 指定目前批次 ID。股價反應可在純全文模式下查詢。若使用既有的新聞問答向量功能，匯入新聞後依上面的正文索引流程重建。

API 以 `POST /stock-news/search` 收 `query` 和選用的 `as_of`，回傳選擇清單。以 `POST /stock-news/reaction` 送出 `news_id`、`stock`（含 `market` 與 `symbol`）和相同的選用截止日，即可取得個股與市場基準的觀察結果。

新聞問答使用 `POST /news/ask`，行情與候選在 `stock_context`。選擇候選時，沿用原問題、主題及截止日，另帶 `stock_selection` 的 `news_id` 和 `stock`。

```powershell
python -m news_rag.evaluate_stock_qa --db data/ai-news.sqlite3 --questions data/news/eval-stock-qa.jsonl --snapshot-date 2026-11-27
python -m news_rag.evaluate_stock_qa --db data/ai-news.sqlite3 --questions data/news/eval-stock-qa.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR
```

其他指標直接測股價元件；`routed_consistent` 另把每題送進 `/news/ask` 使用的 `answer_question`，計算回傳的 `stock_context` 與元件結果相同的題數。少於題數時，代表 API 會把該題送到別的分支（例如同時像類例題的問句會先走類例）。

## 台美股 AI 新聞研究批次

驗收清單涵蓋台美股各 10 檔。準備工具把原始下載快取在
`.cache/research/downloads`，輸出 `manifest.json`、新聞、股票關聯與覆蓋報告。
以同一清單和原始快取重跑可得相同的快照 ID。用新的快取目錄抓下一次批次。

設定 `"fetch_bodies": true` 時，會對沒有正文或正文不到 200 字的條目抓原始網址的全文（HTML 與 PDF），
需先 `pip install -r requirements-research.txt`。抓取遵守 robots.txt，同一網站請求間隔 1 秒，
頁面日期與發布日相差超過 1 天時不採用。抓不到的條目列在輸出目錄的 `body-failures.jsonl`。
失敗紀錄存在快取目錄的 `body-failures.json`，重建快照預設不重試；要重抓失敗條目時加
`--retry-failed-bodies`，快照 ID 會因此改變。

```powershell
$researchDb = ".cache/research/pilot.sqlite3"
$pilot = python -m news_rag.prepare_research_news --config data/news/ai-research-pilot.json --output .cache/research/pilot --db $researchDb | ConvertFrom-Json

python -m news_rag.prepare_market TW --symbols 2330 2317 2382 3231 6669 2308 2376 2454 1301 2882 --output .cache/research
python -m news_rag.prepare_market US --symbols NVDA AMD MSFT AMZN GOOGL META AVGO DELL PG JPM --output .cache/research
```

以兩個行情命令印出的路徑，各跑一次
`python -m news_rag.import_market --db .cache/research/pilot.sqlite3 --batch <行情檔>`。
要沿用既有股價問答回歸題，再匯入 `data/news/stock-filings.jsonl`。
擴大行情日期可用 `--start`、`--end`。美股擴大日期時，以 `--calendar`
提供含 `sessions`、`calendar_end`、`calendar_url` 的已核對交易日程。
日程須包含提前收盤。批次截止日之後的交易日可預留觀察窗口。美股批次目前使用 Yahoo Finance，
企業場景需確認行情的使用與保存權限。

開啟前端前，將 `NEWS_DB_PATH` 指向上述 SQLite。問「AI 算力採購後，台美股供應商過去通常怎麼走？」
可查看各市場第 1、5 個交易日的個股與基準、完成樣本數及來源。
用 `as_of` 或在問題內寫「截至 YYYY-MM-DD」可回到當時可見的新聞與行情。
問預測時可選擇一則錨定事件。僅在該市場與週期達到回測門檻、關聯及行情可驗證時顯示機率。

```powershell
python -m news_rag.embeddings --db $researchDb --model-dir $env:NEWS_EMBED_MODEL_DIR
python -m news_rag.evaluate_stock_qa --db $researchDb --questions data/news/eval-ai-stock-qa.jsonl --research-snapshot $pilot.snapshot_id --model-dir $env:NEWS_EMBED_MODEL_DIR
python -m news_rag.benchmark_research --db $researchDb --snapshot $pilot.snapshot_id --passages 100000 1000000
```

回測設定 JSON 包含 `start`、`corpus_id` 和 `market_batch_ids`，例如
`{"start":"2023-11-28","corpus_id":"<快照 ID>","market_batch_ids":{"TW":"<台股批次 ID>","US":"<美股批次 ID>"}}`。
以 `python -m news_rag.backtest_ai_events --db .cache/research/pilot.sqlite3 --config <設定檔> --output .cache/research/backtest.json`
產生報告。可用 `NEWS_BACKTEST_REPORT` 指向該報告。半年的驗收快照缺乏完整訓練期，
目前在問答顯示歷史類例及預測資料狀態。
