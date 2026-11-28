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

## 保存新聞正文

JSONL 的每筆新聞可以提供選填的 `body`，內容是正文文字。用空白行保留段落，若原文有小標可用 Markdown `##` 標示。Demo 的初始與更新批次各含一份 NVIDIA 8-K 的報告正文。

重跑匯入時，只要版本 ID 與其他欄位相同，就能替沒有正文的既有紀錄補錄，命令會回報 `backfilled` 筆數。補錄前請核對正文確實屬於該公開版本。來源有修訂時，用新 ID 與 `revision_public_at` 記錄可證明的公開時間；原版本會留給歷史查詢。

## 啟用混合檢索

使用本機 `intfloat/multilingual-e5-small` 模型目錄。Demo 驗收使用固定的模型 revision。 [模型快照](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)

```powershell
python -m pip install -r requirements-news-embedding.txt
$env:NEWS_EMBED_MODEL_DIR = 'D:/models/path/to/local/e5-snapshot'
python -m news_rag.embeddings --db data/ai-news.sqlite3 --model-dir $env:NEWS_EMBED_MODEL_DIR
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

預設建置正文向量，有正文時以片段檢索，缺正文時使用標題與摘要。舊版向量索引及匯入或補錄後過期的索引，都會先退回關鍵字搜尋，直到重建。關鍵字搜尋使用標題、摘要與別名。更換本機模型目錄或更新權重時重建索引並重啟 API。首頁顯示本次使用的是混合檢索或全文搜尋。

預設以本機證據模式呈現命中的正文片段，沒有正文命中時顯示摘要，時間軸沿用各來源摘要。若要用模型寫回答，設定 `NEWS_CHAT_URL`（相容 Chat Completions 的完整端點）、`NEWS_CHAT_MODEL`，以及端點要求的 `NEWS_CHAT_API_KEY`。設定範例見 [.env.example](.env.example)。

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
