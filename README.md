# AI 新聞追蹤 RAG

以繁體中文查詢台灣 AI 伺服器與晶片供應鏈，以及全球 AI 重大事件。首頁提供時間軸、公告發布日、來源連結與歷史截止日。固定語料可重建 SQLite 全文及本機向量索引。

![新聞問答示範：事件時間軸與公告後股價](docs/media/demo.gif)

## 快速啟動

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

開啟 [新聞問答](http://localhost:5173/) 或 [API 文件](http://localhost:8000/docs)。重跑匯入命令會顯示已存在的筆數。要看更新前後的差異，可在匯入 update 批次之前先問一次。API 不會自動建立資料庫，找不到檔案時回 503。

## 功能

| 功能 | 說明 |
| --- | --- |
| [混合檢索與新聞問答](docs/hybrid-search.md) | 全文加本機向量（BGE-M3 或 E5），可接 LLM 生成回答；缺索引時退回全文搜尋 |
| [保存新聞正文](docs/news-body.md) | JSONL 的 `body` 欄位、補錄與版本修訂 |
| [從新聞查股價反應](docs/stock-reaction.md) | 公告後第 1、5 個收盤的漲跌幅，對照加權指數或 SPY |
| [台美股 AI 新聞研究批次](docs/research-batch.md) | 研究快照、正文抓取、行情匯入與回測 |

## 設定

主要環境變數，範例見 [.env.example](.env.example)：

- `NEWS_DB_PATH`：資料庫路徑，預設 `data/ai-news.sqlite3`。每次請求重新讀取，改 `.env` 不必重啟；在終端用 `$env:` 設定則要重啟。
- `NEWS_EMBED_MODEL_DIR`、`NEWS_EMBED_MODEL_FAMILY`：本機向量模型。
- `NEWS_CHAT_URL`、`NEWS_CHAT_MODEL`、`NEWS_CHAT_API_KEY`：用模型生成回答。

## API

- `POST /news/ask`：`question`、選用的 `topic`（`taiwan_supply_chain`、`global_ai`）與 `as_of`（`YYYY-MM-DD`）。
- `POST /stock-news/search`、`POST /stock-news/reaction`：股價反應，見[說明](docs/stock-reaction.md#api)。

## 開發驗證

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
cd frontend
npm run lint
npm run build
```

設計取捨與評估結果見[設計說明](docs/design-notes.md)。
