# 從新聞查股價反應

在「新聞問答」可直接問「黃仁勳離職後，NVIDIA 股價怎麼走？」或「台積電公布 2026 年第二季財報後股價怎麼走？」。回答會引用已收錄公告，並附上公告後第 1、5 個正式收盤的漲跌幅、同期加權股價指數或 SPY，以及新聞和行情來源。找到多則相符公告時，可在回答內選擇。也可到「股價反應」用新聞標題、公司名稱或股票代號查詢。

截止日按台北時間解讀。可以從快速設定選日期，也可以直接在股價問題寫「截至 2026-11-24」或「截至 2026 年 11 月 24 日」。兩處都指定時採較早日期。

## 匯入公告與行情

首批公告包含 2330、2317、NVDA、AMD。行情批次以 2026-11-27 為截止日，價格來源是臺灣證券交易所與 Yahoo Finance。準備工具透過 `curl` 取公開資料，行情檔保存在本機快取。

```powershell
python -m news_rag.prepare_market TW
python -m news_rag.prepare_market US
python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/stock-filings.jsonl
python -m news_rag.import_market --db data/ai-news.sqlite3 --batch .cache/stock-news/tw-2026-11-27.json
python -m news_rag.import_market --db data/ai-news.sqlite3 --batch .cache/stock-news/us-2026-11-27.json
```

新聞與行情可從相同批次重送。行情 JSON 含市場、批次 ID、資料截止日、交易日程、個股與基準的收盤價，以及可核對的價格調整資訊。重新下載到更正資料時，使用新批次 ID 並在 `replaces` 指定目前批次 ID。股價反應可在純全文模式下查詢。若使用既有的新聞問答向量功能，匯入新聞後依[混合檢索](hybrid-search.md)的正文索引流程重建。

## API

API 以 `POST /stock-news/search` 收 `query` 和選用的 `as_of`，回傳選擇清單。以 `POST /stock-news/reaction` 送出 `news_id`、`stock`（含 `market` 與 `symbol`）和相同的選用截止日，即可取得個股與市場基準的觀察結果。

新聞問答使用 `POST /news/ask`，行情與候選在 `stock_context`。選擇候選時，沿用原問題、主題及截止日，另帶 `stock_selection` 的 `news_id` 和 `stock`。

## 評測

```powershell
python -m news_rag.evaluate_stock_qa --db data/ai-news.sqlite3 --questions data/news/eval-stock-qa.jsonl --snapshot-date 2026-11-27
python -m news_rag.evaluate_stock_qa --db data/ai-news.sqlite3 --questions data/news/eval-stock-qa.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR
```

其他指標直接測股價元件；`routed_consistent` 另把每題送進 `/news/ask` 使用的 `answer_question`，計算回傳的 `stock_context` 與元件結果相同的題數。少於題數時，代表 API 會把該題送到別的分支（例如同時像類例題的問句會先走類例）。
