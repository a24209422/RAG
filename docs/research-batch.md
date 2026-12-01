# 台美股 AI 新聞研究批次

驗收清單涵蓋台美股各 10 檔。準備工具把原始下載快取在
`.cache/research/downloads`，輸出 `manifest.json`、新聞、股票關聯與覆蓋報告。
以同一清單和原始快取重跑可得相同的快照 ID。用新的快取目錄抓下一次批次。

## 抓取正文

設定 `"fetch_bodies": true` 時，會對沒有正文或正文不到 200 字的條目抓原始網址的全文（HTML 與 PDF），
需先 `pip install -r requirements-research.txt`。抓取遵守 robots.txt，同一網站請求間隔 1 秒，
頁面日期與發布日相差超過 1 天時不採用。抓不到的條目列在輸出目錄的 `body-failures.jsonl`。
失敗紀錄存在快取目錄的 `body-failures.json`，重建快照預設不重試；要重抓失敗條目時加
`--retry-failed-bodies`，快照 ID 會因此改變。

## 建立快照與行情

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

## 查詢

開啟前端前，將 `NEWS_DB_PATH` 指向上述 SQLite。問「AI 算力採購後，台美股供應商過去通常怎麼走？」
可查看各市場第 1、5 個交易日的個股與基準、完成樣本數及來源。
用 `as_of` 或在問題內寫「截至 YYYY-MM-DD」可回到當時可見的新聞與行情。
問預測時可選擇一則錨定事件。僅在該市場與週期達到回測門檻、關聯及行情可驗證時顯示機率。

## 評測、壓測與回測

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
