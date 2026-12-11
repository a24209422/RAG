# 以截圖查新聞：圖片 KB

使用者上傳新聞或影片截圖，系統用 Voyage 多模態向量（經 OpenRouter）找出 KB 裡的原圖，
圖表再用本機 OCR 的數字驗證季別，最後只用該頁文字與所屬新聞回答（`POST /news/ask-image`）。
這份文件說明 KB 怎麼建、什麼時候要重建、收錄來源的授權規則。

## 來源清單格式

來源清單是 JSONL，一行一筆，範例見 `data/figures/kb-sources.jsonl`，欄位定義見
`news_rag/figures/kb_sources.py`（有多餘欄位或格式錯誤會一次列出所有錯誤）。

| 欄位 | 說明 |
| --- | --- |
| `id` | 來源代號，不可重複 |
| `news_id` | 所屬新聞的 id，該新聞必須已匯入資料庫 |
| `kind` | `deck`（法說會簡報）、`keynote`（發表會簡報）、`photo`、`image`（新聞照片） |
| `source_url` | 來源頁面 |
| `file_url` | 檔案下載網址 |
| `credit` | 來源署名，必填 |
| `license_note` | 授權或使用限制的說明 |
| `pages` | 選用，要收錄的頁碼，從 1 起算；不填就收全部頁 |
| `period` | `deck` 必填，格式如 `2025Q4` 或 `FY2025Q4`；`keynote` 不可填 |
| `caption` | `photo`、`image` 必填，圖片說明 |

`deck` 一定要有 `period`：同一家公司每季用同一套範本，只靠向量分不出季別，要靠頁面數字驗證。

## 建立 KB

兩步都要對「API 實際讀取的資料庫」執行，也就是 `.env` 的 `NEWS_DB_PATH`（預設
`data/ai-news.sqlite3`）。KB 建進另一個資料庫時，API 會回
「圖片 KB 尚未建立或需要重建」。

1. 先匯入來源所屬的新聞。缺新聞時，下一步會列出缺少的新聞並且什麼都不寫入。

   ```powershell
   python -m news_rag.import_news --db data/ai-news.sqlite3 data/news/figure-events.jsonl
   ```

2. 收錄圖片。

   ```powershell
   python -m news_rag.figures.import_figures --db data/ai-news.sqlite3 data/figures/kb-sources.jsonl
   ```

   - `--cache-dir`：下載檔、頁面圖、向量與 OCR 的快取，預設 `.cache/figures/kb`。
   - `--no-ocr`：不跑本機 OCR（圖表的季別驗證會缺資料，只在除錯時用）。
   - 下載失敗時指令會印出檔名，把檔案手動放到 `<cache-dir>/files` 後重跑。

向量算過就存在快取，檔案沒變時重跑不再呼叫付費的向量服務；OCR 文字在 id 與檔案雜湊都沒變時沿用。

## 什麼時候要重建

- 換向量模型或 `max_pixels`：KB 內記錄的向量設定與目前不符，API 回 503，要重跑收錄指令。
  門檻也要重新校準。
- 來源檔案改了（例如簡報改版）：重跑收錄指令，雜湊變了的檔案會重算。
- 來源清單增減項目：重跑收錄指令。

## 門檻與校準

預設門檻是 `news_rag/figures/identify.py` 的 `FigureThresholds`，由校準資料算出；
`NEWS_FIGURE_*` 環境變數可覆寫，但沒有重新校準前不建議改。校準的方法、資料與結果見
[設計說明](design-notes.md#新聞圖片-kb-校準2026-12-03)。重新校準用
`python -m news_rag.figures.calibrate_kb ocr-gate` 與 `thresholds`（兩者都需要 `--db`、`--run-dir`；
`thresholds` 會呼叫付費向量，加 `--yes` 才真的執行）。

## 授權與署名規則

- 收錄的簡報與照片僅限本機研究用，不對外散布。
- 每筆來源都要填 `credit`（來源署名）與 `license_note`（授權或使用限制）；
  來源頁面沒有載明授權的，要在 `license_note` 寫明並維持僅本機研究用。
- 不修改原檔：KB 只存原始檔案與由它產生的頁面圖、向量與 OCR 文字。
- 對外呈現這些圖時要標註 `credit`。
- 設計背景見 `docs/superpowers/specs/2026-12-02-figure-kb-design.md`。
