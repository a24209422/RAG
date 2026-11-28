# 從已收錄新聞查台美股價反應 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 從已收錄的台美股新聞查出消息公開後第 1、5 個正式收盤的股價變化、同期市場基準與可核對的來源。

**Architecture:** 新聞沿用 JSONL、SQLite、版本與引文。行情批次另外匯入正式收盤行事曆、日收盤價與公司行動資訊；查詢從同一份 SQLite 快照選定新聞版本與股票，再以程式計算報酬。新增獨立的查詢端點和前端入口，沿用既有新聞問答的資料與檢索規則。

**Tech Stack:** Python、Pydantic、SQLite/FTS5、FastAPI、pytest、React、TypeScript、Vite。

**Spec:** [已定案的設計](../specs/2026-11-28-stock-news-price-reaction-design.md)

## Global Constraints

- 第一批預設為台積電（2330）、鴻海（2317）、NVIDIA（NVDA）及 AMD，從記錄在批次的截止日往前回補半年。首版以官方公告驗收，媒體報導留待後續批次。
- 股票識別採 `(market, symbol)`。台股使用 `Asia/Taipei` 與加權股價指數 `TAIEX`，美股使用 `America/New_York` 與 SPY，顯示「SPY（S&P 500 ETF）」。
- 以已選新聞版本的公開時間為準。舊版本沿用發布時間，修訂版本使用修訂公開時間。只有日期時，沿用來源時區當日日終並標示精度。歷史截止日採現有台北日曆規則，新聞和行情共用同一絕對時間上限。
- 基準是公開時間當下或之前最近的正式收盤。第 1、5 個觀察點嚴格在公開時間之後。同期市場基準與個股對照同一組交易日。收益率為 `close / base_close - 1`，API 回傳比例，前端以百分比呈現。
- 僅使用已匯入的新聞及歷史日行情。行情缺漏、公司行動調整不足或觀察期未完成時提供明確狀態。數值由程式計算，文字使用「消息公布後」。
- 舊新聞 JSONL、既有 SQLite 與 `POST /news/ask` 照常運作。註解與提交訊息用中文。

## Review Focus

- 修訂在收盤後才公開時，以修訂時間計算觀察期，並保留原始發布時間供核對。任務 4。
- 交易日有排定收盤但個股缺價時，保留原日期與缺價狀態。任務 3。
- 公司行動資料涵蓋不足時，區分已調整價格與無法確認可比性的原始價格。任務 3。
- 批次重送與更正時，新舊批次的收盤價與調整口徑不得混用。任務 2。
- 切換候選、改日期或重查時，較晚抵達的舊請求不覆蓋新結果。任務 5。

## 檔案分工與執行順序

| 任務 | 主要檔案 | 可獨立驗收的成果 |
| --- | --- | --- |
| 1 | `news_rag/models.py`、`news_rag/import_news.py` | 新聞帶股票關聯，舊語料與回補可安全重跑 |
| 2 | `news_rag/market_data.py`、`news_rag/import_market.py` | 正式交易日與行情可離線匯入、核對、重送 |
| 3 | `news_rag/price_reaction.py` | 以固定時刻、價量測試資料驗證報酬與缺漏原因 |
| 4 | `news_rag/retrieval.py`、`news_rag/stock_news.py`、`api/routers/stock_news.py`、`api/main.py` | API 搜尋或確認候選並回傳反應與來源 |
| 5 | `frontend/src/components/StockNewsReaction.tsx`、`frontend/src/api.ts`、`frontend/src/App.tsx` | 可從現有介面完成搜尋、選擇與查閱 |
| 6 | `README.md`、`docs/design-notes.md`、`data/news/stock-filings.jsonl` | 可重跑的首批官方資料與台美股端對端驗收 |

任務 1 與 2 可各自完成。任務 3 依賴 2，任務 4 依賴 1–3，任務 5 依賴 4。來源與帳戶覆蓋檢查可提早做，任務 6 的正式驗收依賴全部前置任務。

### 任務 1：新聞版本的股票關聯

**檔案**　修改 `news_rag/models.py`、`news_rag/import_news.py`。測試放在 `tests/test_news_import.py`。

**介面**　`Market = Literal["TW", "US"]`。`StockRef(market: Market, symbol: str)` 為可排序、去重的值。新增 `NewsRecord.stocks: list[StockRef]`，預設空清單。沿用 `import_jsonl(store: NewsStore, path: Path) -> ImportResult`。

- [ ] 寫 `test_import_stock_refs_deduplicates_and_preserves_legacy_records` 和 `test_stock_ref_backfill_preserves_body_and_rejects_conflicting_refs`。斷言舊檔載入為 `[]`；`us` 為無效市場；`nvda` 正規化成 `NVDA`；重複股票只留一筆；`TW:2330` 與 `US:TSM` 均保留。同 ID 從空關聯回補與從無正文回補可在任意順序執行，舊批次重送後兩者皆在。既有非空關聯改成另一清單時回報衝突並整批回滾。
- [ ] 執行 `python -m pytest tests/test_news_import.py -q`，確認新增測試因股票欄位或回補語意尚未支援而失敗。
- [ ] 以新聞 JSON 保存股票關聯，沿用 `_update_existing` 交易。基礎欄位維持原比較方式；正文和股票關聯各自做只補空值的合併，再寫回合併記錄。選股搜尋的資料集合留給任務 4。
- [ ] 執行同一命令並確認通過，提交「記錄新聞版本的台美股關聯」。

### 任務 2：行情與交易日批次

**檔案**　新增 `news_rag/market_data.py`、`news_rag/import_market.py`、`tests/test_market_import.py`。修改 `news_rag/store.py`，加入行情 schema。

**介面**　`MarketBatch` 包含市場、批次 ID、匯入截止日期、資料源、每一股票及基準的價格口徑與公司行動核對涵蓋、正式收盤日程、日收盤價及經核對的公司行動。`SessionClose(trading_day: date, close_at: datetime)` 的時間統一為 UTC。`DailyClose(symbol: str, trading_day: date, price: Decimal, source_url: str)` 可記錄價格精度並回查。`MarketSnapshot` 含依時間排序的 sessions、上述行情與行情涵蓋資訊，包含交易所當地日曆的連續日程涵蓋起訖日及行情截止日。`read_market_snapshot(db: sqlite3.Connection, market: Market) -> MarketSnapshot | None` 讀當前已發布批次。`import_market_batch(store: NewsStore, path: Path) -> Literal["inserted", "unchanged"]` 由 `python -m news_rag.import_market --db DB --batch FILE` 呼叫。

- [ ] 寫 `test_market_batch_retry_and_atomic_replacement`、`test_market_batch_rejects_invalid_or_conflicting_records`。斷言相同批次重送為 `unchanged`，同 ID 不同內容拒絕，日期較舊的批次不得覆蓋當前市場，較新批次只切換該市場；相同截止日的更正批次須在 manifest 明示取代哪個批次。壞資料列使原快照及其價格口徑皆維持可查。拒絕重複的同代號同日、無時區行情時鐘、非正或非有限價格、落在非交易日的價格；允許排定的收盤日缺少某檔價格。
- [ ] 執行 `python -m pytest tests/test_market_import.py -q`，確認新批次介面尚不存在。
- [ ] 實作上述型別與批次匯入。行情快照按市場獨立發布，每次提供該市場的完整涵蓋區間。使用市場、批次 ID、代號、交易日做唯一鍵；資料及現行指標同交易更新。保留行情來源、正式日程來源、價格口徑、公司行動核對區間與批次輸入格式的版本。交易日程可延伸到行情截止日之後，供未滿觀察期使用。
- [ ] 執行同一命令並確認通過，提交「以可重送批次發布交易日與日行情」。

### 任務 3：股價反應計算

**檔案**　新增 `news_rag/price_reaction.py`、`tests/test_price_reaction.py`。

**介面**　`calculate_reaction(snapshot: MarketSnapshot, stock: StockRef, *, public_at: datetime, upper: datetime) -> PriceReaction`。`PriceReaction` 提供 `stock`、`benchmark`、`base_day: date | None` 與 1、5 日的 `windows: list[ReactionWindow]`。`ReactionWindow` 含 `sessions: Literal[1, 5]`、`trading_day: date | None`、`stock` 與 `benchmark` 兩份 `ReturnLeg`。`ReturnLeg(status, base_price, close_price, return_ratio, base_source_url, close_source_url)` 狀態為 `available`、`pending`、`missing_calendar`、`missing_close` 或 `unverified_adjustment`，不可算的數值以 null 回傳。

- [ ] 寫 `test_regular_close_windows`，以明列的 UTC 時刻參數化盤前、盤中、盤後、剛好收盤、休市、跨夏令時間和提早收盤，斷言基準日與第 1、5 日。用基準價 100、首日 95、第五日 105 驗證 `-0.05` 與 `0.05`，同期基準取同日期。寫 `test_missing_bar_does_not_shift_window`、`test_incomplete_window_hides_observation_prices` 和 `test_corporate_actions_require_comparable_prices`。斷言停牌缺價只影響對應 leg，截止日之後的價不出現，跨公司行動或超出核對區間的原始價格得出 `unverified_adjustment`，有相容調整時可算，行事曆缺口回報 `missing_calendar`。觀察期已過但缺價顯示 `missing_close`。
- [ ] 執行 `python -m pytest tests/test_price_reaction.py -q`，確認計算介面尚不存在。
- [ ] 實作計算函式。用正式市場日程決定觀察日，查找同日股價與市場基準各自的端點；`upper` 是排除上界。若區間內公司行動可能破壞端點可比性，僅在行情批次證明調整政策涵蓋該行動時提供報酬。市場基準與個股各自驗證。在以收盤計算的歷史區間內使用足夠的日程涵蓋，待完成與缺資料分別呈現。
- [ ] 執行同一命令並確認通過，提交「按正式收盤計算消息公布後報酬」。

### 任務 4：新聞搜尋、候選確認與反應 API

**檔案**　新增 `news_rag/stock_news.py`、`api/routers/stock_news.py`、`tests/test_stock_news_api.py`。修改 `news_rag/retrieval.py`、`api/main.py`。

**介面**　`visibility_upper(as_of: date | None, now: datetime) -> datetime` 抽出既有台北截止日和目前時間的排除上界，既有 baseline 評測照常忽略 `as_of`。由 `stock_news.py` 提供 `search_stock_news(store: NewsStore, query: str, *, upper: datetime) -> list[StockNewsCandidate]` 與 `read_stock_news_reaction(store: NewsStore, news_id: str, stock: StockRef, *, upper: datetime) -> StockNewsDetail | None`。`StockNewsCandidate` 提供新聞版本 ID、標題、股票、來源網址、原始發布時間。`StockNewsDetail` 另含 `public_at`、`precision: Literal["datetime", "date"]`、可供引用的段落或摘要、`reaction: PriceReaction | None`。

**HTTP**　`POST /stock-news/search` 收 `{query, as_of?}`，回 `{candidates, detail}`，只有單一新聞版本及單一股票時帶回 detail。多候選時 detail 為 null。`POST /stock-news/reaction` 收 `{news_id, stock: {market, symbol}, as_of?}`，回 `StockNewsDetail`。不存在、截止日不可見或不屬於該新聞的配對回 404。合法事件缺整市場快照時仍回來源，reaction 為 null。

- [ ] 寫 `test_stock_news_matches_title_company_and_symbol`、`test_stock_news_requires_selection_for_multiple_matches`、`test_stock_news_revision_and_cutoff_share_visibility`、`test_stock_news_date_precision_and_missing_snapshot`。斷言標題、公司別名及代號皆可查；代號以完整字元邊界比對，例如 `2330` 不命中 `23301`；同公司多篇或同新聞多股時沒有自動詳情。指定修訂版時用修訂公開時間決定基準，並保留原始日期；修訂版在較早截止日不可查，舊版到期仍可查且無未完成行情。只有日期時，使用來源時區日終。未關聯的舊新聞仍可走 `/news/ask`，未提供市場快照不阻斷新聞查閱。
- [ ] 執行 `python -m pytest tests/test_stock_news_api.py tests/test_news_api.py -q`，確認新增端點的測試失敗。
- [ ] 實作兩端點。沿用同網址可見版本選取和全文排序；在排名前縮小到有股票關聯的可見新聞，完整代號用結構化配對，公司名稱走既有標題與別名比對。以最佳文章排序後展開股票候選。重用正文分段及引用方式；有命中正文時顯示原文，否則使用摘要。詳細結果在同一次 DB 讀取快照中再次確認版本、股票與行情。單一候選自動詳情也使用已計算的同一上界。
- [ ] 執行同一命令並確認通過，提交「提供已收錄新聞的股票反應查詢」。

### 任務 5：前端搜尋與結果呈現

**檔案**　新增 `frontend/src/components/StockNewsReaction.tsx`。修改 `frontend/src/App.tsx`、`frontend/src/api.ts`、`frontend/src/index.css`。

**介面**　新增 `searchStockNews(input: StockNewsSearchRequest, signal?: AbortSignal): Promise<StockNewsSearchResponse>`、`readStockNewsReaction(input: StockNewsReactionRequest, signal?: AbortSignal): Promise<StockNewsDetail>`。型別及 null 語意跟任務 4 API 一致。

- [ ] 先以任務 4 的測試資料寫瀏覽器驗收步驟。既有新聞問答可正常送出；新入口支援搜尋與可選截止日；單一候選直接顯示；多候選可用鍵盤選擇。同一結果顯示台或美股代號、來源連結、公告時間與精度、基準日、兩個觀察日、股價及市場基準百分比。檢查 0% 可顯示，缺資料不會渲染成 0%，兩個等待中的請求以最後的使用者操作為準。
- [ ] 在本機以尚未新增入口的頁面驗證新流程缺席。
- [ ] 在現有 App 提供「股價反應」入口。使用現有 fetch 與 AbortSignal 模式，切換查詢和候選時取消舊請求並忽略過期結果。結果以「消息公布後」表述，顯示期別與缺漏原因，兩欄行情來源皆可查閱。
- [ ] 執行 `npm run lint`、`npm run build` 並重跑瀏覽器驗收。記錄實際使用的本機 fixture 與結果，提交「在新聞介面顯示台美股價反應」。

### 任務 6：首批資料與真實來源驗收

**檔案**　新增可版本控管的 `data/news/stock-filings.jsonl`。修改 `README.md`、`docs/design-notes.md` 記錄批次格式、來源、涵蓋與重跑結果。個別資料源的轉換留在匯入端，重複執行需要的轉換若未由來源匯出完成，集中在 `news_rag/import_market.py` 的批次準備流程。行情原檔依來源權限在本機保存。

- [ ] 核對台股官方公告、日收盤、加權指數及市場休市資料。核對美股 EDGAR 公開時間、NVDA 和 AMD 的日收盤、SPY 基準與正式日程。先用一小段歷史區間確認 Alpaca SIP 能取得所需資料及公司行動調整口徑；若使用權或涵蓋不足，選用可核對的替代歷史資料源並記錄股價與 SPY 一致的來源。來源核對失敗要在驗收結果反映。
- [ ] 準備截止日明列的半年批次，逐筆保存公告來源、發布精度與對應股票，有正文時保存原文供分段。用日程覆蓋整段價格資料並在兩端保留足以查基準日與第五個收盤的日期；行情截止前尚未完成的觀察期照常顯示等待。既有 NVIDIA 示範資料先核查公告原件與發布時刻，核對完成後才加入可計算的股票關聯。
- [ ] 各挑一個已核實的台股和美股歷史事件，從原公告與行情來源獨立算出基準日、兩個觀察日及報酬，記錄日期和來源。使用空的驗收 SQLite，確認匯入前查不到；執行 `python -m news_rag.import_news --db DB data/news/stock-filings.jsonl` 及兩市場的 `python -m news_rag.import_market --db DB --batch FILE`，依 README 既有正文向量流程重建索引。重送三個批次後核對新聞版本數、行情鍵與批次指標相同。
- [ ] 用前端和 API 分別對照兩個事件的手算結果，並核查歷史截止日前後的差異。記錄每個市場實際的新聞數、行情區間、缺漏及未完成情形。交付結論以實測資料為準。
- [ ] 執行 `python -m pytest -q`、`python -m ruff check .`，在 `frontend/` 執行 `npm run lint`、`npm run build`，確認檢查通過並提交「驗收台美股新聞與歷史行情首批資料」。

交易日參考：[證交所市場開休市日期](https://www.twse.com.tw/zh/trading/holiday.html) · [Alpaca 美股市場日程](https://docs.alpaca.markets/us/reference/legacycalendar)
