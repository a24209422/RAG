# AI 新聞擴量與台美股訊號實作計畫

> **實作者**　依 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐項執行。核取方塊對應可驗證的交付。

**目標**　將現有新聞問答擴至可回放的台美股 AI 新聞語料，讓使用者查到單一事件的股價反應、可引用的歷史類例，以及經回測驗證後才可提供的股價方向預測。

**架構**　沿用 Python、FastAPI、SQLite、React 及本機 E5-small。下載及整理離線執行，固定新聞與行情快照才供問答和評測讀取。股票報酬由行情程式計算，預測由獨立的離線回測產物提供，回答負責引用可追查的證據。

**規格**　本文件的產品與資料規格延伸[台美股新聞與股價反應問答](2026-11-28-stock-reaction-in-news-qa.md)。單一公告的報酬、交易時間和市場基準沿用[股價反應設計](../specs/2026-11-28-stock-news-price-reaction-design.md)。

## 產品與資料規格

| 問法 | 首次可交付的結果 |
| --- | --- |
| 黃仁勳離任後，NVDA 股價怎麼走？ | 沿用現有問答，引用公告、個股與市場基準的第 1、5 個正式收盤。 |
| AI 模型降價後，台股伺服器供應商過去通常怎麼走？ | 依產業角色找出有事前證據的標的，列出相似事件、各市場累計報酬、樣本數、上漲比例和中位數，並附典型案例來源。 |
| 新的 AI 晶片出口限制消息出來後，接下來五天可能怎麼走？ | 有合格模型及樣本覆蓋時，顯示在明確起算點後五個交易日跑贏市場基準的機率、資料日期與評測摘要。若仍在驗證或資料不足，呈現相關公告和歷史案例。 |

### 來源與容量

- **正式語料目標**　台股、美股各 50 檔，回補 3 年。以大型 AI 與供應鏈公司為主，納入其他產業的對照公司。先確認每檔的交易所、公司識別碼、代號生效期間、上市與下市日期，並保存納入依據。若只能取得目前名單和歷史行情，該快照明示存活者偏差，結果以此樣本為限。
- **驗收批次**　先抓 10 檔台股、10 檔美股各 6 個月，驗證公告正文、代號對應、同事件去重及行情涵蓋後，再擴到正式規模。固定回補範例採 2023-11-28 至 2026-11-27，換批次時在清單指定日期。5,000–15,000 份去重文件與約 75,000 筆個股日行情是容量估算，交付記錄實際文件、事件、正文片段、可計算行情和缺漏件數。太新的事件按觀察期標示待完成，等新行情批次抵達再補標籤。
- **上市公司公告**　台股先收公開資訊觀測站重大訊息、月營收、財報與法說，並對照上市櫃行情。美股先收 SEC 8-K 及附件、10-Q／10-K 中的營運與展望段落。SEC 批次資料供發現申報與核對 metadata，正文再依原始 accession 和文件路徑取得。 [公開資訊觀測站](https://mops.twse.com.tw/) · [TWSE OpenAPI](https://openapi.twse.com.tw/) · [櫃買中心 OpenAPI](https://www.tpex.org.tw/openapi/) · [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
- **AI 產業新聞**　優先抓模型發布與定價、算力採購、出口管制三類。第一批來源為 OpenAI、Anthropic、NVIDIA 新聞室及美國 BIS。再加雲端與半導體公司公告、可合法使用的中英文媒體報導，以及有直接商業關聯的研究發布。媒體的正文、摘要與連結依實際授權範圍入庫，來源連線不可用時記錄缺口。 [OpenAI 新聞室](https://openai.com/news/) · [Anthropic 新聞室](https://www.anthropic.com/news) · [NVIDIA 新聞室](https://nvidianews.nvidia.com/) · [美國 BIS](https://www.bis.gov/)
- **行情資料**　同期間取得兩個市場、每檔股票及市場基準的日收盤、交易日程、停牌與公司行動。台股觀察加權指數，美股觀察 SPY。美股來源需核對歷史涵蓋、價格調整口徑和公司用途的資料權限。保留足夠的樣本前行情用於報酬基準與動能特徵，缺價有原因才計入覆蓋報表。

### 快照、事件關聯與時間規則

- 文件版本保存原始網址、來源文件鍵、語言、原始時區、來源公開時間、入庫時間、可引用範圍及內容雜湊。保守解讀只有日期的資料。`available_at` 代表該版本或關聯能被證明在當時取得的最早時間，與下載時間分開。欠缺可證明的事前版本可留在新聞查詢，排除於預測訓練與評測。即時批次的可用時間至少是系統實際收到可用資料的時間。
- 一件事可有公告、翻譯、轉載或澄清。文件版本保留各自的來源，事件以穩定 `event_id` 合併，保留各版本自己的可用時間。相似事件和回測以 `event_id` 與證券識別碼計樣本，跨公司統計附獨立事件數，避免一次公告被多篇文章或多檔股票放大。
- AI 新聞可由無上市代號的發布者發出。股票關聯分明確涉及、供應／客戶、競爭、題材相關，保存對應證據、兩市場的 `StockRef`、有效期間及確認程度。行情可以呈現有來源的直接關聯及已核對的產業關聯。題材或待核對關聯只能當候選，預測特徵採當時已核對的關聯。現有公告的 `NewsRecord.stocks` 繼續作為直接關聯入口。公司別名、舊代號和同名公司用事件當時有效的證券識別資料核對。
- **歷史反應**依各市場自己的交易日曆，從消息公開當下或之前最近的正式收盤算到公告後第 1、5 個正式收盤。**預測標籤**另外定義。首版的決策時間為新聞與關聯都已可用的時間，起算價取嚴格晚於決策時間的第一個正式收盤，再比較起算之後第 1、5 個正式收盤的個股及基準報酬。分類目標是個股報酬減同期基準報酬是否大於零。預測口徑把消息到第一個收盤的變化留在歷史反應裡。停牌、停市、提前收盤、公司行動或缺價沿用明確狀態，保留固定的觀察日期。
- 同一則美股盤後公告，臺灣和美國的起算日依 UTC 時間與各市場日曆獨立對齊。所有回測特徵（包括 5／20 日報酬、波動、歷史類例、來源和關聯資料）都要在決策時間內可見。結果不足的理由要可追查。回測輸出的是股價方向和超額報酬的統計評估，交易策略、成交成本及滑價屬後續範圍。

## 實作順序

### 1. 取得可重跑的新聞與股票快照

**檔案**　新增 `news_rag/prepare_research_news.py`、`news_rag/research_corpus.py`、`data/news/ai-research-universe.json`、`tests/test_research_corpus.py`。調整 `news_rag/store.py` 的快照與證據資料表，沿用 `news_rag/import_news.py` 的版本檢查及交易。

**介面**　`prepare_research_news(config: ResearchCorpusConfig, *, output: Path) -> CorpusManifest` 產生 `news.jsonl`、`event-links.jsonl`、來源覆蓋報告及內容雜湊。`import_research_news(store: NewsStore, manifest: Path) -> CorpusImportResult` 驗證並發布可供重跑的 snapshot ID。`CorpusManifest` 對應 `start`、`end`、標的清單版本、逐來源游標、檔案雜湊與可用時間政策。`EventStockLink` 包含 `event_id`、`news_id`、`StockRef`、`relation`、`verified_at`、`evidence_url` 與可選引文。

- [ ] 先寫測試驗證相同快照重跑不重複，修訂和同事件的二次報導可回查，比來源更新更早的查詢無法讀到新版或後來才取得的關聯。加上別名碰撞、退市、缺失公開時間、授權只允許連結，以及抓取中斷後從游標重試的測試。
- [ ] 執行 `python -m pytest -q tests/test_research_corpus.py tests/test_news_import.py`，確認新增的入庫與版本用例失敗。
- [ ] 建來源轉接、退避重試及格式驗證。下載物放快取，整理後先驗證清單與檔案雜湊，再交易發布。跑 20 檔驗收批次，人工核對每市場和每類 AI 事件各至少一筆公開時間、原文、版本及股票關聯，再回補正式規模。
- [ ] 重跑測試並記錄來源各自的成功、跳過和失敗件數，以及事件去重比例。用中文提交可重跑的收錄工具。

### 2. 擴大行情回補並建事件樣本

**檔案**　調整 `news_rag/prepare_market.py` 的日期與標的參數，沿用 `news_rag/market_data.py`、`news_rag/import_market.py` 和 `news_rag/price_reaction.py`。新增 `news_rag/event_samples.py`、`tests/test_event_samples.py`。

**介面**　`build_event_samples(store: NewsStore, *, corpus_id: str, market_batch_ids: dict[str, str]) -> list[EventSample]` 從指定批次產生一筆事件與證券對應資料。欄位包含 `decision_at`、`history_windows`、`forecast_entry_session`、`forecast_windows`、`label_available_at` 和每個欄位的資料來源或缺失狀態。批次查詢依 `market` 與 `batch_id` 讀取，保留現有「目前批次」預設供舊介面使用。

- [ ] 新增固定行情測試，涵蓋美東週五盤後公告且其中一地週一休市、等於收盤時間、提早收盤、跨年、拆股與除息、停牌、以及新聞在快照末尾時的待觀察狀態。若公告前收盤 100，之後前兩個收盤為 110、108，同期基準維持不變，斷言歷史第 1 日是 +10%，預測第 1 日相對報酬約為 −1.82%，分類為未跑贏基準。
- [ ] 執行 `python -m pytest -q tests/test_event_samples.py tests/test_market_import.py tests/test_price_reaction.py`，確認新樣本的時點與缺失狀態尚未實作。
- [ ] 在原有快照格式下擴充兩市場行情來源與覆蓋檢查。先讓日程與公司行動可重跑，再把分市場的行情和事件串接。對於缺少任何可比收盤價的樣本，記錄缺失或待觀察狀態。驗證批次重送與舊 CLI 啟動方式。
- [ ] 重跑測試，跨市場實測各至少一案並核對價格來源。記錄可生成第 1、5 日標籤的事件數，提交行情與樣本流程。

### 3. 在新聞問答提供跨市場歷史類例

**檔案**　新增 `news_rag/ai_event_analogs.py`、`tests/test_ai_event_analogs.py`。調整 `api/routers/news.py`、`news_rag/answer.py`、`frontend/src/api.ts` 及 `frontend/src/components/NewsAsk.tsx`，沿用現有行情表。

**介面**　`find_event_analogs(store: NewsStore, query: AnalogQuery, *, upper: datetime, limit: int = 20) -> AnalogReport`。`AnalogQuery` 保存事件類型、標的或市場、產業角色及可選的錨定事件。`AnalogReport` 回傳分市場和觀察期的獨立事件數、完成／待完成數、個股上漲比例、相對市場基準報酬的中位數與四分位距，以及可追查的新聞和行情來源。`NewsAnswer.analog_context` 為可選欄位，`stock_context` 原契約照常。

- [ ] 先測「AI 模型降價後台股供應鏈通常怎麼走」能依來源找出真實公司關聯。一事件兩篇報導只計一次。特定新事件的歷史類例必須先於該事件，且類例觀察期在那時已結束。缺少證據或獨立事件過少時，顯示樣本與狀態，保留來源。
- [ ] 執行 `python -m pytest -q tests/test_ai_event_analogs.py tests/test_news_api.py tests/test_stock_news_api.py`，確認新入口和時間資格用例先失敗。
- [ ] 用現有全文與 E5-small 正文索引找候選，結合事件類型、已確認的產業角色及市場過濾後，按事件去重並統計報酬。一般新聞題、查單一公告、問歷史類例和問未來推測各走相應的分支。對未達回測條件的推測題，顯示歷史類例及預測資料狀態。
- [ ] 重跑測試。在瀏覽器驗證一題跨市場類例、一題多股票、一題樣本不足和現有 NVIDIA 公告的單事件流程。執行 `npm run lint`、`npm run build`，提交問答整合。

### 4. 驗證新聞是否增加預測力

**檔案**　新增 `news_rag/backtest_ai_events.py`、`news_rag/event_forecast.py`、`tests/test_event_backtest.py`。公開結果通過回測後，再使用 `news_rag/answer.py` 和 `NewsAsk.tsx` 中的可選預測區塊。

**介面**　`run_backtest(samples: Sequence[EventSample], config: BacktestConfig) -> BacktestReport`，固定輸出快照雜湊、日期切分、可用樣本與排除原因、各市場與週期的基準分數、模型分數和可用性判定。`ForecastResult` 回傳 `market`、`symbol`、`decision_at`、起算／觀察日、`probability_outperform`、適用的回測樣本數與模型版本。未達條件時回傳原因，機率留空。

- [ ] 先用合成資料測試未成熟標籤、重複事件跨切分、後來才確認的供應關係、事件窗重疊及只在未來出現的欄位。用帶有明確未來資料的測試證明回測會排除該欄位或拒絕執行，並核對無有效樣本時的報告。
- [ ] 執行 `python -m pytest -q tests/test_event_backtest.py`，確認新回測用例先失敗。
- [ ] 以三年資料先按時間切成 18 個月訓練、6 個月驗證、12 個月測試，測試期做逐月向前評估。會跨入下一段的標籤窗口要剔除，同一事件的版本與多股票樣本歸在同一組。標準化、缺值填補、模型參數及機率校準只用當時允許的訓練或驗證資料。歷史回放的文字特徵用可追溯的標註或字典；如比較 embedding 特徵，分開記錄訓練時點涵蓋與可能的事後知識，不用生成模型事後填補關聯或答案。
- [ ] 同一批樣本比較歷史基準頻率、只用既有價格特徵的邏輯迴歸、加入新聞類型、來源、已核對關聯與歷史類例統計的邏輯迴歸。報告各市場各週期的 Brier 分數、方向表現、機率校準、覆蓋率及每月差異。展示門檻採同一時間外樣本上「價格基準 Brier 分數減新聞模型 Brier 分數」的 95% 區間下界大於零，按月份區塊重抽樣，保留同一事件的多檔樣本在同一區塊。首版建議各市場與週期至少有 100 個獨立事件才顯示方向機率，結果一併揭露樣本量與誤差。
- [ ] 重跑測試並產出固定快照的完整回測報告。如果只有部分市場或週期有增益，僅該區段提供機率。若結果無法支持讓使用者看到預測，交付原因、實測差距及歷史類例功能。提交回測與報告程式。

### 5. 量測企業規模下的品質與速度

**檔案**　擴充 `news_rag/evaluate_stock_qa.py`，新增 `data/news/eval-ai-stock-qa.jsonl`、`news_rag/benchmark_research.py`、`tests/test_research_benchmark.py`。如效能測試顯示需要，才在 `news_rag/retrieval.py`、`news_rag/embeddings.py` 和 `news_rag/store.py` 實作經量測的改動。

**介面**　`python -m news_rag.benchmark_research --db <db> --snapshot <id> --passages 100000 1000000` 回報資料輪廓、查詢併發、P50／P95、尖峰記憶體、索引大小、初次建索引時間、每日增量發布用時和錯誤率。壓測資料另存；正式資料快照供品質評測及回測。

- [ ] 建立 100–200 道人工標註題，包含跨語言檢索、盤後跨市場、同公司相似公告、確認與傳聞、無關題、只有新聞沒有行情等案例。保留現有 13 道股價問答回歸題。報告 `Recall@5`、可引原文命中率、公司／事件選對率、歷史日期洩漏數及各切分的樣本數。預測分數由前一項回測另行驗證。
- [ ] 測試同一 `snapshot` 產生可重跑的效能報表，並確認壓測資料不會出現在正式檢索、品質評測或回測。跑 `python -m pytest -q tests/test_research_benchmark.py tests/test_news_eval.py tests/test_stock_qa_eval.py`。
- [ ] 在 10 萬、100 萬片段、單併發和 10 併發量測。現行 FTS 每次查詢組臨時索引，向量路徑會讀取 JSON 向量並逐一計分，先留基準數字。優先改善整庫掃描、分批編碼與增量發布。若在 10 萬片段仍無法達到暫定的暖查詢 P95 兩秒，記錄瓶頸後再測持久全文索引、向量索引或行情分表，核對歷史結果與來源是否正確。若硬體資源不足以完成壓測，記錄實際量到的上限。
- [ ] 固定語料、題組、切段規則和截止日，先比較全文與 E5-small。若另有可用的 OpenRouter 金鑰及成本額度，再分別測 Qwen 4B／8B。每個模型各自產生文件與查詢向量，保存 provider、模型、維度、輸入格式與延遲，驗證可切回現有 E5-small。比較 embedding 的成績以檢索品質與延遲為準，預測增益由時間外回測衡量。
- [ ] 更新 README 與 `docs/design-notes.md`，記錄實際語料規模、供應鏈覆蓋、缺口、品質、回測與壓測。最後執行 `python -m pytest -q`、`python -m ruff check .`、前端 `npm run lint` 與 `npm run build`、`git diff --check`。以中文提交。

## 驗收重點

- 可用固定清單重跑兩市場的新聞及行情匯入。文件、事件、可計算樣本與缺漏均可追查，至少完成 20 檔的驗收批次，並交付正式規模實際覆蓋或缺口原因。
- 同一題能從 AI 新聞追到有來源的股票關聯，在各市場使用正確的交易日程。原本的「新聞問答」和「股價反應」通過原有測試。缺行情、題材關聯及低樣本各有明確狀態。
- 可重新產生相似事件與時間外回測報告。任何回測切分都沒有日期外新聞、關聯或行情特徵。預測資料不足和預測通過驗證兩種情況都有可測試的回覆。
- 公司規模是可衡量的資料與負載目標。交付應分別列出實際真實文件數、索引片段數、行情筆數、測試時間及硬體環境。
