# 台美股新聞與股價反應問答實作計畫

> 實作者使用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐項執行。核取方塊對應可驗證的交付步驟。

**目標**　使用者在「新聞問答」用一句自然語言提問，同一則回答就能引用已收錄新聞，並說明公告後的個股與同期市場走勢。

**架構**　沿用 `POST /news/ask`、現有全文與正文向量檢索，以及 SQLite 歷史行情。後端用命中新聞的版本 ID、已標註的市場與股票代號、公開時間查行情，產生帶來源的結構化結果。前端在同一則回答顯示原文依據、漲跌幅和適用的資料狀態。

**技術**　Python、FastAPI、Pydantic、SQLite、React、TypeScript、pytest、本機 `multilingual-e5-small`。

**規格**　本計畫的「回答規格」定義整合行為。價格口徑和交易日規則沿用[從已收錄新聞查台美股價反應](../specs/2026-11-28-stock-news-price-reaction-design.md)。實際資料來源與樣本數字見[設計說明](../../design-notes.md#股價反應)。

## 回答規格

- **首版入口。** 在原有問答輸入「黃仁勳離職的新聞對 NVIDIA 股價有什麼影響？」或「台積電公布 2026 年第二季財報後股價怎麼走？」，直接取得新聞證據與事件後走勢。支援已收錄的台美股，沿用主題與截至日期設定。
- **新聞檢索。** 先辨識問題在問事件後的股價或報酬，再用該問題的事件文字跑既有全文與正文混合檢索。股價問答先限定有股票標註的可見新聞再排名，避免一般新聞占滿前五筆，或讓同事件的無標註版本搶先被保留。語意相似度用於排序，選定事件還需要可核對的日期、事件名稱或類型等線索，並與問題明示的公司或代號一致。人名和公司別名可從已收錄的標題或別名比對。只有單一可佐證的事件與股票時直接回答。仍有多個合理選項時，在同一則回覆呈現候選。選擇後用原問題與原篩選條件繼續。
- **行情與引用。** 用選定新聞版本的公開時間計算公告後第 1、5 個正式收盤相對於基準收盤的變化，同列同期加權股價指數或 SPY。沿用行情模組的時區、提前收盤、休市、時間精度及價格調整口徑。回答包含新聞原文或摘要、新聞連結、股票代號、基準日、觀察日期、個股和市場基準漲跌幅，以及收盤價來源。使用「公告後」描述觀察到的變化，單憑事件與行情的時間關係無法判定因果或預測未來。
- **資料不足。** 無法對上事件時請使用者補事件或日期。新聞已找到但行情缺少時，仍回傳新聞和來源。尚未走完的觀察期、缺價及待核對的公司行動各自顯示狀態。歷史截止日同時約束新聞和行情，整次請求共用同一個查詢時間。
- **設計取捨。** 以既有 `/news/ask` 在伺服器整合兩種資料，讓一般問答入口、歷史查詢及不啟用生成模型時都能拿到完整結果。由前端另開股價頁會多一次操作。由生成模型自行決定股票並撰寫報酬，則需要另外驗證選股、時間與數字。首版沿用本機 E5 和全文備援，Qwen 4B、8B 可用同一題組做後續比較。

### 驗收範例

| 問題 | 應有結果 |
| --- | --- |
| 黃仁勳離職後，NVIDIA 股價怎麼走？ | 引用離任 8-K。依目前行情快照，第 1、5 個交易日 NVDA 分別為 −4.34%、−13.11%，同期 SPY 為 −0.35%、−3.90%。 |
| 台積電公布 2026 年第二季財報後股價怎麼走？ | 引用財報公告。2330 分別為 −7.29%、−2.63%，同期加權指數為 −6.47%、−1.70%。 |
| 截至 2026-11-24，黃仁勳復職後 NVDA 怎麼走？ | 第 1 個正式收盤可顯示數據，第 5 個仍待觀察。 |
| 台積電財報公布後股價怎麼走？ | 若第二季及第三季公告均符合，讓使用者在問答內選擇。 |
| 黃仁勳何時離任、何時復職？ | 走一般新聞問答，回傳時間軸與來源。 |

## 介面與檔案

| 檔案 | 責任 |
| --- | --- |
| `news_rag/retrieval.py` | 增加可選的 `stock_only: bool = False`，在既有排名流程前套用。 |
| `news_rag/stock_news.py`、`news_rag/price_reaction.py` | 用既有 `read_stock_news_reaction(store, news_id, stock, *, upper)` 讀取可見版本與行情並計算。 |
| `news_rag/stock_answer.py` | 新增股價問答意圖判斷、候選確認與回覆組合。 |
| `api/routers/news.py`、`news_rag/answer.py` | 在既有請求加入可選的 `stock_selection`，回覆加入可選的 `stock_context`。 |
| `frontend/src/api.ts`、`frontend/src/components/NewsAsk.tsx`、`frontend/src/components/StockNewsReaction.tsx` | 定義前端資料契約，在原問答顯示結果與候選，抽出共用行情表。 |
| `tests/test_stock_answer.py`、`tests/test_news_api.py`、`tests/test_news_retrieval.py` | 驗證選擇、截止日、資料狀態以及一般問答回歸。 |
| `data/news/eval-stock-qa.jsonl`、`news_rag/evaluate_stock_qa.py`、`tests/test_stock_qa_eval.py` | 標註 stock QA 題組、計算檢索及整體問答指標。 |

### 資料契約

- `StockSelection` 沿用 `news_id: str` 與 `stock: StockRef`，如有共用調整放在 `news_rag/stock_news.py`。候選送回 `/news/ask` 時也要帶原 `question`、`topic`、`as_of`，後端重新檢索和驗證候選。
- `StockAnswerContext` 欄位為 `status: Literal["resolved", "ambiguous", "insufficient"]`、`candidates: list[StockNewsCandidate]`、`detail: StockNewsDetail | None`。`resolved` 有 `detail`，行情未匯入時沿用 `detail.reaction = None`。`ambiguous` 附可選候選，`insufficient` 提供補事件或日期的提示。三種狀態與 `NewsAnswer.status` 分別描述事件選擇和新聞證據。
- `NewsAnswer.stock_context: StockAnswerContext | None = None`。一般問答回覆沿用現有欄位和生成模式。股價問答由固定模板與結構化資料產生，使用已選定版本的命中原文，無命中片段時採同版本已有的證據或摘要，並明示引用類型。若新聞版本在查詢過程被更新，價格讀取重新檢查原版本是否仍可見，確認失敗時回傳待重試的資料不足結果。

## 實作順序

### 1. 辨識股價問題並檢索事件

- [x] 在 `tests/test_stock_answer.py` 寫下股價自然語言、單純新聞時間軸、只有股票名的模糊查詢、陌生公司或事件、盤前與盤後無關詞的判定案例。用離任與復職兩筆同時可見的 NVDA 新聞，確認「離職」選離任，案例要涵蓋「離職、離任、辭職」及「復職、回任」兩組。台股案例涵蓋第二季與第三季財報。
- [x] 在 `tests/test_news_retrieval.py` 新增有股票標註的公告與無標註轉載同時出現的案例，驗證 `stock_only=True` 仍保留正確公告，舊呼叫沿用既有結果。
- [x] 執行 `python -m pytest -q tests/test_stock_answer.py tests/test_news_retrieval.py`，確認新案例先失敗。實作 `is_stock_reaction_question(question: str) -> bool` 和 `rank_stock_events(store: NewsStore, question: str, *, topic: Topic | None, as_of: date | None, provider: EmbeddingProvider | None, now: datetime) -> RetrievalResult`。後者共用 `retrieve`，取前五篇含股票標註的新聞及命中片段。選事件時，先把等義事件詞正規化，再核對問題明示的事件、季度、年月及公司線索。泛指多個事件的查詢保留歧義。向量召回的巧合命中沒有相符線索時，以資料不足處理。
- [x] 重跑上述測試，確認全文備援和混合路徑都能找出有足夠線索的樣本。

### 2. 在 `/news/ask` 組合新聞、行情與來源

- [x] 在 `tests/test_news_api.py` 加入台股與美股的自然語言問法，使用可重現的行情 fixture 驗證選中版本、數字、各自的行情連結與公告連結。涵蓋無快照、未完成觀察期、缺價、調整未核對、歷史日期排除未來公告及未來行情、跨股票或過期版本的候選提交。模擬無生成模型的設定。
- [x] 執行 `python -m pytest -q tests/test_news_api.py tests/test_price_reaction.py tests/test_stock_news_api.py`，確認新案例先失敗。新增 `build_stock_context(store: NewsStore, question: str, ranked: RetrievalResult, *, upper: datetime, selection: StockSelection | None = None) -> StockAnswerContext`。候選以新聞版本與 `StockRef` 成對確認，再交給既有行情模組。`api/routers/news.py` 每次只取得一次 `now()` 並算 `visibility_upper`，新聞檢索與行情都用這次查詢的截止時間。`NewsAnswer` 接上選定公告的證據及 `stock_context`，有行情的欄位以 `PriceReaction` 為唯一數值來源。
- [x] 重跑上述測試，確認原有 `/stock-news/*` 及一般 `/news/ask` 用例仍通過，離線模式也能回傳完整的行情答案。

### 3. 在問答介面完成同一輪查詢

- [x] 更新 `frontend/src/api.ts` 的請求與回覆型別，在 `NewsAsk.tsx` 加入示範問題和股價結果區塊。把 `StockNewsReaction.tsx` 的交易日表格抽成可重用元件，同時保留日曆日期、狀態與行情來源。股價區塊依 `stock_context` 顯示，包括新聞查不到或行情尚未完成的情況。
- [x] 在候選按鈕上取用該則回答儲存的原始條件，附 `stock_selection` 重送 `/news/ask`。沿用請求取消與歷史紀錄，確認切換查詢時較慢的舊結果不會覆蓋新答案。
- [x] 在 `frontend/` 跑 `npm run lint`、`npm run build`。以瀏覽器從新聞問答輸入驗收題，核對台股、美股、候選選擇、歷史日時、缺資料狀態、一般問答及原行情頁。

### 4. 建立可重跑的召回與端對端評測

- [x] 以現有 16 則公告為起點，在 `data/news/eval-stock-qa.jsonl` 標註每題的 `question`、`as_of`、可接受 `news_id`、對應 `market` 和 `symbol`、原文證據及預期狀態。首版至少 12 題，兩市場各至少 4 題可評召回，另含別名改寫、中問英查、財報歧義、未來公告及無關題。不同題型可重疊。
- [x] 先在 `tests/test_stock_qa_eval.py` 驗證多則標註、空標註和選到錯誤版本的計分，再實作 `python -m news_rag.evaluate_stock_qa --db <路徑> --questions data/news/eval-stock-qa.jsonl`，支援可選的 `--model-dir`。在同一份固定資料快照分別跑關鍵字及本機 E5 混合檢索，記錄各自的題數、新聞 `Recall@5`、可核對原文證據命中率、唯一事件與股票選對率、歧義及資料不足辨識率。無標註新聞的題目獨立計算，另記是否洩漏截止日後的公告或行情。公開實測結果，標明樣本大小和行情批次。後續若評估 OpenRouter Qwen 4B、8B，沿用這份題組與快照，每個模型各用自己的索引和查詢向量。
- [x] 驗收需核對兩個市場代表題的股票、新聞版本、交易日、四個可用報酬數字及來源。歧義、未知事件、過期選擇和截止日案例需全數通過。一般新聞問答的原固定題組做回歸驗證。更新 README 的問法和評測指令，以及 `docs/design-notes.md` 的實測數字。
- [x] 最後執行 `python -m pytest -q`、`python -m ruff check .`、前端 `npm run lint`、`npm run build` 與 `git diff --check`。按可驗證的階段切分提交，使用中文提交訊息。

## 交付紀錄

- 問答與行情整合提交為 `a2fd85a`。候選資格在排名前核對，以免月營收公告擠掉同公司的財報，導致有歧義的問題誤選單一事件。
- 問題文字和快速設定都指定截止日時，採較早日期。原文人事片段若只提及其他人，使用同版摘要。兩項均納入回歸案例。
- 本機瀏覽器實測 NVDA、台積電候選、歷史截止日和待觀察狀態、一般問答及原行情頁。完整 pytest 106 通過、1 略過，Ruff、前端 lint 和 build 均通過。
- 全文及 E5-small 兩組在 13 題評測中皆為 Recall@5 100%（10 題計分），原文 3/3、摘要 3/3、唯一事件與股票 9/9。兩組對多候選與資料不足題均符合預期。
