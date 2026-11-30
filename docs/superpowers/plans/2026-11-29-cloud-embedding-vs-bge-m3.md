# 雲端 Embedding 對地端 BGE‑M3 實作計畫

> 實作時用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐項完成，以下方核取方塊追蹤。

**目標**　實測 `perplexity/pplx-embed-v1-0.6b` 和 `qwen/qwen3-embedding-8b`，判斷哪個能在本 repo 的繁中問題找英文正文任務上勝過地端 `BAAI/bge-m3`。

**架構**　以同一份研究快照與 E5 切段結果建立三份向量索引。三組沿用相同的檢索、版本可見性、SEC 欄位比對、關鍵字融合與文章去重規則。離線評分，另外量測雲端查詢的真實延遲與用量。

**技術**　Python 3.13、SQLite、Transformers、PyTorch、httpx、OpenRouter Embeddings、pytest。

**設計依據**　本文件的「比較設計」。沿用[新聞段落重排評測](2026-11-29-news-passage-rerank-evaluation.md)的固定語料、段落標註與錯失分類。

## 比較設計

| 模型 | 固定提供者與輸入 | 每百萬輸入 token |
| --- | --- | ---: |
| `BAAI/bge-m3` | 地端。`[CLS]` pooling、L2 正規化、1,024 維，查詢及段落使用原始文字。用本機 `5617a9f61b028005a4858fdac845db406aefb181` 快取，啟動時實際驗證可載入。 [官方 dense 規格](https://github.com/FlagOpen/FlagEmbedding/blob/master/docs/source/bge/bge_m3.rst#dense-retrieval) | 無雲端費用 |
| `perplexity/pplx-embed-v1-0.6b` | OpenRouter 固定 `perplexity`、停用 fallback，查詢及段落使用原始文字。試跑回傳 1,024 維。 [模型卡](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b) · [費率](https://openrouter.ai/perplexity/pplx-embed-v1-0.6b) | US$0.004 |
| `qwen/qwen3-embedding-8b` | OpenRouter 固定 `deepinfra`、停用 fallback，段落使用原始文字，查詢採用下方固定檢索指令。試跑回傳 4,096 維。 [查詢格式](https://huggingface.co/Qwen/Qwen3-Embedding-8B#usage) · [費率](https://openrouter.ai/qwen/qwen3-embedding-8b) | US$0.01（試跑帳務） |

Qwen 查詢格式在跑題組前固定，其他模型各依模型卡的擷取方式使用同一題目。三組都使用其完整輸出維度，各自建立索引。

```text
Instruct: Given a news research question, retrieve relevant passages from news and company filings that answer the question.
Query:{question}
```

- 研究快照固定為 `f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4`，截止 **2026-11-27 台北日終**。題目有更早截止日就採較早日期。從評測備份取研究資料及其歷史版本，按 `available_at` 與現有 `visible_research_records` 選取可見版本。目前該快照有 529 筆研究紀錄。既有 E5 索引有 2,136 筆正文策略向量，其中 1,718 筆帶正文位置，另有 529 筆摘要向量。正式計費以凍結清單的實際筆數為準。
- 用既有 E5 tokenizer 和 `paragraph-v1` 切段**一次**。凍結每段的 `news_id`、`ordinal`、`start`、`end`、全文 hash 及實際模型輸入文字。保留標題／小標前綴與摘要策略的輸入。切段長度、來源版本、段落 hash 和查詢題組對三組相同。`rights=body` 可用正文，`summary` 只取保存的摘要，`link` 只取現有標題與連結提示文字。
- 優先重用正式 `retrieve` 的 RRF、SEC 匹配、可見性與證據選擇。採用門檻的分數來自**各模型的校準題**。另做一次無分數門檻的排名診斷，判斷差異是排名還是門檻造成。既有 E5 的 0.82／0.80 是歷史設定，可當對照參數，三組的正式門檻各自固定。
- 首輪關閉段落重排，三組共同使用文章前五與每篇前三段的候選上限。若需要確認既有重排流程是否改變選型，拿最終候選與 BGE‑M3 追加同一種重排，結果另標記為重排後。純 dense 排名作額外診斷，主分數來自混合檢索選出的證據。
- 建議切換的條件是**跨語言正文 Hit@5 高於地端 BGE‑M3、整體文章 Recall@5 至少持平、截止日後來源命中為零**。並列成對新增／消失的命中、無答案誤命中、建索引時間與成本，以及線上單題向量查詢 p50／p95。兩組同時通過時，先比較跨語言命中題數，再比較實測單題費用及延遲。兩組均未達標就保留 BGE‑M3。

## 題組與評分

首輪提案為 **20 道正式題及 10 道校準題**。正式題有 16 道可答題（至少 10 道繁中找英文、3 道繁中找中文、3 道英文找英文）及 4 道無答案題。校準題有 6 道可答題及 4 道無答案題。同一個原文標註、改寫題及申報文件分在同一個集合。保留原段落題組和引文題組的 `news_id`／`quote` 標註，用新題補足跨語言及同公司不同季度的干擾題。先人工核對來源語言、截止日與索引覆蓋，再凍結題組；完整保留缺段題並在看正式結果前補足有效跨語言分母。 [段落題組](../../../data/news/eval-news-passage-rerank.jsonl) · [引文題組](../../../data/news/eval-news-citation-evidence.jsonl) · [無答案題組](../../../data/news/eval-news-citation-negative.jsonl)

| 指標 | 定義 |
| --- | --- |
| **跨語言正文 Hit@5** | 繁中問題、英語標註來源、正確片段可切出且於截止日可見。文章前五各自選出一段主要證據，跨越多來源的題須命中全部標註原文。另列只在候選段落或補讀內容出現的題 |
| **整體 Recall@5** | 各可答題在可見標註文章中的命中比例，再取平均。只有段落沒入候選仍可計入文章命中 |
| **截止日後來源命中** | 前五文章、候選與最終證據各自依研究紀錄的 `available_at` 與題目截止檢查，計數必須為零 |
| 無答案題 | 有無回傳證據以及是否誤抓同名公司、其他季度或過晚的公告。保存門檻與未校準分數各自的結果 |
| 錯失位置 | 依序記錄來源不可見、正確片段未切出、文章未進前五、片段未進候選、片段入候選但未選為主要證據。AMD 剩餘履約義務與 Amazon 未實現收入另附段落位置和名次 |

校準先用無門檻排名產生各模型的分數，再只用校準題測 `0.25、0.40、0.55、0.65、0.75、0.82、0.90`，每次的文章與段落門檻先取同一格點。三組都以校準無答案題最多 1/4 誤命中為初始條件，並依跨語言 Hit@5、文章 Recall@5、較少誤命中、較高門檻依序選擇。若固定關鍵字或 SEC 匹配使某組無可用設定，仍輸出排名診斷，並記錄未能校準的原因。將每組門檻及校準結果先寫入檔案，再跑正式題。若正式組的領先只來自單一文件，報告保留該結果並以另一組文件確認後再建議上線。

## 審查重點

- 確認同一研究快照只使用有效文件版本，題目設定較早日期時舊版本可查、新版本不可查（任務 1、3）。
- 三個模型讀到完全相同的正文邊界與摘要。索引指紋或輸入文字不同時停止，避免把切段差異算給向量模型（任務 1、2）。
- OpenRouter 回傳順序可能與輸入順序不同，使用 `index` 還原。維度漂移、遺漏、多筆同 index、NaN 和零向量都讓索引建立失敗（任務 2）。
- 標註只出現在摘要、相鄰補讀或同公司錯的季度時，按不同原因計分。空題、不可見來源與未切到的標註有明確分母與逐題記錄（任務 3）。
- 重排和模型故障不應被忽略。遇到缺向量、錯誤路由或混合檢索退回全文時，保留錯誤並回非零狀態（任務 2、3）。

## 檔案與責任

| 檔案 | 責任 |
| --- | --- |
| `data/news/eval-news-embeddings.jsonl` | 固定題目、校準／正式標記、來源語言及答案段落標註 |
| `news_rag/embeddings.py` | 重用切段和具交易保護的索引寫入，允許評測使用已凍結的段落清單 |
| `news_rag/retrieval.py` | 提供評測可傳入的向量門檻，保留現有呼叫預設值 |
| `news_rag/evaluate_embeddings.py` | 凍結資料、地端與雲端編碼、評分及輸出報告 |
| `tests/test_embedding_evaluation.py` | 固定切段、API 批次、截止日、評分和採用條件的回歸測試 |
| `.cache/research/embedding-eval/` | 評測備份、清單、向量、試跑資料、校準參數及結果 |

## 任務 1　凍結資料與題組

**介面**　`prepare_embedding_run(store: NewsStore, *, snapshot_id: str, snapshot_date: date, count_tokens: Callable[[str], int], questions: list[EmbeddingQuestion]) -> FrozenEmbeddingRun`。`FrozenEmbeddingRun` 內含正文與摘要 corpus digest、兩份 `PassagePlan` 和題組指紋。`PassagePlan` 的 entries 含 `id`、`ordinal`、`start`、`end`、`text`、`text_sha256`，另存每篇段落數。

- [ ] 新增 `test_freeze_embeddings_preserves_offsets_and_visible_history`。用兩版本和同日兩份 SEC 表單斷言切段只執行一次、三組可讀相同 manifest、較早截止日只選可見版本、`body[start:end]` 等於原始正文，並覆蓋僅摘要文章。
- [ ] 跑 `python -m pytest -q tests/test_embedding_evaluation.py -k freeze`，確認因缺凍結介面失敗。重用 `_snapshot_store` 與 `_index_passages` 凍結 `paragraph-v1`，比對研究快照與 `_corpus` 的可編碼輸入，核對僅含可用的公開標題、摘要及正文。若備份含額外 demo 文件，先建立只含研究資料的評測副本，再比對兩種策略的 corpus digest。
- [ ] 建立 30 題。每題保存 `id`、`split`、`question`、`as_of`、`query_language`、`expected_ids`、`quotes`（使用 `news_id`、`kind`、`quote`）和 `expected_evidence_language`。在凍結前檢查重複題、同來源跨集合、標註找不到來源及截止日後才可見等情況。保留確定可見但切段沒涵蓋的標註，另外出具未切出清單。
- [ ] 重跑凍結測試。離線生成題組及段落清單，記錄實際段落數、標註覆蓋、預估 token 和價格，核對正文與摘要候選的文件版本一致。

## 任務 2　建立三組可重現的向量索引

**介面**　`OpenRouterEmbedding(client: httpx.Client, api_key: str, *, model: str, provider: str, dimension: int)` 提供 `embed_documents(texts: Sequence[str])` 及 `embed_query(text: str)`。地端 `BgeM3Embedding(model_dir: Path, *, device: str)` 產出 1,024 維的 dense embedding。`rebuild_vectors(..., passage_plan: PassagePlan | None = None)` 延用既有資料表的 profile／strategy 隔離與寫入交易。

- [ ] 新增 `test_cloud_embedding_restores_batch_order_and_rejects_corruption` 和 `test_fixed_passage_index_is_atomic`。以 `httpx.MockTransport` 驗證對 `input` 輸入批次、Qwen 查詢前綴、提供者 pin、倒序輸出的 index 還原。測維度不符、NaN、零向量、缺筆、429 與中途失敗。已有好索引的狀態要可保留。
- [ ] 跑 `python -m pytest -q tests/test_embedding_evaluation.py -k 'cloud_embedding or fixed_passage'`，確認缺介面時會失敗。實作 OpenRouter `/api/v1/embeddings`，使用 `encoding_format=float`、固定提供者、停用 fallback。先以每批 16 個輸入試跑，遇提供者批次上限才縮小並記錄。429／暫時性 5xx 最多重試兩次，使用 `Retry-After` 或有限退避。每批成功後按模型、提供者、輸入 hash 與維度保存；重跑重用完整批次。寫入報告的識別、token 和帳務取自實際回應。 [OpenRouter API](https://openrouter.ai/docs/api/api-reference/embeddings/submit-an-embedding-request)
- [ ] 地端模型用官方 CLS pooling 加 L2 正規化，沿用環境既有 Transformers／PyTorch 並設 `local_files_only=True`；預設 CPU，可用參數指定 CUDA，記錄實際裝置。合成樣本與短批次先驗證維度及有限值。用相同 `PassagePlan` 為每組分別建正文及摘要索引，`profile_key` 包含模型或權重 revision、提供者、維度、查詢格式及切段指紋。執行前比對 corpus digest；批次都成功且合格之後才替換模型的索引。
- [ ] 重跑本任務測試及 `python -m pytest -q tests/test_news_retrieval.py`。正式付費端按 Perplexity 再 Qwen 的順序跑；估價先用代表批次實測 token 外推，兩組都保存實際總 token、費用及請求數。查詢向量另存快取供正式、校準與重新出報重用。

## 任務 3　比較門檻、實測及出報

**介面**　`evaluate_embedding_run(store: NewsStore, frozen: FrozenEmbeddingRun, providers: dict[str, EmbeddingProvider]) -> dict`。`retrieve` 增加 `vector_min_score: float = 0.82`，評測傳入各模型校準值及既有 `citation_candidate_min_score`；正式呼叫仍走原預設值。

- [ ] 新增 `test_embedding_gate_uses_paired_cross_language_passages`、`test_holdout_is_not_used_for_threshold_calibration`、`test_embedding_fallback_or_future_hit_fails_gate`。固定文章 Recall@5 持平、跨語言正文命中較高、截止日後命中為零三個條件。放入命中同文章錯段、只有補讀文含答案、僅摘要命中、分母為零及索引退回關鍵字的案例。
- [ ] 跑 `python -m pytest -q tests/test_embedding_evaluation.py -k 'gate or calibration'`，確認評測驗收條件有測到。實作先離線以校準題選門檻、寫 `thresholds.json`，再依同一份設定跑正式題；`vector_rank` 回傳 `None` 或失去 `citation_candidates` 時明確報錯。選版及 SEC 規則沿用 `retrieve`，目前的關鍵字、RRF、去重、每篇段落上限都保持相同。
- [ ] 報告逐題保存三組文章與段落排名、引用來源語言、段落位置、可見時間及錯失原因。列出分子分母、成對勝負、所有門檻、編碼與檢索耗時、`profile_key`、語料／題組／段落 hash。線上延遲以固定五道題依不同順序逐題送一次計時，與讀已快取向量的離線檢索耗時分開；費用包含該階段請求。用同一份快取重跑報告確認可重現，依據三條驗收條件寫出建議模型或保留地端結論。
- [ ] 跑 `python -m pytest -q` 及 `python -m ruff check .`。若另改到前端，在 `frontend/` 跑 `npm run lint` 及 `npm run build`。提交時只納入評測相關原始碼、測試、題組和計畫，中文訊息寫「以地端 BGE‑M3 驗證雲端向量召回」。

## 提議的評測命令

```powershell
$run = '.cache/research/embedding-eval'
$snapshot = 'f8023abc7557dad5e8bee43bcdff80d13efd68e9f18dc8b52ab48ef4c92ce9c4'
$bgeM3 = 'D:/machine learning/.hf-cache/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181'
python -m news_rag.evaluate_embeddings prepare `
    --db '.cache/research/news-citation-evidence.sqlite3' `
    --chunk-model-dir '.cache/research/e5-small' --snapshot-date 2026-11-27 `
    --research-snapshot $snapshot --questions 'data/news/eval-news-embeddings.jsonl' --run-dir $run
python -m news_rag.evaluate_embeddings index --run-dir $run --model bge-m3 --model-dir $bgeM3
python -m news_rag.evaluate_embeddings index --run-dir $run --model pplx-embed-v1-0.6b
python -m news_rag.evaluate_embeddings index --run-dir $run --model qwen3-embedding-8b
python -m news_rag.evaluate_embeddings score --run-dir $run
```

## 端點試跑結果

2026-11-29 以一個繁中問題、三段合成英文文件驗證兩個雲端端點。文件批次與查詢各一次，每個模型的兩次請求均回 HTTP 200。Perplexity 回傳 1,024 維、90 個計費 token，Qwen／DeepInfra 回傳 4,096 維、118 個計費 token。四次合計 US$0.00000154。地端 BGE‑M3 也透過指定快取在 CPU 產出 1,024 維向量。三組都把標註文件排第一。本結果驗證了模型可用性、批次與維度，正式語料上是否超越 BGE‑M3 由上方完整評測判定。原始摘要在 `.cache/research/embedding-eval/api-smoke.json` 與 `bge-m3-smoke.json`。

## Native 實作紀錄

- 正式凍結研究快照的 529 筆紀錄，排除應用程式 demo 種子資料，並依每筆研究紀錄的使用權限保留正文、摘要或連結提示。正文策略共 2,136 個輸入，摘要策略 529 個輸入，30 題的標註都通過來源與切段檢核。
- 正式組含 10 道繁中找英文、3 道繁中找中文、3 道英文找英文及 4 道無答案題。繁中找中文的第三題同時考台積電兩份財報。兩道跨語言題和一道英文題的標註在同公司校準文件中出現相同的財報措辭，報告保留完整題組，另計排除重疊題的敏感性結果。
- 每個模型用同五題實測單題向量請求。雲端都依同一順序送出。Qwen 在尾段查詢遇到 429，恢復時保留文件向量和先前成功的查詢。費用統計以成功回應的帳務為準。
- 離線評分沿用正式混合檢索。各門檻可重用同一題的原始正文餘弦排名，摘要仍依當次入選文章評分。報告包含純 dense 排名、候選與最終證據位置，以及每題截止日。CLI 從已存向量評分，可離線重跑。

### 正式成對結果

| 模型 | 校準門檻 | 繁中找英文正文 Hit@5 | 文章 Recall@5 | 無答案誤命中 | 單題向量 p50／p95 | 正式評測 API 費用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE-M3（CPU） | 0.40 | 2/10 | 87.50% | 2/4 | 0.21／0.37 秒 | US$0 |
| Perplexity 0.6B | 0.40 | 4/10 | 87.50% | 2/4 | 0.60／0.91 秒 | US$0.001811 |
| Qwen3-Embedding-8B | 0.55 | 7/10 | 93.75% | 2/4 | 4.98／5.69 秒 | US$0.004562 |

三組皆無截止日後來源命中。Qwen 相對 BGE-M3 新增 5 題主要正文命中，涵蓋 5 份文件，保留 BGE-M3 命中的 2 題。兩個雲端都選中 AMD 剩餘履約義務的段落，Qwen 也選中 Amazon 未實現收入的段落。剔除正式、校準文件共用措辭的題目後，Qwen 仍以 5/8 領先，Perplexity 和 BGE-M3 均為 2/8。

依原採用條件，Qwen 是本題組的入選模型。單題向量延遲採 5 次獨立請求，包含在正式 API 費用中。報告也保存了評測時並行執行本機編碼的離線檢索耗時。正式結果可見 `.cache/research/embedding-eval/formal/report.json`，校準門檻可見同目錄的 `thresholds.json`。

用相同未量化權重在 GTX 1650 重新建完整 BGE-M3 索引後，校準門檻、逐題入選正文、評分及選型均與 CPU 相同。CUDA 單題向量 p50 約 0.028 秒，完整索引約 238 秒，報告在 `.cache/research/embedding-eval/formal-cuda/report.json`。

測試紀錄為 197 項通過、1 項跳過，Ruff 通過。CRAP 報告在 `.quality/report.json`，其中仍有未達函式覆蓋率與複雜度門檻的項目。
