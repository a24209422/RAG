# 新聞圖片以圖找 KB 的 embedding 評測設計

## 目的

新聞 RAG 要加入圖片與圖表模態，做法比照 art-rag 的 kb：先用圖片向量找出 KB 裡的同一張圖，再把那張圖的 KB 資料（描述、資料表、news_id）交給 Haiku／Luna 生成。動手做 `news_rag/figures/` 之前，要先回答一個問題：

> 照片與圖表要共用一個圖片 embedding 模型（Qwen3-VL-Embedding-2B），還是照片用 Chinese-CLIP、圖表另用一個？

這份評測的結果決定 `ImageEmbedder` 要放哪個實作、要不要依 `kind` 分派不同模型。評測放進 repo 並且可以重跑，之後換模型或補圖時直接重跑，結果也能當作選型的依據。

## 使用情境

使用者在手機或電腦上看新聞或新聞影片，截圖後上傳，系統要找到 KB 裡對應的那張原圖；如果 KB 沒有這張圖，就回答「不在 KB 裡」。

影片只要求：影片畫面裡剛好出現 KB 原圖時能認出來。KB 不收影片畫面，也不處理主播、記者會現場這類沒有對應原圖的畫面。

## 目標

- 兩個模型各自算出：照片與圖表分開統計、五種截圖分開統計的 Top-1 與 Top-5。
- 掃描相似度門檻，算出各門檻下已收錄圖的正確接受率，以及未收錄圖的拒答率。
- 記錄每張圖的推論時間與尖峰記憶體，因為部署機器是 GTX 1650（4 GB），評測也在 CPU 上跑。
- 相同的圖片清單、模型 revision、亂數種子要能得到相同結果；embedding 依「模型設定＋圖檔 sha256」快取，重跑時不重算。
- 結果表寫進 `docs/design-notes.md`，並寫下選型結論。

## 非目標

- 不做第二階段驗證（照片 ORB、圖表讀標題）。這一輪只用 Top-5 估計第二階段還有多少機會救回來。
- 不做以文字找圖。
- 不接進問答流程，不改 `store.py`、`retrieval.py`、API 和前端。
- 不收影片畫面。

## 反目標（即使跑得出數字也算失敗的情況）

- 未收錄的圖都跟 KB 很不像，讓拒答率虛高。未收錄圖必須以容易混淆的圖為主。
- 授權不明的圖檔進了 git。
- 評測程式讓 `python -m pytest -q` 開始依賴 torch 或模型權重。這個 repo 的測試目前不需要 torch。

## 限制

- 這台電腦：GTX 1650 4 GB、12 GB 記憶體，安裝的是 CPU 版 torch（2.14.0+cpu），所以兩個模型都在 CPU 上跑。
- 模型下載到 `HF_HOME`（`D:\models\huggingface`）。Chinese-CLIP 已經在裡面，Qwen3-VL-Embedding-2B 下載前要先經過使用者同意。
- 圖片下載也要先經過使用者同意。

## 做法比較

| 做法 | 取捨 | 結果 |
| --- | --- | --- |
| A：放進 repo、可重跑的評測 | 工作量約為 B 的兩倍；換模型、補圖都能直接重跑，寫法跟 `evaluate_embeddings.py` 一致 | **採用**（使用者選定） |
| B：在暫存資料夾一次性試跑 | 最快；但程式不進 repo，之後要重寫，數字也無法重現 | 不採用 |
| 沿用 art-rag 的評測腳本 | 那套腳本綁著 art-rag 的 embedder 與 `models.yaml`，跨 repo 引用會讓兩個專案互相牽動 | 不採用；需要的影像加工改寫進這個 repo |

模型推論：本機 CPU（我的決定）。阿里雲雖然有託管 API，但會把圖片送到外部，而且跟之後的本機部署條件不一樣。

## 資料

### 圖片清單 `data/figures/eval-figures.jsonl`

一張圖一行，進 git。欄位：

- `id`：例如 `nvda-gtc-2026-keynote-photo`
- `kind`：`photo` 或 `chart`
- `split`：`kb`（收錄）或 `unknown`（未收錄）
- `source_url`：圖片所在的頁面
- `image_url`：圖檔網址
- `license`：授權說明，例如「新聞室圖片，限新聞報導使用」
- `sha256`：原圖雜湊，下載後核對，避免來源換圖後數字悄悄改變
- `confusable_with`：未收錄圖對應的易混淆 KB 圖 id，可以為空
- `note`：選這張圖的理由

數量（我的決定）：KB 有照片 20 張、圖表 20 張；未收錄 10 張（照片 5、圖表 5），全部是易混淆圖：

- 圖表：同一家公司、同一個版型，但不同期間（月營收、季報）。
- 照片：同一個人在不同場合，或同一場活動的不同張。

來源（2026-12-02 使用者改定）：照片用 Flickr 上 CC 授權的照片，以 Openverse API 檢索；圖表用 Our World in Data 的 AI 主題圖表（CC BY 4.0）。原本規劃的新聞室與法說會不採用，因為圖表多半包在 PDF 裡、授權條款各家不同。Wikimedia Commons 要求程式請求附聯絡方式，所以也不採用。易混淆圖表是同一張圖表只換時間區間。代價是圖表風格跟真實新聞圖表不同，結論套用到新聞圖表時要打折。

### 圖檔

原圖下載到 `.cache/figures/originals/<id>.<副檔名>`，`.cache/` 已經在 `.gitignore` 裡。下載時核對 `sha256`：第一次下載時寫入，之後不一致就停下來報錯。

有些新聞室會擋程式下載（我的決定）：這種情況允許手動把圖檔放到同一個路徑，`download` 照樣核對 sha256。

## 查詢圖片：五種截圖模擬

每張圖（包含未收錄圖）各產生五張查詢圖，共 50 × 5 = 250 張。全部用 Pillow 產生，亂數種子由 `id` 和截圖種類決定。

1. `webpage`：網頁截圖。1280 寬的白底畫面，上方是標題區塊，圖片置中，約占畫面 40–60%，上下各有幾行內文。標題和內文用灰色長條表示，不依賴字型。
2. `phone`：手機截圖。圖片縮到 1080 寬，上方加約 80 px 的狀態列，下方加約 140 px 的 App 工具列，圖片上下各有內文長條。
3. `crop`：局部截圖。隨機裁掉一塊，保留原圖面積的 60–80%。
4. `recompress`：轉傳壓縮。長邊縮到 640，用 JPEG 品質 35 存兩次。
5. `video`：影片畫面。1920×1080 深色畫面，圖片縮到畫面高度的 60–70%，右上角是台標方塊，下方是跑馬燈與字幕條，最後用 JPEG 品質 70 存檔。

實際尺寸與比例由實作決定，但同一個種子必須產生完全相同的圖。

## 模型

| 模型 | 載入方式 | 設定 |
| --- | --- | --- |
| Chinese-CLIP | `transformers` 的 `ChineseCLIPModel.get_image_features`，`OFA-Sys/chinese-clip-vit-base-patch16`，revision `36e679e65c2a2fead755ae21162091293ad37834`（跟 art-rag 相同） | fp32，L2 正規化，512 維 |
| Qwen3-VL-Embedding-2B | `sentence-transformers` 的 `SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B")`，revision 在下載時固定並寫進結果 | 圖片對圖片不加 instruction（用預設 prompt）；CPU 上用 bf16，因為 fp32 約 8.6 GB，12 GB 記憶體太緊；`max_pixels` 用預設值；2048 維，L2 正規化 |

兩個模型都實作同一個 Protocol：

```python
class ImageEmbedder(Protocol):
    profile_key: str  # 模型名稱＋revision＋dtype＋解析度設定，也當快取 key 用
    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]: ...
```

如果 Qwen3-VL 在 CPU 上用 bf16 跑不動或記憶體不足（我的決定）：先調低 `max_pixels`，並把實際值寫進 `profile_key` 和結果表；還是不行就停下來回報，不改用雲端。

模型套件在函式裡才 import，讓測試和 ruff 不需要 torch。如果 Qwen3-VL 還需要額外套件（例如 `qwen-vl-utils`），列進 `requirements-news-embedding.txt`。

## 計分

- 每張查詢圖跟 40 張 KB 圖算 cosine 相似度並排序。
- 已收錄查詢（200 張）：Top-1 是否正確、Top-5 是否包含正解。
- 門檻掃描：門檻 t 在 0 到 1 之間取固定格點。
  - 已收錄查詢「正確接受」：第一名分數 ≥ t，而且第一名正確。
  - 未收錄查詢「正確拒答」：第一名分數 < t。
  - 每個 t 都輸出這兩個比率。另外標出兩者取最小值時最大的那個 t，並對照 art-rag 的目標（Top-1 ≥ 90%、拒答率 ≥ 80%）。
- 分組：模型 × `kind` × 截圖種類。
- 錯誤清單：每筆錯誤記錄查詢 id、預測 id、分數，以及是否是 `confusable_with` 指定的那張。
- 樣本很小，門檻又是在同一批資料上挑的，所以結果表必須註明「同批校準，未切分驗證集」。

## 程式結構

依照先前規劃的 `news_rag/figures/` 子套件，這次只建評測需要的部分：

```
news_rag/figures/
├─ __init__.py
├─ embedder.py               ImageEmbedder Protocol、ChineseClipEmbedder、QwenVlEmbedder
├─ screenshots.py            五種截圖模擬（只用 Pillow）
└─ evaluate_embeddings.py    CLI：download／queries／embed／score
data/figures/eval-figures.jsonl
tests/
├─ test_figure_screenshots.py   相同種子產生相同圖、裁切面積在範圍內、輸出尺寸
└─ test_figure_eval.py          用假的 embedding 驗證 Top-k、門檻掃描、錯誤清單
```

CLI 子命令（比照 `evaluate_embeddings.py` 用 `--run-dir`）：

- `download`：依清單下載原圖並核對 sha256。
- `queries`：產生 250 張查詢圖到 `<run-dir>/queries/`。
- `embed --model {chinese-clip,qwen3-vl-embedding-2b}`：計算 embedding，依 `profile_key` 和 sha256 快取到 `.cache/figure-eval/embeddings/`。
- `score`：輸出 `<run-dir>/results.json`、`<run-dir>/misses.jsonl`，並在終端機印出摘要表。

## 完成標準

- `python -m pytest -q` 與 `python -m ruff check .` 通過。
- 兩個模型都跑完 250 張查詢。
- `docs/design-notes.md` 新增一節，包含結果表、推論時間與記憶體、樣本限制，以及選型結論：一個模型或兩個模型、照片和圖表各自的建議門檻。

## 留給實作決定的部分

- 截圖模擬的精確尺寸、色塊配置。
- 門檻格點的間距。
- Qwen3-VL 的批次大小（以不超過記憶體為準）。

## 附錄：雲端對照組（2026-12-02 使用者加入）

本機兩個模型之外，另加兩個 OpenRouter 上的付費多模態 embedding 當對照組：`mongodb/voyage-multimodal-3.5`、`google/gemini-embedding-2`。

- **為什麼**：本機 CPU 跑 Qwen3-VL 要好幾小時；而且有雲端模型的數字，才能判斷本機模型差多少。不選 OpenRouter 的 `:free` 模型，因為免費版可能隨時下架，評測就無法重現。
- **前提**：評測圖片都是公開的 CC 授權圖，送到外部沒有隱私問題。但如果正式環境選了雲端模型，使用者的截圖就會送到外部，斷網時也不能用，選型時要一起考慮。
- **做法**：圖片先縮到最多 100 萬像素（跟本機 Qwen 相同），轉成 PNG base64 data URL，用 `input: [{"content": [{"type": "image_url", "image_url": {"url": ...}}]}]` 送出。金鑰沿用 `.env` 的 `OPENROUTER_API_KEY`。遇到 429 或 5xx 時重試。結果裡記錄 `usage` 的 token 數與費用（有回傳才記）。
- **不確定的地方**：OpenRouter 文件沒有寫明是否接受 base64 data URL、一次最多幾張圖，也沒寫 gemini 圖片價格的計價單位。正式跑之前先用 2 張圖試跑確認。
