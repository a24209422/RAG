# 新聞圖片 embedding 評測實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目標**　建一套可以重跑的評測，比較 Qwen3-VL-Embedding-2B 和 Chinese-CLIP 在「新聞截圖找 KB 原圖」上的 Top-1、Top-5 與拒答率，用結果決定圖片 embedding 要用一個還是兩個模型。

**架構**　新增 `news_rag/figures/` 子套件，分成三個檔案：`screenshots.py` 用 Pillow 產生五種截圖，`embedder.py` 放兩個模型的轉接器和以內容雜湊為 key 的快取，`evaluate_embeddings.py` 放清單格式、計分和 CLI。測試只用假的 embedding，不載入 torch。

**技術**　Python 3.13、Pillow、pydantic、httpx、transformers（Chinese-CLIP）、sentence-transformers（Qwen3-VL-Embedding）、pytest。

**設計依據**　[2026-12-02-figure-embedding-eval-design.md](../specs/2026-12-02-figure-embedding-eval-design.md)

## 全域限制

- Python 縮排沿用 repo 現有的 4 個空白，不用個人偏好的 2 個空白；每行上限 100 字元（`pyproject.toml`）。
- 註解與 commit 訊息用中文，寫「為什麼」；commit 結尾加 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。
- `tests/` 不可以 import `torch`、`transformers`、`sentence_transformers`；模型套件只在函式內 import。
- 模型權重放在 `HF_HOME`（`D:\models\huggingface`），不另外指定 `cache_dir`。
- Chinese-CLIP：`OFA-Sys/chinese-clip-vit-base-patch16`，revision `36e679e65c2a2fead755ae21162091293ad37834`，fp32，L2 正規化。
- Qwen3-VL-Embedding：`Qwen/Qwen3-VL-Embedding-2B`，CPU 上用 bf16，圖片對圖片不加 instruction，revision 在下載時固定並寫進結果。
- 圖檔只放 `.cache/figures/originals/`，永遠不進 git。
- 數量：KB 有照片 20 張、圖表 20 張；未收錄有照片 5 張、圖表 5 張；五種截圖；查詢共 250 張。
- 不使用任何雲端 embedding 或雲端 API。
- 下載圖片、模型權重、新套件之前，都要先取得使用者同意。

## 審查重點

1. 新聞室回傳 HTML 擋頁但狀態碼是 200：要判定為下載失敗，不能存成原圖（Task 4 測試）。
2. 原圖是帶透明度的 PNG 或調色盤圖：截圖要先疊到白底再轉 RGB，不能變成黑底（Task 1 測試）。
3. 極小或極端長寬比的圖（例如 50×10）：五種截圖都要產生合法的圖，不能裁出 0 寬（Task 1 測試）。
4. 某一類（照片或圖表）沒有未收錄圖：拒答率回傳 `None`，不能除以零（Task 2 測試）。
5. 清單裡有一張原圖不存在：`queries`、`embed` 要先列出所有缺的 id 再停下來，不能跑到一半才失敗（Task 4 測試）。

---

### Task 0：開分支

- [ ] **Step 1：從 main 開分支**

Run: `git switch -c figure-embedding-eval`
Expected: `Switched to a new branch 'figure-embedding-eval'`

### Task 1：截圖模擬

**Files:**
- Create: `news_rag/figures/__init__.py`（空檔）
- Create: `news_rag/figures/screenshots.py`
- Modify: `requirements-research.txt`（加 `pillow==12.3.0`，註解說明評測截圖用）
- Test: `tests/test_figure_screenshots.py`

**Interfaces:**
- Produces:
  - `Variant = Literal["webpage", "phone", "crop", "recompress", "video"]`
  - `VARIANTS: tuple[Variant, ...] = ("webpage", "phone", "crop", "recompress", "video")`
  - `make_screenshot(image: Image.Image, variant: Variant, seed_key: str) -> Image.Image`：回傳 RGB 圖

- [ ] **Step 1：寫失敗的測試**

```python
from PIL import Image
import pytest
from news_rag.figures.screenshots import VARIANTS, make_screenshot

def _sample(size=(800, 600), mode="RGB"):
    image = Image.new(mode, size)
    # 用漸層讓裁切位置不同時像素也不同
    ...

@pytest.mark.parametrize("variant", VARIANTS)
def test_same_seed_produces_identical_pixels(variant):
    a = make_screenshot(_sample(), variant, "fig-1")
    b = make_screenshot(_sample(), variant, "fig-1")
    assert a.tobytes() == b.tobytes() and a.mode == "RGB"

def test_crop_differs_between_seed_keys():
    assert make_screenshot(_sample(), "crop", "fig-1").tobytes() != \
        make_screenshot(_sample(), "crop", "fig-2").tobytes()

def test_crop_keeps_60_to_80_percent_of_area():
    for i in range(20):
        out = make_screenshot(_sample(), "crop", f"fig-{i}")
        assert 0.60 <= out.width * out.height / (800 * 600) <= 0.80

def test_output_sizes():
    assert make_screenshot(_sample(), "webpage", "x").width == 1280
    assert make_screenshot(_sample(), "phone", "x").width == 1080
    assert make_screenshot(_sample(), "video", "x").size == (1920, 1080)
    assert max(make_screenshot(_sample(), "recompress", "x").size) == 640

def test_transparent_png_is_composited_on_white():
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    out = make_screenshot(rgba, "crop", "x")
    assert out.getpixel((out.width // 2, out.height // 2)) == (255, 255, 255)

@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("size", [(50, 10), (10, 50), (4000, 300)])
def test_tiny_and_extreme_aspect_images(variant, size):
    out = make_screenshot(_sample(size, "P"), variant, "x")
    assert out.width > 0 and out.height > 0
```

- [ ] **Step 2：執行測試，確認失敗**

Run: `python -m pytest tests/test_figure_screenshots.py -q`
Expected: FAIL，錯誤是 `ModuleNotFoundError: news_rag.figures`

- [ ] **Step 3：在 `news_rag/figures/screenshots.py` 實作 `make_screenshot`**

亂數用 `random.Random(int.from_bytes(sha256(f"{seed_key}:{variant}".encode()).digest()[:8]))`，只依賴 `seed_key` 和種類，不受執行順序影響。先把 `RGBA`、`LA`、`P` 疊到白底再轉 RGB。各種類的參數照設計文件：

- `webpage`：寬 1280 白底、標題長條、圖片約占畫面 40–60%、上下灰色內文長條。
- `phone`：圖片縮到 1080 寬、上方約 80 px 狀態列、下方約 140 px 工具列、上下內文長條。
- `crop`：保留面積 60–80%，長寬各自至少 1 px。
- `recompress`：長邊縮到 640，在記憶體裡用 JPEG 品質 35 存兩次。
- `video`：1920×1080 深色底、圖片高度占 60–70%、右上台標方塊、下方跑馬燈與字幕條，最後用 JPEG 品質 70。

- [ ] **Step 4：執行測試，確認通過**

Run: `python -m pytest tests/test_figure_screenshots.py -q` 與 `python -m ruff check news_rag/figures tests/test_figure_screenshots.py`
Expected: 全部 PASS，ruff 沒有錯誤

- [ ] **Step 5：Commit**

```bash
git add news_rag/figures/__init__.py news_rag/figures/screenshots.py tests/test_figure_screenshots.py requirements-research.txt docs/superpowers/specs/2026-12-02-figure-embedding-eval-design.md docs/superpowers/plans/2026-12-02-figure-embedding-eval.md
git commit -m "以固定種子模擬新聞截圖，評測查詢圖才能重現"
```

### Task 2：清單格式與計分

**Files:**
- Create: `news_rag/figures/evaluate_embeddings.py`（這個 Task 只放資料模型與計分；CLI 在 Task 4）
- Test: `tests/test_figure_eval.py`

**Interfaces:**
- Consumes: Task 1 的 `Variant`、`VARIANTS`
- Produces:
  - `class FigureEntry(BaseModel)`：`id: str`、`kind: Literal["photo", "chart"]`、`split: Literal["kb", "unknown"]`、`source_url: str`、`image_url: str`、`license: str`、`sha256: str | None = None`、`confusable_with: str | None = None`、`note: str`；`extra="forbid"`
  - `read_manifest(path: Path) -> list[FigureEntry]`：id 不可重複；`confusable_with` 必須指向一張 `split="kb"` 的圖，否則 `ValueError`
  - `@dataclass(frozen=True) class Query`：`id: str`（`f"{figure_id}__{variant}"`）、`figure_id: str`、`kind`、`split`、`variant: Variant`
  - `build_queries(entries: list[FigureEntry]) -> list[Query]`：每張圖乘五種截圖
  - `@dataclass(frozen=True) class Ranked`：`query: Query`、`top: list[tuple[str, float]]`（依分數由高到低，最多 k 筆）
  - `rank_queries(queries: list[Query], query_vectors: dict[str, list[float]], kb_vectors: dict[str, list[float]], k: int = 5) -> list[Ranked]`：用 cosine（內部再正規化一次）
  - `THRESHOLDS: tuple[float, ...] = tuple(round(i * 0.01, 2) for i in range(101))`
  - `score(ranked: list[Ranked], entries: list[FigureEntry]) -> dict`：結構如下
  - `misses(ranked: list[Ranked], entries: list[FigureEntry], threshold: float) -> list[dict]`

`score` 回傳的結構：

```python
{
  "groups": {"all": {...}, "photo": {...}, "chart": {...}, "photo/webpage": {...}, ...},
  # 每組 {"n": int, "top1": float, "top5": float}，只算 split="kb" 的查詢
  "sweeps": {"all": [...], "photo": [...], "chart": [...]},
  # 每筆 {"threshold": t, "known_accept": float, "unknown_reject": float | None}
  "best": {"all": {...}, "photo": {...}, "chart": {...}},
  # sweeps 裡 min(known_accept, unknown_reject) 最大的那筆；平手取較小的 t；沒有未收錄圖時為 None
}
```

- [ ] **Step 1：寫失敗的測試**

```python
def test_manifest_rejects_duplicate_ids_and_dangling_confusable(tmp_path): ...
    # 重複 id → ValueError 訊息含該 id；confusable_with 指向 unknown 或不存在的 id → ValueError

def test_build_queries_makes_five_per_figure():
    assert [q.id for q in build_queries([entry("a")])] == [f"a__{v}" for v in VARIANTS]

def test_rank_orders_by_cosine_and_keeps_top_k():
    ranked = rank_queries([query("a")], {"a__crop": [1, 0]},
                          {"a": [2, 0], "b": [1, 1], "c": [0, 1]}, k=2)
    assert [i for i, _ in ranked[0].top] == ["a", "b"]
    assert ranked[0].top[0][1] == pytest.approx(1.0)

def test_score_top1_top5_by_kind_and_variant(): ...
    # 兩張照片、一張圖表的手刻排名：assert groups["photo"]["top1"] == 0.5、groups["chart/crop"]["top5"] == 1.0

def test_sweep_accepts_known_only_when_top1_correct():
    # 已收錄查詢第一名錯但分數 0.9 → 任何 t 的 known_accept 都不計入
    ...

def test_best_threshold_maximizes_min_rate_and_breaks_ties_low(): ...

def test_unknown_reject_is_none_when_kind_has_no_unknown():
    assert all(row["unknown_reject"] is None for row in result["sweeps"]["chart"])
    assert result["best"]["chart"] is None

def test_misses_flag_confusable_partner():
    # 未收錄圖 u（confusable_with="a"）第一名是 a、分數 ≥ 門檻 → {"query": "u__crop", "expected": None,
    #   "predicted": "a", "score": ..., "confusable": True}
    # 已收錄圖第一名錯 → expected 是正解 id，confusable 為 None
```

- [ ] **Step 2：執行測試，確認失敗**

Run: `python -m pytest tests/test_figure_eval.py -q`
Expected: FAIL，錯誤是 `ImportError`

- [ ] **Step 3：在 `news_rag/figures/evaluate_embeddings.py` 實作上述介面**

純 Python 計算，不引入 numpy：250 × 40 次 2048 維內積在 CPU 上不到一秒。

- [ ] **Step 4：執行測試，確認通過**

Run: `python -m pytest tests/test_figure_eval.py -q` 與 `python -m ruff check news_rag/figures tests/test_figure_eval.py`
Expected: 全部 PASS

- [ ] **Step 5：Commit**

```bash
git add news_rag/figures/evaluate_embeddings.py tests/test_figure_eval.py
git commit -m "已收錄圖要第一名正確才算接受，避免拒答率掩蓋認錯圖"
```

### Task 3：模型轉接器與快取

**Files:**
- Create: `news_rag/figures/embedder.py`
- Test: `tests/test_figure_embedder.py`

**Interfaces:**
- Produces:
  - `class ImageEmbedder(Protocol)`：`profile_key: str`；`embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]`
  - `CLIP_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"`、`CLIP_REVISION = "36e679e65c2a2fead755ae21162091293ad37834"`、`QWEN_MODEL = "Qwen/Qwen3-VL-Embedding-2B"`
  - `class ChineseClipEmbedder`：`__init__(self, revision: str = CLIP_REVISION)`；`profile_key = f"chinese-clip@{revision}:fp32"`；用 `ChineseCLIPModel.get_image_features`，輸出做 L2 正規化
  - `class QwenVlEmbedder`：`__init__(self, revision: str, max_pixels: int | None = None, batch_size: int = 1)`；`profile_key = f"qwen3-vl-embedding-2b@{revision}:bf16:max_pixels={max_pixels or 'default'}"`；`SentenceTransformer(QWEN_MODEL, revision=revision, device="cpu", model_kwargs={"torch_dtype": torch.bfloat16})`，不傳 prompt；輸出做 L2 正規化
  - `fit_max_pixels(image: Image.Image, max_pixels: int | None) -> Image.Image`：等比例縮小到 `寬 × 高 ≤ max_pixels`，`None` 時原圖回傳
  - `file_sha256(path: Path) -> str`
  - `cached_embeddings(embedder: ImageEmbedder, items: Sequence[tuple[str, Path]], cache_dir: Path) -> dict[str, list[float]]`：`items` 是 `(key, 圖檔路徑)`；快取檔 `cache_dir / f"{sha256(profile_key)[:16]}.jsonl"`，每行 `{"sha256": ..., "vector": [...]}`；只送沒有快取的圖給模型，結果依 key 回傳
  - `peak_memory_mb() -> float | None`：Windows 用 `ctypes` 呼叫 `GetProcessMemoryInfo` 取 `PeakWorkingSetSize`，其他平台回傳 `None`（repo 沒有 psutil，不為一個數字新增依賴）

`max_pixels` 由我們自己先縮圖，不依賴 sentence-transformers 有沒有對應參數，實際值也就能寫進 `profile_key`。

- [ ] **Step 1：寫失敗的測試**

```python
def test_importing_figure_modules_does_not_import_torch():
    code = ("import sys, news_rag.figures.embedder, news_rag.figures.evaluate_embeddings;"
            "assert not {'torch', 'transformers', 'sentence_transformers'} & set(sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0

def test_cached_embeddings_only_embeds_new_images(tmp_path): ...
    # FakeEmbedder 記錄收到幾張圖：第一次 2 張、第二次 0 張、多一張新圖時只收 1 張

def test_cache_is_keyed_by_content_and_profile(tmp_path): ...
    # 兩個路徑同內容 → 只送 1 張；換 profile_key → 重新計算

def test_fit_max_pixels_keeps_aspect_and_limit():
    out = fit_max_pixels(Image.new("RGB", (4000, 1000)), 1_000_000)
    assert out.width * out.height <= 1_000_000 and abs(out.width / out.height - 4) < 0.02
```

- [ ] **Step 2：執行測試，確認失敗**

Run: `python -m pytest tests/test_figure_embedder.py -q`
Expected: FAIL，錯誤是 `ImportError`

- [ ] **Step 3：實作 `news_rag/figures/embedder.py`**

- [ ] **Step 4：執行測試，確認通過**

Run: `python -m pytest tests/test_figure_embedder.py -q` 與 `python -m ruff check news_rag/figures tests/test_figure_embedder.py`
Expected: 全部 PASS

- [ ] **Step 5：Commit**

```bash
git add news_rag/figures/embedder.py tests/test_figure_embedder.py
git commit -m "embedding 依圖檔內容與模型設定快取，CPU 上重跑評測才不用重算"
```

### Task 4：CLI

**Files:**
- Modify: `news_rag/figures/evaluate_embeddings.py`（加下載、產生查詢、計算 embedding、計分四個子命令與 `main()`）
- Test: `tests/test_figure_eval.py`（新增 CLI 測試）

**Interfaces:**
- Consumes: Task 1 `make_screenshot`；Task 2 全部；Task 3 `cached_embeddings`、`file_sha256`、`peak_memory_mb`、兩個 embedder
- Produces:
  - `download_originals(entries: list[FigureEntry], originals: Path, client: httpx.Client) -> DownloadReport`；`DownloadReport` 有 `missing: list[str]`、`mismatched: list[str]`、`new_hashes: dict[str, str]`
  - `original_path(originals: Path, figure_id: str) -> Path | None`：找 `originals / f"{figure_id}.*"`
  - CLI：`python -m news_rag.figures.evaluate_embeddings <子命令>`，共用 `--manifest`（預設 `data/figures/eval-figures.jsonl`）與 `--originals`（預設 `.cache/figures/originals`）
    - `download [--write-sha]`
    - `queries --run-dir RUN`：寫入 `RUN/queries/<query_id>.png` 與 `RUN/queries.jsonl`
    - `embed --run-dir RUN --model {chinese-clip,qwen3-vl-embedding-2b} [--revision REV] [--max-pixels N] [--cache-dir .cache/figure-eval/embeddings]`：寫入 `RUN/embeddings/<model>.json`，內容是 `{"profile_key", "kb": {id: vec}, "queries": {qid: vec}, "seconds_per_image", "peak_memory_mb"}`；選 Qwen 時 `--revision` 必填
    - `score --run-dir RUN`：對 `RUN/embeddings/` 裡每個模型寫 `RUN/results-<model>.json`、`RUN/misses-<model>.jsonl`（門檻用 `best["all"]`），並把 Markdown 摘要表印到 stdout

下載細節：已有檔案就核對 sha256，不再發請求。沒有檔案才用 `httpx` GET，跟隨轉址，逾時 30 秒，User-Agent 用 `news-rag-figure-eval/1.0`。`Content-Type` 必須是 `image/*`，而且 Pillow 打得開，副檔名依 `Content-Type` 決定，先寫暫存檔再改名。失敗的 id 放進 `missing`，提示使用者手動放檔。清單裡 `sha256` 是空的就記到 `new_hashes`，加 `--write-sha` 時照原本順序寫回清單。有 `missing` 或 `mismatched` 時結束碼為 1。

- [ ] **Step 1：寫失敗的測試**

```python
def test_download_rejects_html_block_page(tmp_path):
    # MockTransport 回 200、Content-Type text/html → report.missing == ["a"]，目錄裡沒有檔案

def test_download_skips_existing_file_and_detects_mismatch(tmp_path):
    # 預先放檔：sha 相符 → 不發任何請求；sha 不符 → report.mismatched == ["a"]

def test_download_records_new_hash_and_writes_back(tmp_path): ...
    # sha256 為 None → new_hashes 有值；--write-sha 後 read_manifest 讀回同一個值、其他欄位與順序不變

def test_queries_lists_every_missing_original_before_writing(tmp_path, capsys):
    # 清單 3 張、缺 2 張 → 結束碼 1、stderr 同時列出兩個 id、RUN/queries 不存在

def test_queries_then_score_end_to_end(tmp_path):
    # 2 張 kb、1 張 unknown 的小清單 → queries 產生 15 張；手寫 RUN/embeddings/fake.json
    # → score 產生 results-fake.json，groups["all"]["n"] == 10
```

- [ ] **Step 2：執行測試，確認失敗**

Run: `python -m pytest tests/test_figure_eval.py -q`
Expected: 新增的 5 個測試 FAIL

- [ ] **Step 3：實作 CLI 與 `download_originals`**

- [ ] **Step 4：執行全部測試與 lint**

Run: `python -m pytest -q` 與 `python -m ruff check .`
Expected: 全部 PASS，ruff 沒有錯誤

- [ ] **Step 5：Commit**

```bash
git add news_rag/figures/evaluate_embeddings.py tests/test_figure_eval.py
git commit -m "評測 CLI 先檢查原圖齊全，避免跑到一半才發現缺圖"
```

### Task 5：整理圖片清單（需要使用者確認）

**Files:**
- Create: `data/figures/eval-figures.jsonl`

- [ ] **Step 1：整理候選清單**

從 NVIDIA、台積電、鴻海等公司新聞室與法說會簡報找圖，盡量對應 `data/news/` 已有的新聞。湊齊 KB 照片 20、圖表 20，未收錄照片 5、圖表 5。未收錄圖全部要是易混淆圖，並填 `confusable_with`。`sha256` 先留空。

- [ ] **Step 2：交給使用者確認**

列出每張圖的 id、類型、來源頁面、授權說明和選圖理由，明確說明「同意清單就是同意下載這 50 個圖檔到 `.cache/figures/originals/`」。等使用者回覆同意再繼續；使用者要換圖就改清單再問一次。

- [ ] **Step 3：下載並寫回雜湊**

Run: `python -m news_rag.figures.evaluate_embeddings download --write-sha`
Expected: 結束碼 0。結束碼為 1 時，把 `missing` 的 id 和來源頁面交給使用者手動下載，放進 `.cache/figures/originals/` 後重跑，直到結束碼 0。

- [ ] **Step 4：確認圖檔沒有進 git，再 commit 清單**

Run: `git status --short`
Expected: 只出現 `data/figures/eval-figures.jsonl`

```bash
git add data/figures/eval-figures.jsonl
git commit -m "評測圖片只記來源與雜湊，圖檔授權限新聞使用所以不進版控"
```

### Task 6：執行評測並記錄結論

**Files:**
- Modify: `requirements-news-embedding.txt`（只有在 Qwen3-VL 需要額外套件時才改）
- Modify: `docs/design-notes.md`（新增「新聞圖片以圖找 KB」一節）

- [ ] **Step 1：取得下載模型的同意**

告訴使用者：要把 `Qwen/Qwen3-VL-Embedding-2B` 下載到 `D:\models\huggingface`（BF16 權重，大小以 Hugging Face 頁面為準），等使用者同意。如果載入時提示缺套件（例如 `qwen-vl-utils`），列出套件名稱與版本，再問一次才安裝，並寫進 `requirements-news-embedding.txt`。

- [ ] **Step 2：先用 2 張圖試跑**

用暫時的小清單跑 `queries` 和 `embed --model qwen3-vl-embedding-2b --revision <下載到的 commit>`。
Expected: 成功產生向量，`peak_memory_mb` 低於 11000。記憶體不足或 bf16 失敗時，依序試 `--max-pixels 1000000`、`500000`；還是不行就停下來回報使用者，不改用雲端。

- [ ] **Step 3：正式執行**

Run（RUN 用 `.cache/figure-eval/runs/2026-12-02`）：
- `python -m news_rag.figures.evaluate_embeddings queries --run-dir RUN`
- `python -m news_rag.figures.evaluate_embeddings embed --run-dir RUN --model chinese-clip`
- `python -m news_rag.figures.evaluate_embeddings embed --run-dir RUN --model qwen3-vl-embedding-2b --revision <commit> [--max-pixels N]`（耗時長，在背景執行）
- `python -m news_rag.figures.evaluate_embeddings score --run-dir RUN`

Expected: 兩個模型的 `queries` 都有 250 筆向量，並印出摘要表。

- [ ] **Step 4：寫進 design-notes**

在 `docs/design-notes.md` 新增一節，包含：
- 兩個模型 × 照片／圖表 × 五種截圖的 Top-1 與 Top-5 表格。
- 照片、圖表、全部各自的最佳門檻，以及該門檻下的接受率與拒答率，並對照 art-rag 的目標（Top-1 ≥ 90%、拒答率 ≥ 80%）。
- 每張圖的推論秒數與尖峰記憶體。
- 易混淆圖的錯誤數。
- 註明「同批校準，未切分驗證集」。
- 結論：一個模型或兩個模型，以及照片、圖表各自的建議門檻。

文字風格比照該檔案現有章節。

- [ ] **Step 5：驗證並 commit**

Run: `python -m pytest -q` 與 `python -m ruff check .`
Expected: 全部 PASS

```bash
git add docs/design-notes.md requirements-news-embedding.txt
git commit -m "<依結論寫，例如：照片與圖表共用 Qwen3-VL-Embedding，Top-1 已達門檻>"
```
