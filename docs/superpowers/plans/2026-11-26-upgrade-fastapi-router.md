# 套件升級掃描 FastAPI Router Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 讓使用者從 React 選取一個 Python 檔，透過 FastAPI 取得 Pydantic v1 → v2 的靜態掃描結果，並定義後續遷移文件檢索的接點。

**Architecture:** 現有 FastAPI app 掛載一個 `/upgrade` Router。`POST /upgrade/scan` 設定 HTTP 契約並呼叫 CLI 共用的 `scan_source()`。React 用既有 API client 送 JSON、顯示命中與錯誤，後續由同一 Router 的 `/explain` 接上官方文件語料。

**Tech Stack:** Python 3.13、FastAPI、Pydantic、pytest、React、TypeScript、Vite、Ruff、oxlint。

**Spec:** [本計畫的實作規格](#實作規格)承接[已完成的靜態分析規格](2026-11-26-pydantic-dict-static-analysis.md#實作規格)。

## Global Constraints

- 第一個里程碑接收單一 `.py` 檔，支援 Pydantic v1 → v2 的 `BaseModel.dict()` 規則與現有掃描器的同檔頂層範圍。多檔彙整與跨檔解析另立里程碑。
- `filename` 是顯示名稱與語法錯誤定位資訊。伺服器從 JSON 的 `source` 取原始碼，掃描僅在記憶體進行。職缺 PDF 上傳與索引維持現有流程。
- 由現有 `api.main:app` 提供 HTTP 入口。升級 Router 只負責傳輸與錯誤對應，掃描器維持 CLI 和 API 共用。
- 註解和 commit 訊息用中文。後端依 `superpowers:test-driven-development` 與 `tdd-crap` 驗證。前端用既有 lint、build 和瀏覽器驗收。

## Review Focus

- 同名自訂 `.dict()` 必須經由真正的 HTTP 端點驗證為零誤報。見 `test_scan_reports_only_pydantic_call`。
- 可成功解析但沒有命中的程式碼回 `200` 和空清單。見 `test_scan_reports_empty_findings`。
- 語法錯誤要有可顯示的行號與訊息。見 `test_scan_reports_syntax_error` 及前端驗收。
- API 拒絕路徑式檔名、非 Python 副檔名與超限的原始碼。見 `test_scan_rejects_invalid_payload`。
- 換檔、無效編碼或連線失敗時，畫面只顯示本次掃描的狀態。見前端瀏覽器驗收。

## 實作規格

### API 契約

`POST /upgrade/scan` 接收 `application/json`，欄位為 `filename` 和 `source`。`filename` 為單一檔名，最多 255 字元，接受 `.py` 大小寫變體，禁止 `/`、反斜線和控制字元。`source` 為 Python 原始碼字串，最多 `262_144` 字元，空字串可以成功掃描。此限制施加在 JSON 欄位上。

```json
{
  "filename": "users.py",
  "source": "from pydantic import BaseModel as BM\nclass User(BM):\n    name: str\nuser = User(name='Ada')\nuser.dict()\n"
}
```

成功回 `200`。`line` 從 1 起算，`findings` 依掃描器回傳順序排列。零命中時 `findings` 為 `[]`。

```json
{
  "filename": "users.py",
  "package": "pydantic",
  "from_version": "1",
  "to_version": "2",
  "findings": [
    {"line": 5, "symbol": "pydantic.BaseModel.dict", "receiver": "user", "model": "User"}
  ]
}
```

請求欄位不合法時使用 FastAPI 預設的 `422` 欄位錯誤。`scan_source()` 拋出 `SyntaxError` 時回 `422`，採用下列規格。Python 未提供行號時，`line` 為 `null`。

```json
{
  "detail": {"code": "invalid_python", "line": 1, "message": "invalid syntax"}
}
```

### 前端流程

在現有 React app 加入「升級掃描」入口，沿用現有樣式與 API 來源設定。掃描畫面提供一個檔案選擇欄和「掃描」按鈕。使用者選檔後才可送出，前端接受大小上限為 `256 KiB` 的 UTF-8 `.py` 檔，透過嚴格 UTF-8 解碼在瀏覽器讀取文字。原始碼與檔名一起送給 API。

送出期間停用換檔和再次送出。選新檔或重掃時清除上次的結果和錯誤。成功時用清單顯示 `檔名:行號`、完整 API 名稱和實例／類別的判斷依據，零命中顯示「未發現此遷移規則的命中」。語法錯誤有行號時顯示第幾行，讀檔失敗與連線失敗顯示可辨別的錯誤訊息。

### 檔案分工

| 路徑 | 職責 |
| --- | --- |
| `api/routers/__init__.py`、`api/routers/upgrade.py` | `/upgrade` Router、HTTP 掃描端點與語法錯誤對應 |
| `api/main.py` | 掛載 `upgrade.router` |
| `api/schemas.py` | 掃描請求、命中及成功回應模型 |
| `upgrade_analyzer/scan.py` | 既有掃描核心，由 Router 直接呼叫 |
| `tests/test_upgrade_api.py` | 經 `api.main:app` 驗證 HTTP 契約 |
| `frontend/src/api.ts` | 加入掃描型別與 `scanUpgrade`，讀取結構化錯誤 |
| `frontend/src/components/UpgradeScan.tsx`、`frontend/src/App.tsx` | 單檔掃描畫面和導覽入口 |

### Task 1　交付 FastAPI 掃描端點

**Interfaces** `ScanRequest(filename: str, source: str)`、`ScanFinding(line: int, symbol: str, receiver: str, model: str)`、`ScanResponse(filename: str, package: Literal["pydantic"], from_version: Literal["1"], to_version: Literal["2"], findings: list[ScanFinding])`。Router 呼叫 `scan_source(req.source, filename=req.filename)`。

- [x] **定義 HTTP 測試。** 在 `tests/test_upgrade_api.py` 用 `TestClient(app)`，向真正掛載的路由送 JSON。用下表的回應核對規格。

| 測試 | 輸入 | 必要斷言 |
| --- | --- | --- |
| `test_scan_reports_only_pydantic_call` | 成功範例的 5 行之後加上 `class Other:`、縮排的 `def dict(self): return {}`、`other = Other()`、`other.dict()` | `assert response.status_code == 200`，整個 JSON 等於成功範例且只有第 5 行 |
| `test_scan_reports_empty_findings` | `source="dict()\n"` 與 `source=""` | `assert response.status_code == 200`、`assert response.json()["findings"] == []` |
| `test_scan_reports_syntax_error` | `filename="broken.py"`、`source="def broken(:"` | `assert response.status_code == 422`，`detail.code` 為 `invalid_python`、`detail.line` 為 `1`、`detail.message` 有內容 |
| `test_scan_rejects_invalid_payload` | `sub/users.py`、`sub\\users.py`、`users.txt`、`"x" * 262_145`，每案僅改動一個欄位 | `assert response.status_code == 422`，`detail` 中有對應的 `filename` 或 `source` 欄位錯誤 |
| `test_scan_accepts_uppercase_suffix` | `filename="USERS.PY"`，`source` 用成功範例 | 回 `200` 且 `response.json()["filename"] == "USERS.PY"` |

- [x] **執行 Red。** `python -m pytest -q tests/test_upgrade_api.py` 應正常收集測試。端點尚未掛載時，各案例會收到 `404`。
- [x] **實作並掛載 Router。** 在 `api/schemas.py` 用 Pydantic 欄位約束實作請求與回應模型。以 `APIRouter(prefix="/upgrade", tags=["upgrade"])` 建立 Router，宣告同步 `@router.post("/scan", response_model=ScanResponse)`，轉換 `Finding` 欄位並捕捉 `SyntaxError`。由 `api/main.py` 執行 `app.include_router(upgrade.router)`。
- [x] **執行 Green。** 在可建立本機 socket 的環境跑 `python -m pytest -q tests/test_upgrade_api.py tests/test_upgrade_scan.py tests/test_upgrade_cli.py` 與 `python -m ruff check .`，預期皆通過。以 `python "$env:USERPROFILE/.agents/skills/tdd-crap/scripts/quality.py" --source api/routers -- tests/test_upgrade_api.py` 檢查新增 Router 的函式，記錄 `.quality/report.json` 的結果。
- [x] **提交後端。** 提交 `api/main.py`、`api/schemas.py`、`api/routers/` 與 `tests/test_upgrade_api.py`，訊息用「新增套件升級掃描路由」。

### Task 2　交付瀏覽器單檔掃描

**Interfaces** `scanUpgrade(req: ScanRequest): Promise<ScanResponse>`。TypeScript 欄名與 Task 1 完全一致。`UpgradeScan` 管理所選 `File`、送出狀態、結果與錯誤。

- [x] **接上 API client。** 在 `frontend/src/api.ts` 用既有 `request` 向 `/upgrade/scan` 送 JSON。在 `detailOf` 加入 `invalid_python` 的錯誤格式化，`line` 有值時顯示「第 N 行」及 `message`，同時沿用原本的欄位錯誤與字串錯誤處理。
- [x] **實作掃描畫面。** 在 `UpgradeScan.tsx` 用單一 `input type="file"` 選檔，以 `file.size` 與副檔名驗證後，使用 `new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer())` 讀文字。送出後依前端流程渲染狀態。由 `App.tsx` 提供模式切換並沿用既有職缺頁作為預設畫面。
- [x] **跑瀏覽器驗收。** 啟動現有 FastAPI 與 Vite，從預設畫面進入「升級掃描」。選 UTF-8 `.py` 並送出，應看到 `users.py:5` 和 `pydantic.BaseModel.dict`。再選只有 `dict()` 的檔案，確認舊清單消失且顯示零命中。以 `def broken(:` 和非 UTF-8 檔驗證錯誤訊息，並確認後端無法連線時畫面能重試。切回職缺查詢確認原入口可用。
- [x] **執行交付檢查。** 從根目錄執行 `python -m pytest -q`、`python -m ruff check .`、`npm --prefix frontend run lint`、`npm --prefix frontend run build`。檢查 `/docs` 的 `upgrade` 標籤與 `/upgrade/scan` 請求及回應模型，記錄自動測試和瀏覽器驗收結果。
- [x] **提交前端。** 提交前端變更，訊息用「加入單檔套件升級掃描介面」。

## 後續里程碑　接入遷移文件檢索

保留 `POST /upgrade/scan` 作為掃描入口。在同一個 `/upgrade` Router 加 `POST /upgrade/explain`，每次解釋使用者選中的一筆命中。前端帶入 `package`、`from_version`、`to_version`、`filename`、`finding`，以及命中行附近的 `code_excerpt` 和 `excerpt_start_line`。掃描結果可立即顯示，解釋請求可以獨立重試。

先用 Pydantic 官方遷移指南建立專用語料。每個 chunk 保留套件、版本區間、完整 API 名稱、章節標題和來源 URL。先用套件、版本與 `symbol` 定位文件，再於需要時用向量相似度排序。生成端接收命中證據、程式碼片段與已找到的文件，回傳修改建議與可點擊的引用。[Pydantic 官方遷移指南](https://docs.pydantic.dev/latest/migration/#changes-to-pydanticbasemodel)

驗收時用 `pydantic.BaseModel.dict` 確認官方段落有提到 `model_dump()`，並用同名 API 或其他版本的文件檢查檢索範圍。用測試替身驗證查無文件、模型失敗時的回應及重試行為。這個里程碑的實作計畫以遷移語料的實際切分與檢索結果為基礎。

## 執行紀錄

- Native 沿用 `codex/pydantic-dict-static-analysis` 本機分支。Task 1 的九個 Red 案例收到預期的 `404`，掛載後轉為通過，提交 `bd00aa3`。Task 2 依同一組欄名完成 React API client 和選檔畫面。
- 獨立審查發現切換頁面會清掉未送出的職缺草稿，以及檔名規則在 JavaScript 的 OpenAPI 消費端無法編譯。重現後保留職缺元件狀態並改用相容的副檔名表示法。檔名也補驗證 C1 控制字元。
- 完整 Python 測試 329 項通過，Ruff、前端 lint 與 build 通過。Router 的品質驗證涵蓋 10 項 HTTP 測試，受檢函式敘述覆蓋率 100%，循環複雜度與 CRAP 均為 3。
- 本機 FastAPI、Vite 與無頭 Edge 驗證了掃描命中、換檔、零命中、編碼與語法錯誤、檔案大小、連線失敗重試、窄畫面、職缺草稿保留及 OpenAPI 契約。
