# 移除 Streamlit 與整理本機筆記 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 移除舊版 Streamlit，將三份本機筆記移到 `docs/`，並以 Superpowers 流程取代舊的待修正清單規則。

**Architecture:** React 網頁繼續透過 FastAPI 使用共用的問答核心。CLI 仍可直接呼叫核心或經由 API。介面清理與本機筆記搬移各自驗證。

**Tech Stack:** Python、FastAPI、React、Vite、PowerShell、Git。

**Spec:** [移除舊版介面與整理本機筆記](../specs/2026-11-26-retire-streamlit-design.md)

## Global Constraints

- React、FastAPI、CLI、Gemini 與 llama.cpp 繼續提供原有功能。
- 三份筆記保留原檔名與既有 Git 忽略規則。檔案搬移在含有原筆記的本機工作區執行。
- 每次改動都啟用 Superpowers，依任務採用適用的技能並在交付前驗證。保留現有測試、lint、註解與資料更新規則。
- 使用現有測試和一次性檢查驗證清理。以下指令以 Windows PowerShell 執行，工作目錄預設為專案根目錄。

## Review Focus

- CLI 的 `--api` 仍依賴 `shared/api_client.py`。兩種 CLI 入口都應能啟動，既有 HTTP 客戶端測試應通過。
- React 的串流、文件管理與雲端／地端切換仍使用原 API。現有端點與前端建置應通過驗證。
- 舊啟動指令和專用 import 會在檔案刪除後失效。現行程式與操作說明應完全移除這些參照。
- `docs/` 有同名筆記時，搬移不得覆寫。三份筆記搬完仍可互相連結，並繼續由 Git 忽略。
- 清理規則時仍須保留現有專案規約與機密檔的忽略規則。

---

### Task 1：移除舊網頁入口

**Files**

- 刪除 `cloud_app.py`、`onperm_app.py`、`shared/app.py`、`tests/test_app.py`。
- 修改 `requirements.txt`、`README.md`、`frontend/README.md`、`docs/design-notes.md`、`api/main.py`、`api/schemas.py`、`cloud/client.py`、`shared/api_client.py`、`shared/settings.py`。
- 驗證既有 `tests/test_api.py`、`tests/test_api_client.py` 與 `tests/test_settings.py`。

**Interfaces**

- 沿用 `providers.chat_for(side)` 和 `ApiClient.ask(side, question, history, k=None)`。模式仍為 `cloud`、`onperm`。
- 保留 `POST /chat`、`POST /chat/stream`、`/documents` 與 `GET /health`。串流事件維持 `sources`、`token`、`done`、`error`。

- [x] 記錄基準。執行 `python -m pytest -q tests/test_api.py tests/test_api_client.py tests/test_settings.py`。再執行下方參照掃描，確認它能找出 `requirements.txt` 的套件與目前的啟動說明。
- [x] 移除四個 Streamlit 專用檔案。確認 `_align` 與 `_hard_breaks` 的 Python 呼叫端只在即將刪除的檔案。
- [x] 從 `requirements.txt` 移除 `streamlit==1.62.0` 與 Streamlit Cloud 部署註解。其餘套件和版本照舊。
- [x] 更新兩份 README 和 `docs/design-notes.md`。網頁啟動使用現有的 `start.ps1` 或 `uvicorn api.main:app --reload` 搭配 `npm run dev`。保留地端啟動 llama.cpp 的前提。將瀏覽器歷史、CORS、矛盾警示與換行段落改成現行 React 行為。
- [x] 清理五個 Python 模組中的過時註解與 docstring。保留設定載入順序、Gemini 延遲初始化、FastAPI 路由行為與 CLI 的 HTTP 客戶端。
- [x] 執行參照掃描。預期沒有匹配，`rg` 回傳 1。`.gitignore` 的舊機密檔保護與歷史筆記不在掃描範圍。

```powershell
rg -n -i 'streamlit|cloud_app\.py|onperm_app\.py|shared\.app|test_app\.py' README.md requirements.txt api cloud onperm shared tools tests frontend/README.md frontend/src docs/design-notes.md start.ps1 start.bat
```

- [x] 重跑三個既有測試檔。確認全部通過，包含模式選擇、SSE 事件、文件上傳刪除與 CORS。
- [x] 確認 CLI 正常啟動。執行 `'exit' | python -m tools.chat cloud` 和 `'exit' | python -m tools.chat onperm --api`。預期均顯示對應模式並以 0 結束，且無須送出模型請求。
- [x] 在 `frontend/` 依序執行 `npm run lint` 和 `npm run build`。預期兩者皆以 0 結束。

### Task 2：搬移筆記並更新工作規則

**Files**

- 搬移 `修正改動/地端改動.md`、`修正改動/檢索改動.md`、`修正改動/改動全紀錄.md` 到 `docs/` 的同名位置。
- 刪除 `修正改動/待修正清單.md` 與本機 `.obsidian/`。
- 修改 `CLAUDE.md`、`.gitignore`、`docs/design-notes.md`。

**Interfaces**

- 筆記間沿用同層 Markdown 相對連結。指向現行專案程式碼的相對連結從 `docs/` 以 `../` 起頭。
- `CLAUDE.md` 的「每次改動使用 Superpowers」規則接替原待修正清單規則。

- [x] 檢查三個來源都存在、三個目的地都不存在，並核對 `.obsidian/` 內可刪的四個設定檔為 `app.json`、`appearance.json`、`core-plugins.json`、`workspace.json`。目的地有同名檔時保留兩份內容，先核對差異再決定如何搬移。
- [x] 使用 `Move-Item -LiteralPath` 逐檔搬移三份筆記。確認各文件首次搬移後與來源的 SHA-256 相同，可在搬前、搬後各以 `Get-FileHash -Algorithm SHA256` 比對。
- [x] 保留三份筆記之間的連結。將 `docs/檢索改動.md` 中指向 `shared/`、`tools/`、`api/` 的現行連結改為 `../` 開頭。將 `docs/地端改動.md` 中已失效的歷史路徑 `onperm/chat_bot.py` 保留為程式碼文字。
- [x] 將 `CLAUDE.md` 的待修正清單章節換成 Superpowers 規則。要求每次改動開始時使用 `superpowers:using-superpowers` 選擇適用技能，並在完成前使用 `superpowers:verification-before-completion`。保留「其他」章節。
- [x] 移除 `docs/design-notes.md` 指向舊清單的文字及 `.gitignore` 裡專屬清單的註解和規則。保留三條筆記忽略規則，以及 `.env`、`.streamlit/secrets.toml` 和 `.obsidian/` 的忽略規則。
- [x] 使用 `Remove-Item -LiteralPath` 逐一刪除已核對的四個 Obsidian 設定檔與待修正清單。檢查目錄為空，再移除 `.obsidian/` 和 `修正改動/`。
- [x] 執行下方檢查。預期新位置皆為 `True`、兩個舊目錄皆為 `False`、Git 列出三條匹配的忽略規則，且程式規約及專案設計說明已無舊清單參照。逐一確認三份筆記的相對連結都指向存在的檔案。

```powershell
Test-Path -LiteralPath 'docs/地端改動.md','docs/檢索改動.md','docs/改動全紀錄.md'
Test-Path -LiteralPath '.obsidian','修正改動'
git check-ignore -v -- 'docs/地端改動.md' 'docs/檢索改動.md' 'docs/改動全紀錄.md'
rg -n '待修正清單' CLAUDE.md docs/design-notes.md .gitignore
```

### 交付驗證

- [x] 在專案根目錄執行 `python -m pytest -q` 與 `python -m ruff check .`。在 `frontend/` 執行 `npm run lint` 和 `npm run build`。四個指令均應以 0 結束。
- [x] 執行 `git diff --check` 和 `git status --short --untracked-files=all`。確認工作差異只涵蓋本計畫列出的檔案與方案文件，並向使用者回報四項驗證及筆記實際所在位置。

## 執行結果

- 基準掃描找到舊入口和套件參照。沙箱中的 Python 基準測試卡在 Windows 建立本機 socket，後續改在允許本機 socket 的執行環境驗證。
- 68 項重點測試與 290 項完整測試通過。Ruff、前端 lint 和 build、CLI 啟動與筆記連結檢查均通過。
- 在原工作區執行，以搬移未納入 Git 的筆記。獨立審查未發現需修正的問題。
