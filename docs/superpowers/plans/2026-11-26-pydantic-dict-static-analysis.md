# Pydantic v1 → v2 靜態分析 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 給定一個 Python 檔，找出可確認呼叫的是 Pydantic `BaseModel.dict()` 的位置，並說明判斷依據。

**Architecture:** `upgrade_analyzer/scan.py` 解析原始碼並輸出命中結果。`python -m upgrade_analyzer` 讀取檔案，以 JSON 輸出結果，供人工核對及後續文件檢索使用。

**Tech Stack:** Python 3.13、`ast`、`argparse`、`tokenize`、`dataclasses`、pytest、Ruff。

**Spec:** [本計畫的實作規格](#實作規格)

## Global Constraints

- 第一版輸入一個 `.py` 檔，升級情境固定為 `pydantic` v1 → v2，規則固定為 `pydantic.BaseModel.dict`。
- 在本機用標準函式庫解析原始碼。被掃描檔中的 import 只作為分析資料，掃描過程不匯入或執行該檔。
- 以解析得到的名稱綁定證據決定命中。無法判定接收物件時略過該呼叫。
- 套件與版本、API 完整名稱和位置都要能從 JSON 直接取得。官方文件檢索和建議生成排在後續里程碑。
- 實作時依 `superpowers:test-driven-development` 與 `tdd-crap` 執行 Red、Green、Refactor。註解與 commit 訊息用中文，註解寫判斷理由。

## Review Focus

- import 別名、模型類別名或實例變數被後續指派覆蓋時，只對覆蓋前可確認的呼叫報警。方法被指派覆蓋時同樣保守處理。由 `test_scan_discards_rebound_names` 驗證。
- 遇到條件式等尚未支援的控制流程時，控制流程之後的呼叫須重新建立證據。由 `test_scan_requires_fresh_bindings_after_branch` 驗證。
- 函式內的同名變數屬於另一作用域。由 `test_scan_skips_function_bodies` 驗證。
- Python 檔的編碼宣告與中文路徑可正常讀取和輸出。由 `test_main_reads_declared_encoding` 驗證。
- 缺檔或 Python 語法無法解析時，CLI 回傳 `2` 並向 stderr 輸出檔名與原因。由 `test_main_reports_input_error` 驗證。

## 實作規格

### 分析邊界

依原始碼順序檢查模組最外層的語句。接受 `from pydantic import BaseModel` 和 `import pydantic` 的原名或 `as` 別名。模型須直接繼承已解析的 `BaseModel`，基底只有一個，類別無裝飾器或類別關鍵字參數，類別本體限 `pass`、docstring 和一般具名型別欄位。宣告 `dict` 欄位或覆寫 `dict()` 的類別不在這個集合內。

透過 `user = User(...)` 辨識實例。只在單一名稱賦值的右側或獨立語句本身是 `user.dict(...)` 時報警。賦值先檢查右側，再更新左側綁定。同一名稱被 import、類別、函式定義或賦值覆蓋時，先清除該名稱的既有綁定。掃描器略過函式與類別內部的呼叫。遇到 `if`、`try`、`for`、`del`、萬用字元匯入或其他未支援的語句時清空追蹤資訊，後續語句仍可建立新證據。清空條件包含屬性賦值，例如 `user.dict = custom`，因為這會改變方法的來源。這個範圍容許漏報跨檔呼叫、函式內呼叫和巢狀運算式。

`dict()` 在 Pydantic v2 的分類為棄用，官方替代方法是 `model_dump()`。[Pydantic 遷移指南](https://docs.pydantic.dev/latest/migration/#changes-to-pydanticbasemodel)

### CLI 契約

`python -m upgrade_analyzer <file.py>` 接收一個路徑參數。成功時退出碼為 `0`，stdout 輸出一個 JSON 物件，stderr 為空。成功掃描且零命中時，`findings` 為 `[]`。`path` 保留使用者傳入的字串，`line` 為呼叫所在的 1 起算行號，多筆命中依原始碼順序輸出。

```json
{
  "path": "sample.py",
  "package": "pydantic",
  "from_version": "1",
  "to_version": "2",
  "findings": [
    {"line": 5, "symbol": "pydantic.BaseModel.dict", "receiver": "user", "model": "User"}
  ]
}
```

路徑缺少 `.py` 副檔名（大小寫皆可）、檔案不存在、無法讀取、無法解碼或語法錯誤時，退出碼為 `2`，stdout 為空，stderr 顯示檔名及原因。語法錯誤有行號時一併顯示。路徑參數缺少或多給時沿用 `argparse` 的用法提示與退出碼。

### 檔案分工

| 路徑 | 職責 |
| --- | --- |
| `upgrade_analyzer/__init__.py` | 套件入口標記 |
| `upgrade_analyzer/scan.py` | 解析來源、追蹤名稱綁定並回傳規則命中 |
| `upgrade_analyzer/__main__.py` | 解析參數、讀檔、輸出 JSON 並處理輸入錯誤 |
| `tests/test_upgrade_scan.py` | 靜態規則的命中、誤報與作用域驗收 |
| `tests/test_upgrade_cli.py` | CLI 的資料格式、原始碼編碼及退出碼驗收 |
| `README.md` | 在安裝段之後補一段 CLI 用法與第一版涵蓋範圍 |

### Task 1　辨識 `BaseModel.dict()` 呼叫

**Files** `upgrade_analyzer/__init__.py`、`upgrade_analyzer/scan.py`、`tests/test_upgrade_scan.py`。

**Interfaces** `scan_source(source: str, *, filename: str = "<source>") -> list[Finding]`。`Finding` 為 frozen dataclass，欄位為 `line: int`、`symbol: str`、`receiver: str`、`model: str`。語法錯誤由 `ast.parse(source, filename=filename)` 回報。

- [x] **定義正例與反例。** 下表每列為一個測試函式，帶多個案例的測試用 `pytest.mark.parametrize`。每個 `｜` 代表換行，函式和類別本體按 Python 語法縮排。以 `assert scan_source(source) == expected` 比對完整結果。表中的 `hit(n)` 代表 `[Finding(n, "pydantic.BaseModel.dict", "user", "User")]`。

| 測試名稱 | 來源 | 預期 |
| --- | --- | --- |
| `test_scan_resolves_import_and_model` | `from pydantic import BaseModel as BM ｜ class User(BM): ｜     name: str ｜ user = User(name="Ada") ｜ user.dict()`。另測 `from pydantic import BaseModel` 搭配 `class User(BaseModel)`、`import pydantic` 搭配 `class User(pydantic.BaseModel)`、`import pydantic as pd` 搭配 `class User(pd.BaseModel)`，其餘三行相同 | `hit(5)` |
| `test_scan_ignores_unrelated_dict_calls` | `class Other: ｜     def dict(self): return {} ｜ obj = Other() ｜ obj.dict() ｜ dict() ｜ unknown.dict()` | `[]` |
| `test_scan_ignores_overridden_method` | `from pydantic import BaseModel ｜ class User(BaseModel): ｜     def dict(self): return {} ｜ user = User() ｜ user.dict()` | `[]` |
| `test_scan_discards_rebound_names` | 以第一列使用 `BM` 的正例開頭。四個案例分別追加 `user = factory()`、`User = factory ｜ user = User()`、`BM = factory ｜ class User(BM): pass ｜ user = User()`、`user.dict = custom`。各案例最後一行再加 `user.dict()` | `hit(5)` |
| `test_scan_requires_fresh_bindings_after_branch` | 以第一列的正例開頭，接 `if flag: ｜     user = factory() ｜ user.dict()`，然後完整重複第一列的五行 | 第 5、13 行各一筆，欄位同 `hit(n)` |
| `test_scan_skips_function_bodies` | 以第一列的正例開頭，接 `def show(user): ｜     user.dict() ｜ result = user.dict()`。最後一行放回模組作用域 | 第 5、8 行各一筆，欄位同 `hit(n)` |

- [x] **執行 Red。** 建立套件及 `Finding`，讓 `scan_source` 先能解析並回傳空清單。執行 `python -m pytest -q tests/test_upgrade_scan.py`。預期正例的結果斷言因缺少命中而失敗，pytest 能正常收集測試。
- [x] **實作分析器。** 在 `scan.py` 依語法樹節點區分 import、類別定義、函式定義、賦值與獨立呼叫。有綁定時分別記錄原始 import、模型類別、實例與其模型名。依前述規則更新或清除綁定。遇到合格的 `Call(Attribute(Name(...), "dict"))` 時用該 `Call.lineno` 建立 `Finding`。
- [x] **執行 Green。** 再跑 `python -m pytest -q tests/test_upgrade_scan.py`，預期全部通過。整理綁定與呼叫判定的職責後再跑同一條指令。
- [x] **提交分析器。** `git add upgrade_analyzer/__init__.py upgrade_analyzer/scan.py tests/test_upgrade_scan.py`，再執行 `git commit -m "新增 Pydantic 舊版方法的靜態分析"`。

### Task 2　提供單檔 CLI

**Files** `upgrade_analyzer/__main__.py`、`tests/test_upgrade_cli.py`、`README.md`。

**Interfaces** 呼叫 Task 1 的 `scan_source`。提供 `main(argv: list[str] | None = None) -> int`，模組入口用 `raise SystemExit(main())`，CLI 的退出碼及 JSON 欄位依本計畫契約。

- [x] **定義 CLI 測試。** 用 `tmp_path` 建立檔案，用 `capsys` 檢查兩個輸出串流。每個測試直接呼叫 `main([str(path)])`，讓品質檢查可量到 CLI 的函式。

| 測試名稱 | 輸入 | 必要斷言 |
| --- | --- | --- |
| `test_main_emits_findings_as_json` | `sample.py` 使用 Task 1 的第一個正例，最後加 `raise RuntimeError("掃描器不可執行來源檔")` | `assert result == 0`、`assert captured.err == ""`、`assert json.loads(captured.out) == expected`。`expected` 使用 CLI 契約的完整物件，`path` 改為 `str(path)` |
| `test_main_emits_empty_findings` | `empty.py` 內容 `dict()` | `assert result == 0`、`assert captured.err == ""`、`assert json.loads(captured.out)["findings"] == []` |
| `test_main_reads_declared_encoding` | `模型.py` 加上 `# coding: cp950` 編碼宣告，以 CP950 寫入正例，將模型改名為 `使用者` | `assert result == 0`、`assert report["path"] == str(path)`、`assert report["findings"][0]["model"] == "使用者"`、`assert report["findings"][0]["line"] == 6` |
| `test_main_reports_input_error` | 參數化涵蓋未建立的 `missing.py`、內容 `def broken(:` 的 `broken.py`、內容 `b"\xff"` 的 `encoding.py`、已有內容的 `wrong.txt` | 每案 `assert result == 2`、`assert captured.out == ""`、`assert path.name in captured.err`。原因依序斷言含 `讀取失敗`、`語法錯誤` 及 `第 1 行`、`編碼錯誤`、`副檔名必須是 .py` |

- [x] **執行 Red。** 建立可匯入的 `main`，先回傳 `0`。執行 `python -m pytest -q tests/test_upgrade_cli.py`。預期輸出或退出碼斷言失敗，pytest 能正常收集測試。
- [x] **實作 CLI。** 使用 `argparse` 接收原始路徑字串，用 `Path` 驗證副檔名，以 `tokenize.open` 讀取編碼宣告，再呼叫 `scan_source`。讀檔階段若 `tokenize.open` 因無效編碼宣告或首行無法解碼而拋出 `SyntaxError`，回報 `編碼錯誤`。解析階段的 `SyntaxError` 回報 `語法錯誤`。以 `dataclasses.asdict` 序列化命中。README 補上 CLI 指令、一筆輸出，以及同檔頂層的支援範圍。
- [x] **執行 Green 與交付驗證。** 跑 `python -m pytest -q tests/test_upgrade_scan.py tests/test_upgrade_cli.py` 與 `python -m upgrade_analyzer --help`，預期測試全過且入口顯示單一檔案參數。再執行下列品質與全專案檢查，讀取結果後記錄任何失敗或未量到的函式。

```powershell
python "$env:USERPROFILE/.agents/skills/tdd-crap/scripts/quality.py" --source upgrade_analyzer -- tests/test_upgrade_scan.py tests/test_upgrade_cli.py
python -m pytest -q
python -m ruff check .
npm --prefix frontend run lint
npm --prefix frontend run build
```

品質報告位於 `.quality/report.json`。預期每個受檢函式的敘述覆蓋率至少 80%、循環複雜度至多 10、CRAP 至多 30，其餘四項專案檢查退出碼皆為 `0`。

- [x] **提交 CLI。** `git add upgrade_analyzer/__main__.py tests/test_upgrade_cli.py README.md`，再執行 `git commit -m "提供單檔套件升級掃描命令"`。

## 里程碑之後

選一個實際的 Pydantic v2 升級 PR，在改動前的版本掃描有遷移變更的檔案。先人工標記真正替換 `BaseModel.dict()` 的位置，再比對命中、誤報和漏報。用漏報情況決定優先擴充函式內或跨檔追蹤，或新增另一條遷移規則。接上文件檢索時，以現有輸出的套件、版本和 `symbol` 組成查詢。

## 執行紀錄

- Native 在獨立專案的 `codex/pydantic-dict-static-analysis` 分支執行。Task 2 消費 Task 1 的 `scan_source` 與 `Finding`，欄位和版本契約一致。
- Task 1 的 Red 確認缺少命中會失敗，Green 時 15 項測試通過，提交 `1d7bd5c`。Task 2 的 Red 確認缺少 JSON 和退出碼會失敗，Green 時 7 項 CLI 測試通過。
- 獨立審查確認三項邊界問題，皆重現 Red 後修正。遇到頂層求值範圍的 `:=` 清空綁定，代價是略過該語句的潛在命中。非文字編碼回報編碼錯誤。掃描來源的 `SyntaxWarning` 不寫入 CLI 的成功輸出串流。
- 品質工具安裝在暫存目錄。`.quality/report.json` 記錄 29 項功能測試通過，10 個受檢函式的敘述覆蓋率為 100%，最高循環複雜度 10、最高 CRAP 10。
