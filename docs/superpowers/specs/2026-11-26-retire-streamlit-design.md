# 移除舊版介面與整理本機筆記

## 目標

移除雲端與地端的 Streamlit 介面，讓 React 成為網頁入口。整理 Obsidian 本機檔案，並將每次改動的工作規則改為使用 Superpowers。

## 方案

- 刪除 Obsidian 設定與全部開發筆記，能一次清空本機資料，但會失去歷史紀錄與檢索分析。
- 刪除 Obsidian 設定與舊的待修正清單，將三份開發筆記原名移到 `docs/`。使用者指定採用這個方向，以保留筆記內容及彼此的連結。

## 改動範圍

- 移除 `cloud_app.py`、`onperm_app.py`、`shared/app.py`、`tests/test_app.py` 和 Streamlit 執行期依賴。清理啟動說明、設計文件與現行程式註解。React、FastAPI、CLI、Gemini 與 llama.cpp 繼續提供原有功能。
- 移除本機 `.obsidian/` 與 `修正改動/待修正清單.md`。將 `地端改動.md`、`檢索改動.md` 和 `改動全紀錄.md` 移到 `docs/`，修正搬移後的相對連結。沿用三份筆記目前的 Git 忽略設定。若 `修正改動/` 清空，再移除空目錄。
- 將 `CLAUDE.md` 的待修正清單規則改為每次改動都啟用 Superpowers，依任務採用適用的技能並在交付前驗證。保留現有測試、lint、註解與資料更新規則。

## 驗證

執行 Python 測試與 Ruff，以及前端 lint 和 build。檢查三份筆記及實際存在的連結目標，並確認現行入口與依賴已移除 Streamlit。
