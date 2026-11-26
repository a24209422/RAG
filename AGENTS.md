# CLAUDE.md

專案本身的說明分兩份：`README.md` 是架構總覽與怎麼跑，
`docs/design-notes.md` 是為什麼這樣切與踩過的坑。這一份只記
「在這個 repo 工作時一定要遵守的規矩」。

## 每次改動使用 Superpowers

- 開始任何專案改動前，使用 `superpowers:using-superpowers`，依任務選用適用的技能並執行其流程。
- 交付前使用 `superpowers:verification-before-completion`，執行適用的驗證並回報結果。

## 其他

- 註解與 commit 訊息用中文，跟現有的檔案一致；寫「為什麼」不要寫「做了什麼」。
- 改完跑 `python -m pytest -q` 與 `python -m ruff check .`；前端跑
  `npm run lint` 與 `npm run build`（在 `frontend/`）。pre-commit 也會擋。
- `shared/facets.py` 的分類規則改了之後，已經存起來的 facets 不會自己更新，
  要跑 `python -m tools.refacet`（jobs.json、兩個索引檔、登記簿都要）。
