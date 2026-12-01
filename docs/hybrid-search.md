# 混合檢索與新聞問答

## 建立向量索引

預設使用本機 [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) 模型目錄（dense 向量取 [CLS]、1,024 維、查詢與文件都不加前綴）。也可改用 [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)：設定 `NEWS_EMBED_MODEL_FAMILY=e5`，命令列加 `--model-family e5`。e5 建索引快很多，適合先做實驗；兩者的比較見[設計說明](design-notes.md#問答評測)。

```powershell
python -m pip install -r requirements-news-embedding.txt
$env:NEWS_EMBED_MODEL_DIR = 'D:/models/path/to/local/bge-m3-snapshot'
python -m news_rag.embeddings --db data/ai-news.sqlite3 --model-dir $env:NEWS_EMBED_MODEL_DIR
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

模型種類決定查詢前綴、池化方式與相似度門檻（bge-m3 為 0.45，e5 為 0.82），寫進索引的 profile 名稱。種類與索引不一致時視為索引缺失、退回全文搜尋，不會混用。bge-m3 約需 2 GB 記憶體，CPU 上每次查詢編碼約 0.16 秒，正文索引約 4,000 段時重建約需 1 小時；有 CUDA 版 PyTorch 時自動改用 GPU。

## 何時退回全文搜尋

預設建置正文向量，有正文時以片段檢索，缺正文時使用標題與摘要。舊版向量索引及匯入或補錄後過期的索引，都會先退回關鍵字搜尋，直到重建。關鍵字搜尋使用標題、摘要與別名。更換本機模型目錄或更新權重時重建索引並重啟 API。首頁顯示本次使用的是混合檢索或全文搜尋。

向量以 float32 存在同一個 SQLite，相似度由 [sqlite-vec](https://github.com/asg017/sqlite-vec) 在資料庫內計算（`requirements-news-embedding.txt` 已包含）。未安裝 sqlite-vec，或資料庫裡還是舊版 JSON 格式的向量時，會退回全文搜尋；更新後請重建一次索引。

## 回答模式與選用功能

預設以本機證據模式呈現命中的正文片段，沒有正文命中時顯示摘要，時間軸沿用各來源摘要。若要用模型寫回答，設定 `NEWS_CHAT_URL`（相容 Chat Completions 的完整端點）、`NEWS_CHAT_MODEL`，以及端點要求的 `NEWS_CHAT_API_KEY`。設定範例見 [.env.example](../.env.example)。

新聞內容問答可分別設定 `NEWS_EXACT_SEC_FILING=true` 及 `NEWS_CITATION_EVIDENCE=true`，兩者預設停用。前者在能辨識唯一發行人、完整表單及申報日時比對 SEC 欄位。後者用同一向量模型比較正文與摘要，並標示回應使用的證據類型。試用前沿用上方的正文建置指令，再以相同資料庫、權重加上 `--strategy summary` 建立摘要索引。任一索引不可用時沿用現有降級方式。離線比較步驟見[新聞引文實作計畫](superpowers/plans/2026-11-29-news-citation-evidence.md#離線執行)。

## 固定題組

```powershell
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval.jsonl --snapshot-date 2026-11-27
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR
```

要用相同語料與模型比較摘要和正文向量，先照上節建立預設正文索引，再另外建立摘要索引：

```powershell
python -m news_rag.embeddings --db data/ai-news.sqlite3 --model-dir $env:NEWS_EMBED_MODEL_DIR --strategy summary
python -m news_rag.evaluate --db data/ai-news.sqlite3 --questions data/news/eval-body.jsonl --snapshot-date 2026-11-27 --model-dir $env:NEWS_EMBED_MODEL_DIR --compare-body
```

- 黃仁勳人事案例應列出 11 月 11 日離任與 11 月 22 日復職，並分別引用 11 月 12 日及 11 月 23 日公開的資訊。查詢截至 11 月 20 日的代理 CEO 時，證據應指向 Colette Kress。
- Vera Rubin 案例應找得到台灣系統與晶片供應鏈的來源，並依引用區分平台宣布、量產與批量出貨的說法。
