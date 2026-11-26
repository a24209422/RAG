# onperm/rag.py（地端版檢索）
from functools import lru_cache

from shared.retriever import BaseRetriever
from shared.settings import settings

# 查詢與文件要不要加前綴區分，是各家自己的慣例：Gemini 用 task_type 參數，
# e5 用 "query: " / "passage: "，bge-m3 兩邊都不加（它訓練時就沒有前綴，
# 硬加反而是在向量裡塞雜訊）。
#
# 空字串留著這張表而不是直接拿掉，是為了保住 embed() 那行 `_PREFIX[task_type]`
# 的防呆：task_type 打錯字會當場 KeyError，不會默默算出一個沒人發現的爛向量。
_PREFIX = {"RETRIEVAL_QUERY": "", "RETRIEVAL_DOCUMENT": ""}


@lru_cache(maxsize=2)
def load_embedder(name):
    """載入 SentenceTransformer，依模型名快取。

    快取是因為載入很貴（第一次還要下載約 2.3GB），不是因為需要全域狀態——
    所以做成「帶參數的函式 + lru_cache」而不是模組層的 _EMBEDDER：
    要比較兩個 embedding 模型時各拿各的，不會互相覆蓋。

    import 也擺在函式裡：sentence_transformers 光是 import 就要 25 秒
    （實測），而 import onperm.rag 的人不一定要用到模型——測試、
    probe_threshold 挑另一邊、providers 只是被載入，都不該付這個成本。
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


class OnpremRetriever(BaseRetriever):
    # 0.51 是真的能擋離題的門檻，不再只是下限——這是換掉 embedding 模型換來的。
    #
    # e5-small 時代這個值是 0.82，而且只當下限用：量出來的間隙只有 0.003 寬，
    # 離題問句「推薦一家餐廳」0.863 跟正常問句「耐能智慧在徵什麼人」0.866
    # 幾乎貼在一起，門檻放哪裡都會誤殺。當時把原因歸給統計——候選塊從 5 個
    # 變成 140 個，雜訊的最大值被推高——**那個解釋是錯的，或至少不完整**。
    #
    # 用同樣的 140 塊、同樣那 15 個問句換模型重量，證據就翻了：
    #     e5-small  離題 0.819~0.863  正常 0.866~0.908  間隙 +0.003  穩定 7.7x
    #     e5-base   離題 0.810~0.842  正常 0.829~0.892  間隙 -0.013  穩定 ∞（重疊）
    #     bge-m3    離題 0.379~0.460  正常 0.552~0.709  間隙 +0.092  穩定 1.1x
    # 候選數三組都一樣是 140，所以差別來自模型不是統計。真正的病因是 e5 家族
    # 把中文的相似度全擠在 0.8 上下（全距 0.089），bge-m3 攤在 0.38~0.71
    # （全距 0.33，散開 3.7 倍）。同家族換大一號（e5-base）反而更糟，
    # 兩群直接重疊——所以這不是「模型大小」的問題。
    #
    # 0.092 這個間隙跟雲端 Gemini 一樣寬，穩定性 1.1x 還比雲端的 1.4x 更穩。
    # 實際差別：「推薦一家餐廳」現在是 0.454，被門檻擋掉 → 撈回 0 筆 →
    # 走 chat_bot 的短路，跟雲端一樣連生成都不打。以前這題會撈回 5 筆，
    # 只能靠模型自己拒答。
    #
    # ⚠ 0.82 → 0.51 看起來像放寬，其實兩個數字不可比：不同模型的相似度尺度
    #   本來就不一樣。這正是 shared/settings.py 開頭說「min_score 不是可以
    #   調的旋鈕」的意思。
    # 換模型或重建 jobs.json 之後都要重跑：python -m tools.probe_threshold onperm
    min_score = 0.51

    def __init__(self, docs=None, min_score=None, model=None, config=None,
                 store_path=None, registry=None):
        cfg = config or settings()
        super().__init__(
            docs=docs, min_score=min_score, registry=registry,
            store_path=cfg.onperm_store_path if store_path is None else store_path or None)
        self.model = model or cfg.onperm_embed_model
        self.embed_model = self.model
        self.dim = cfg.onperm_embed_dim

    @property
    def embedder(self):
        return load_embedder(self.model)     # 第一次要下載模型，會慢一下

    def embed(self, texts, task_type):
        prefix = _PREFIX[task_type]      # 打錯字就當場 KeyError，不要默默算出爛向量
        return self.embedder.encode([prefix + t for t in texts],
                                    normalize_embeddings=True)


if __name__ == "__main__":       # python -m onperm.rag
    import sys
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 主控台預設 cp950，中文會亂碼
    for doc, score in OnpremRetriever().retrieve("有哪些無人機相關的職缺？"):
        print(f"{score:.3f}  {doc.label}")
