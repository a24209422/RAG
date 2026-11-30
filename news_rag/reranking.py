import logging
from collections.abc import Sequence
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)
RERANK_CANDIDATES = 20


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalReranker:
    def __init__(self, model_dir: Path):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(model_dir), max_length=512, local_files_only=True)
        self.device = str(self.model.device)
        digest = sha256()
        # 推論結果也取決於 tokenizer 與設定，模型識別必須涵蓋這些檔案。
        for path in sorted(model_dir.iterdir()):
            if path.is_file():
                with path.open("rb") as stream:
                    digest.update(path.name.encode())
                    digest.update(file_digest(stream, "sha256").digest())
        self.profile_key = f"cross-encoder-v1:{digest.hexdigest()}"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        return [float(score) for score in scores]


def rerank_order(
    reranker: Reranker, query: str, texts: Sequence[str], *, strict: bool = False,
) -> list[int]:
    order = list(range(len(texts)))
    if len(order) < 2:
        return order
    try:
        scores = reranker.score(query, texts)
        if len(scores) != len(texts) or not all(isfinite(score) for score in scores):
            raise ValueError("重排分數的數量或數值無效")
    except Exception as exc:
        if strict:
            raise ValueError("重排失敗，無法比較模型") from exc
        logger.info("重排不可用，保留混合檢索順序：%s", type(exc).__name__)
        return order
    return sorted(order, key=scores.__getitem__, reverse=True)
