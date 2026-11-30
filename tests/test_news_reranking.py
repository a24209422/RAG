import sys
from types import SimpleNamespace


def test_local_reranker_batches_pairs_from_local_snapshot(tmp_path, monkeypatch):
    from news_rag.reranking import LocalReranker

    received = {}
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    class CrossEncoder:
        def __init__(self, path, **options):
            received.update(path=path, **options)
            self.device = "cpu"

        def predict(self, pairs, *, batch_size, show_progress_bar):
            received.update(pairs=pairs, batch_size=batch_size, progress=show_progress_bar)
            return [0.25, 0.75]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(CrossEncoder=CrossEncoder))
    reranker = LocalReranker(tmp_path)
    assert reranker.score("問題", ["文章甲", "文章乙"]) == [0.25, 0.75]
    assert received == {
        "path": str(tmp_path), "max_length": 512, "local_files_only": True,
        "pairs": [("問題", "文章甲"), ("問題", "文章乙")], "batch_size": 8, "progress": False,
    }
