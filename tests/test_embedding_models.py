import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

NOW = datetime(2026, 11, 27, tzinfo=UTC)


class FakeTokens(dict):
    def to(self, _device):
        return self


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **options):
        self.calls.append((texts, options))
        if isinstance(texts, str):
            return {"input_ids": list(range(len(texts) + 2))}
        import torch

        width = max(len(text) for text in texts)
        return FakeTokens(input_ids=torch.zeros((len(texts), width), dtype=torch.long),
                          attention_mask=torch.ones((len(texts), width), dtype=torch.long))


class FakeModel:
    config = SimpleNamespace(hidden_size=3)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        import torch

        batch, width = input_ids.shape
        # 第 0 個位置是 [CLS]，其餘位置放不同的值，取錯位置時測試就會失敗。
        hidden = torch.full((batch, width, 3), 9.0)
        hidden[:, 0] = torch.tensor([1.0, 2.0, 3.0])
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def fake_bge(monkeypatch, tmp_path):
    import transformers

    tokenizer = FakeTokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *_args, **_kwargs: tokenizer)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained",
                        lambda *_args, **_kwargs: FakeModel())
    (tmp_path / "weights.bin").write_bytes(b"bge")
    return tmp_path, tokenizer


def test_bge_m3_uses_cls_vector_without_prefix(fake_bge):
    from news_rag.embeddings import LocalEmbedding

    directory, tokenizer = fake_bge
    provider = LocalEmbedding(directory, family="bge-m3")
    assert provider.embed_query("台積電營收") == [1.0, 2.0, 3.0]
    assert provider.embed_documents(["Revenue grew."]) == [[1.0, 2.0, 3.0]]
    sent = [texts for texts, options in tokenizer.calls if not isinstance(texts, str)]
    assert sent == [["台積電營收"], ["Revenue grew."]]
    assert provider.profile_key.startswith("bge-m3-v1:") and provider.profile_key.endswith(":3")


def test_default_family_is_bge_m3(fake_bge):
    from news_rag.embeddings import LocalEmbedding

    directory, _ = fake_bge
    provider = LocalEmbedding(directory)
    assert provider.family == "bge-m3"
    assert (provider.thresholds.ranking, provider.thresholds.evidence) == (0.45, 0.43)


def test_e5_keeps_prefixes_and_profile(monkeypatch, tmp_path):
    import sentence_transformers

    from news_rag.embeddings import LocalEmbedding

    encoded = []

    class FakeSentenceModel:
        tokenizer = FakeTokenizer()

        def __init__(self, *_args, **_kwargs):
            pass

        def get_embedding_dimension(self):
            return 2

        def encode(self, texts, **_options):
            import numpy

            encoded.append(texts)
            return numpy.array([[0.0, 1.0]] * len(texts))

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeSentenceModel)
    (tmp_path / "weights.bin").write_bytes(b"e5")
    provider = LocalEmbedding(tmp_path, family="e5")
    provider.embed_query("問題")
    provider.embed_documents(["段落"])
    assert encoded == [["query: 問題"], ["passage: 段落"]]
    # profile 與換模型前相同，既有的 e5 索引不必重建。
    assert provider.profile_key.startswith("e5-v1:") and provider.profile_key.endswith(":2")
    assert (provider.thresholds.ranking, provider.thresholds.evidence) == (0.82, 0.80)


class TiltedEncoder:
    profile_key = "tilted-1"

    def count_tokens(self, text):
        return len(text) + 2

    def embed_documents(self, texts):
        return [[0.0, 1.0] if "復職" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, text):
        # 與「復職」新聞的 cosine 為 0.8：低於 e5 門檻 0.82，高於 bge-m3 門檻 0.45。
        return [0.6, 0.8]


def test_retrieve_uses_thresholds_of_the_provider(tmp_path):
    from news_rag.embeddings import THRESHOLDS, rebuild_vectors
    from news_rag.import_news import import_jsonl
    from news_rag.retrieval import retrieve
    from news_rag.store import NewsStore

    store = NewsStore(tmp_path / "news.sqlite3")
    for name in ("seed", "update"):
        import_jsonl(store, Path(f"data/news/{name}.jsonl"))
    provider = TiltedEncoder()
    rebuild_vectors(store, provider)
    question = "zzqq 完全無關"
    without = retrieve(store, question, now=NOW, provider=provider)
    assert not any("reinstate" in hit.id for hit in without.hits)
    provider.thresholds = THRESHOLDS["bge-m3"]
    tuned = retrieve(store, question, now=NOW, provider=provider)
    assert any("reinstate" in hit.id for hit in tuned.hits)


def test_cli_passes_model_family(monkeypatch, tmp_path, capsys):
    from news_rag import embeddings

    families = []

    def fake_provider(directory, *, family):
        families.append(family)
        return TiltedEncoder()

    monkeypatch.setattr(embeddings, "LocalEmbedding", fake_provider)
    db = tmp_path / "news.sqlite3"
    base = ["embeddings", "--db", str(db), "--model-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", base)
    assert embeddings.main() == 0
    monkeypatch.setattr(sys, "argv", [*base, "--model-family", "e5"])
    assert embeddings.main() == 0
    assert families == ["bge-m3", "e5"]
