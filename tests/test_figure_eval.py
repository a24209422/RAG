import json

import pytest

from news_rag.figures import evaluate_embeddings as evaluation
from news_rag.figures.evaluate_embeddings import (
    FigureEntry,
    Query,
    Ranked,
    build_queries,
    misses,
    rank_queries,
    read_manifest,
    score,
)
from news_rag.figures.screenshots import VARIANTS


def entry(figure_id, kind="photo", split="kb", confusable_with=None, sha=None):
    return FigureEntry(
        id=figure_id, kind=kind, split=split, source_url=f"https://example.com/{figure_id}",
        image_url=f"https://example.com/{figure_id}.jpg", license="測試用",
        sha256=sha, confusable_with=confusable_with, note="測試",
    )


def query(figure_id, variant="crop", kind="photo", split="kb"):
    return Query(f"{figure_id}__{variant}", figure_id, kind, split, variant)


def write_manifest(path, entries):
    path.write_text(
        "".join(item.model_dump_json(exclude_none=True) + "\n" for item in entries),
        encoding="utf-8",
    )


def test_manifest_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "m.jsonl"
    write_manifest(path, [entry("a"), entry("a")])
    with pytest.raises(ValueError, match="a"):
        read_manifest(path)


def test_manifest_rejects_confusable_pointing_to_unknown_or_missing(tmp_path):
    path = tmp_path / "m.jsonl"
    write_manifest(path, [entry("u1", split="unknown"), entry("u2", split="unknown",
                                                               confusable_with="u1")])
    with pytest.raises(ValueError, match="u1"):
        read_manifest(path)
    write_manifest(path, [entry("u", split="unknown", confusable_with="ghost")])
    with pytest.raises(ValueError, match="ghost"):
        read_manifest(path)


def test_build_queries_makes_five_per_figure():
    queries = build_queries([entry("a")])
    assert [item.id for item in queries] == [f"a__{variant}" for variant in VARIANTS]
    assert {item.figure_id for item in queries} == {"a"}


def test_rank_orders_by_cosine_and_keeps_top_k():
    ranked = rank_queries([query("a")], {"a__crop": [1, 0]},
                          {"a": [2, 0], "b": [1, 1], "c": [0, 1]}, k=2)
    assert [figure_id for figure_id, _ in ranked[0].top] == ["a", "b"]
    assert ranked[0].top[0][1] == pytest.approx(1.0)


def _ranked(figure_id, top, variant="crop", kind="photo", split="kb"):
    return Ranked(query(figure_id, variant, kind, split), top)


def test_score_top1_top5_by_kind_and_variant():
    entries = [entry("p1"), entry("p2"), entry("c1", kind="chart")]
    ranked = [
        _ranked("p1", [("p1", 0.9), ("p2", 0.5)]),
        _ranked("p2", [("p1", 0.8), ("p2", 0.7)], variant="video"),
        _ranked("c1", [("p1", 0.6), ("c1", 0.5)], kind="chart"),
    ]
    groups = score(ranked, entries)["groups"]
    assert groups["photo"] == {"n": 2, "top1": 0.5, "top5": 1.0}
    assert groups["chart/crop"] == {"n": 1, "top1": 0.0, "top5": 1.0}
    assert groups["all"]["n"] == 3


def test_sweep_accepts_known_only_when_top1_correct():
    entries = [entry("a"), entry("b")]
    ranked = [_ranked("a", [("b", 0.9), ("a", 0.8)])]
    for row in score(ranked, entries)["sweeps"]["all"]:
        assert row["known_accept"] == 0.0


def test_best_threshold_maximizes_min_rate_and_breaks_ties_low():
    entries = [entry("a"), entry("u", split="unknown")]
    ranked = [
        _ranked("a", [("a", 0.80)]),
        _ranked("u", [("a", 0.50)], split="unknown"),
    ]
    best = score(ranked, entries)["best"]["all"]
    # 0.51 到 0.80 都是兩邊全對，取最小的門檻
    assert best == {"threshold": 0.51, "known_accept": 1.0, "unknown_reject": 1.0}


def test_unknown_reject_is_none_when_kind_has_no_unknown():
    entries = [entry("p"), entry("u", split="unknown"), entry("c", kind="chart")]
    ranked = [
        _ranked("p", [("p", 0.9)]),
        _ranked("u", [("p", 0.4)], split="unknown"),
        _ranked("c", [("c", 0.9)], kind="chart"),
    ]
    result = score(ranked, entries)
    assert all(row["unknown_reject"] is None for row in result["sweeps"]["chart"])
    assert result["best"]["chart"] is None
    assert result["best"]["photo"] is not None


def test_misses_flag_confusable_partner():
    entries = [entry("a"), entry("b"), entry("u", split="unknown", confusable_with="a")]
    ranked = [
        _ranked("u", [("a", 0.7)], split="unknown"),
        _ranked("b", [("a", 0.6), ("b", 0.5)]),
        _ranked("a", [("a", 0.9)]),
    ]
    assert misses(ranked, entries, threshold=0.65) == [
        {"query": "u__crop", "expected": None, "predicted": "a", "score": 0.7,
         "confusable": True},
        {"query": "b__crop", "expected": "b", "predicted": "a", "score": 0.6,
         "confusable": None},
    ]


def test_manifest_round_trip_keeps_order(tmp_path):
    path = tmp_path / "m.jsonl"
    write_manifest(path, [entry("b"), entry("a")])
    assert [item.id for item in read_manifest(path)] == ["b", "a"]
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["id"] == "b"
    assert evaluation.THRESHOLDS[0] == 0.0 and evaluation.THRESHOLDS[-1] == 1.0


def _png_bytes(color=(10, 20, 30)):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buffer, "PNG")
    return buffer.getvalue()


def _client(handler):
    import httpx

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_rejects_html_block_page(tmp_path):
    def handler(request):
        import httpx

        return httpx.Response(200, headers={"Content-Type": "text/html"}, text="<html>擋</html>")

    report = evaluation.download_originals([entry("a")], tmp_path, _client(handler))
    assert report.missing == ["a"]
    assert list(tmp_path.iterdir()) == []


def test_download_skips_existing_file_and_detects_mismatch(tmp_path):
    from news_rag.figures.embedder import file_sha256

    (tmp_path / "a.png").write_bytes(_png_bytes())
    (tmp_path / "b.png").write_bytes(_png_bytes())
    good = file_sha256(tmp_path / "a.png")
    requests = []

    def handler(request):
        requests.append(request)
        raise AssertionError("已有檔案不該再下載")

    report = evaluation.download_originals(
        [entry("a", sha=good), entry("b", sha="0" * 64)], tmp_path, _client(handler),
    )
    assert requests == []
    assert report.mismatched == ["b"]
    assert report.missing == []


def test_download_records_new_hash_and_writes_back(tmp_path, monkeypatch):
    import httpx

    # 每張圖內容不同：清單會拒絕兩個 id 指向同一檔案
    payloads = {"a": _png_bytes((1, 2, 3)), "b": _png_bytes((4, 5, 6))}
    data = payloads["a"]
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [entry("a"), entry("b", kind="chart")])
    originals = tmp_path / "originals"

    def make_client():
        return _client(lambda request: httpx.Response(
            200, headers={"Content-Type": "image/png"},
            content=payloads[request.url.path.rsplit("/", 1)[-1].split(".")[0]]))

    report = evaluation.download_originals(read_manifest(manifest), originals, make_client())
    assert set(report.new_hashes) == {"a", "b"}
    assert (originals / "a.png").read_bytes() == data
    monkeypatch.setattr(evaluation, "_http_client", make_client)
    code = evaluation.main(["download", "--manifest", str(manifest), "--originals",
                            str(originals), "--write-sha"])
    assert code == 0
    entries = read_manifest(manifest)
    assert [item.id for item in entries] == ["a", "b"]
    assert entries[0].sha256 == report.new_hashes["a"]
    assert entries[1].kind == "chart"


def _manifest_with_originals(tmp_path, ids, splits=None):
    manifest = tmp_path / "m.jsonl"
    splits = splits or {}
    entries = [entry(figure_id, split=splits.get(figure_id, "kb")) for figure_id in ids]
    write_manifest(manifest, entries)
    originals = tmp_path / "originals"
    originals.mkdir()
    return manifest, originals


def test_queries_lists_every_missing_original_before_writing(tmp_path, capsys):
    manifest, originals = _manifest_with_originals(tmp_path, ["a", "b", "c"])
    (originals / "a.png").write_bytes(_png_bytes())
    run = tmp_path / "run"
    code = evaluation.main(["queries", "--manifest", str(manifest), "--originals",
                            str(originals), "--run-dir", str(run)])
    assert code == 1
    error = capsys.readouterr().err
    assert "b" in error and "c" in error
    assert not (run / "queries").exists()


def test_queries_then_score_end_to_end(tmp_path):
    manifest, originals = _manifest_with_originals(tmp_path, ["a", "b", "u"],
                                                   {"u": "unknown"})
    for index, figure_id in enumerate(["a", "b", "u"]):
        (originals / f"{figure_id}.png").write_bytes(_png_bytes((index * 80, 0, 0)))
    run = tmp_path / "run"
    common = ["--manifest", str(manifest), "--originals", str(originals), "--run-dir", str(run)]
    assert evaluation.main(["queries", *common]) == 0
    assert len(list((run / "queries").glob("*.png"))) == 15
    queries = [json.loads(line)["id"]
               for line in (run / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    (run / "embeddings").mkdir()
    fake = {
        "profile_key": "fake", "seconds_per_image": 0.1, "peak_memory_mb": None,
        "kb": {"a": [1, 0], "b": [0, 1]},
        "queries": {qid: ([1, 0] if qid.startswith("a") else [0, 1] if qid.startswith("b")
                          else [1, 1]) for qid in queries},
    }
    (run / "embeddings" / "fake.json").write_text(json.dumps(fake), encoding="utf-8")
    assert evaluation.main(["score", *common]) == 0
    result = json.loads((run / "results-fake.json").read_text(encoding="utf-8"))
    assert result["groups"]["all"]["n"] == 10
    assert result["groups"]["all"]["top1"] == 1.0
    assert (run / "misses-fake.jsonl").exists()


def test_cloud_model_without_api_key_stops_before_embedding(tmp_path, monkeypatch, capsys):
    manifest, originals = _manifest_with_originals(tmp_path, ["a"])
    (originals / "a.png").write_bytes(_png_bytes())
    run = tmp_path / "run"
    common = ["--manifest", str(manifest), "--originals", str(originals), "--run-dir", str(run)]
    assert evaluation.main(["queries", *common]) == 0
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    code = evaluation.main(["embed", *common, "--model", "voyage-multimodal-3.5"])
    assert code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err
    assert not (run / "embeddings").exists()


def test_manifest_rejects_two_ids_with_same_file(tmp_path):
    path = tmp_path / "m.jsonl"
    write_manifest(path, [entry("a", sha="1" * 64), entry("b", sha="1" * 64)])
    with pytest.raises(ValueError, match="a.*b|b.*a"):
        read_manifest(path)
