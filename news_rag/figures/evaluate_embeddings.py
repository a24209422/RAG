"""比較圖片 embedding 模型在「新聞截圖找 KB 原圖」上的 Top-k 與拒答率。"""

import argparse
import io
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

from news_rag.figures.embedder import cached_embeddings, file_sha256, peak_memory_mb
from news_rag.figures.screenshots import VARIANTS, Variant, make_screenshot

Kind = Literal["photo", "chart"]
Split = Literal["kb", "unknown"]
THRESHOLDS: tuple[float, ...] = tuple(round(i * 0.01, 2) for i in range(101))


class FigureEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Kind
    split: Split
    source_url: str
    image_url: str
    license: str
    sha256: str | None = None
    confusable_with: str | None = None
    note: str


@dataclass(frozen=True)
class Query:
    id: str
    figure_id: str
    kind: Kind
    split: Split
    variant: Variant


@dataclass(frozen=True)
class Ranked:
    query: Query
    top: list[tuple[str, float]]


def read_manifest(path: Path) -> list[FigureEntry]:
    entries = [FigureEntry.model_validate_json(line)
               for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for item in entries:
        if item.id in seen:
            raise ValueError(f"圖片 id 重複：{item.id}")
        seen.add(item.id)
    # 不同網址可能是同一張圖（OWID 的圖表別名），兩個 id 指向同一檔案會讓 Top-1 必錯一半
    owners: dict[str, str] = {}
    for item in entries:
        if item.sha256 is None:
            continue
        if item.sha256 in owners:
            raise ValueError(f"{owners[item.sha256]} 與 {item.id} 是同一個圖檔")
        owners[item.sha256] = item.id
    kb_ids = {item.id for item in entries if item.split == "kb"}
    for item in entries:
        # 易混淆對象必須在 KB 裡，否則這張未收錄圖測不到「被認成那張」的風險
        if item.confusable_with is not None and item.confusable_with not in kb_ids:
            raise ValueError(f"{item.id} 的 confusable_with 不是 KB 圖：{item.confusable_with}")
    return entries


def build_queries(entries: list[FigureEntry]) -> list[Query]:
    return [Query(f"{item.id}__{variant}", item.id, item.kind, item.split, variant)
            for item in entries for variant in VARIANTS]


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def rank_queries(queries: list[Query], query_vectors: dict[str, list[float]],
                 kb_vectors: dict[str, list[float]], k: int = 5) -> list[Ranked]:
    # 模型輸出理應已正規化，這裡再做一次，換模型時不會因漏正規化而算錯 cosine
    kb = {figure_id: _unit(vector) for figure_id, vector in kb_vectors.items()}
    ranked = []
    for item in queries:
        vector = _unit(query_vectors[item.id])
        scores = [(figure_id, sum(a * b for a, b in zip(vector, other, strict=True)))
                  for figure_id, other in kb.items()]
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        ranked.append(Ranked(item, scores[:k]))
    return ranked


def _sweep(rows: list[Ranked]) -> list[dict]:
    known = [row for row in rows if row.query.split == "kb"]
    unknown = [row for row in rows if row.query.split == "unknown"]
    sweep = []
    for threshold in THRESHOLDS:
        # 已收錄圖必須第一名正確才算接受：認錯圖比拒答更糟
        accepted = sum(1 for row in known
                       if row.top[0][0] == row.query.figure_id and row.top[0][1] >= threshold)
        rejected = sum(1 for row in unknown if row.top[0][1] < threshold)
        sweep.append({
            "threshold": threshold,
            "known_accept": accepted / len(known) if known else None,
            "unknown_reject": rejected / len(unknown) if unknown else None,
        })
    return sweep


def _best(sweep: list[dict]) -> dict | None:
    candidates = [row for row in sweep
                  if row["known_accept"] is not None and row["unknown_reject"] is not None]
    if not candidates:
        return None
    # 平手取較小的門檻：同樣成績下少拒答一些邊緣的真查詢
    return max(candidates,
               key=lambda row: (min(row["known_accept"], row["unknown_reject"]),
                                -row["threshold"]))


def _group(rows: list[Ranked]) -> dict:
    known = [row for row in rows if row.query.split == "kb"]
    if not known:
        return {"n": 0, "top1": None, "top5": None}
    top1 = sum(1 for row in known if row.top[0][0] == row.query.figure_id)
    top5 = sum(1 for row in known if row.query.figure_id in {i for i, _ in row.top[:5]})
    return {"n": len(known), "top1": top1 / len(known), "top5": top5 / len(known)}


def score(ranked: list[Ranked], entries: list[FigureEntry]) -> dict:
    groups: dict[str, list[Ranked]] = defaultdict(list)
    for row in ranked:
        groups["all"].append(row)
        groups[row.query.kind].append(row)
        groups[f"{row.query.kind}/{row.query.variant}"].append(row)
    scopes = ("all", "photo", "chart")
    sweeps = {scope: _sweep(groups.get(scope, [])) for scope in scopes}
    return {
        "groups": {name: _group(rows) for name, rows in groups.items()},
        "sweeps": sweeps,
        "best": {scope: _best(sweeps[scope]) for scope in scopes},
    }


def misses(ranked: list[Ranked], entries: list[FigureEntry], threshold: float) -> list[dict]:
    partners = {item.id: item.confusable_with for item in entries}
    rows = []
    for row in ranked:
        predicted, value = row.top[0]
        if row.query.split == "kb" and predicted != row.query.figure_id:
            rows.append({"query": row.query.id, "expected": row.query.figure_id,
                         "predicted": predicted, "score": value, "confusable": None})
        elif row.query.split == "unknown" and value >= threshold:
            rows.append({"query": row.query.id, "expected": None, "predicted": predicted,
                         "score": value,
                         "confusable": predicted == partners.get(row.query.figure_id)})
    return rows


_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
               "image/gif": ".gif", "application/pdf": ".pdf"}
CLOUD_MODELS = {
    "voyage-multimodal-3.5": "mongodb/voyage-multimodal-3.5",
    "gemini-embedding-2": "google/gemini-embedding-2",
}
MODELS = ("chinese-clip", "qwen3-vl-embedding-2b", *CLOUD_MODELS)


@dataclass
class DownloadReport:
    missing: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    new_hashes: dict[str, str] = field(default_factory=dict)


def original_path(originals: Path, figure_id: str) -> Path | None:
    if not originals.exists():
        return None
    matches = sorted(path for path in originals.glob(f"{figure_id}.*")
                     if path.suffix != ".part")
    return matches[0] if matches else None


_GENERIC_TYPES = {"binary/octet-stream", "application/octet-stream"}


def _sniff_image_type(data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as image:
            return Image.MIME.get(image.format or "", "")
    except Exception:
        return ""


def _fetch(client: httpx.Client, url: str) -> tuple[bytes, str] | None:
    try:
        response = client.get(url)
    except httpx.HTTPError:
        return None
    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if response.status_code != 200:
        return None
    if content_type in _GENERIC_TYPES:
        # 有些 CDN 把圖檔標成通用二進位類型，只能看內容；認不出是圖片就當擋頁
        content_type = _sniff_image_type(response.content)
    # 新聞室擋程式時常回 200 加 HTML 頁面，只看狀態碼會把擋頁存成原圖
    if content_type not in _EXTENSIONS:
        return None
    try:
        if content_type == "application/pdf":
            # PDF 不是圖片，PIL 讀不了；能讀出頁面才算真的 PDF，不是擋頁或截斷的檔案
            if not PdfReader(io.BytesIO(response.content)).pages:
                return None
        else:
            with Image.open(io.BytesIO(response.content)) as image:
                image.verify()
    except Exception:
        return None
    return response.content, _EXTENSIONS[content_type]


def download_originals(entries: list[FigureEntry], originals: Path,
                       client: httpx.Client) -> DownloadReport:
    report = DownloadReport()
    for item in entries:
        path = original_path(originals, item.id)
        if path is None:
            fetched = _fetch(client, item.image_url)
            if fetched is None:
                report.missing.append(item.id)
                continue
            data, suffix = fetched
            originals.mkdir(parents=True, exist_ok=True)
            path = originals / f"{item.id}{suffix}"
            temporary = path.with_name(path.name + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        digest = file_sha256(path)
        if item.sha256 is None:
            report.new_hashes[item.id] = digest
        elif item.sha256 != digest:
            report.mismatched.append(item.id)
    return report


def _http_client() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=30,
                        headers={"User-Agent": "news-rag-figure-eval/1.0"})


def _write_manifest(path: Path, entries: list[FigureEntry]) -> None:
    path.write_text("".join(item.model_dump_json(exclude_none=True) + "\n"
                            for item in entries), encoding="utf-8")


def _dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _require_originals(entries: list[FigureEntry], originals: Path) -> dict[str, Path] | None:
    paths = {item.id: original_path(originals, item.id) for item in entries}
    missing = [figure_id for figure_id, path in paths.items() if path is None]
    if missing:
        # 一次列出全部缺圖，使用者補齊後重跑一次就好，不會跑到一半才失敗
        print("找不到原圖：" + "、".join(missing), file=sys.stderr)
        return None
    return paths


def _cmd_download(args, entries: list[FigureEntry]) -> int:
    with _http_client() as client:
        report = download_originals(entries, args.originals, client)
    if report.new_hashes and args.write_sha:
        _write_manifest(args.manifest, [
            item.model_copy(update={"sha256": report.new_hashes.get(item.id, item.sha256)})
            for item in entries
        ])
    for figure_id, digest in report.new_hashes.items():
        print(f"{figure_id}\t{digest}")
    if report.missing:
        print("下載失敗，請手動放到 %s：%s" % (args.originals, "、".join(report.missing)),
              file=sys.stderr)
    if report.mismatched:
        print("sha256 不符：" + "、".join(report.mismatched), file=sys.stderr)
    return 1 if report.missing or report.mismatched else 0


def _cmd_queries(args, entries: list[FigureEntry]) -> int:
    paths = _require_originals(entries, args.originals)
    if paths is None:
        return 1
    folder = args.run_dir / "queries"
    folder.mkdir(parents=True, exist_ok=True)
    queries = build_queries(entries)
    for item in queries:
        with Image.open(paths[item.figure_id]) as image:
            # 存 PNG：截圖種類自己的 JPEG 壓縮已經做過，不再疊加一次失真
            make_screenshot(image, item.variant, item.figure_id).save(folder / f"{item.id}.png")
    with (args.run_dir / "queries.jsonl").open("w", encoding="utf-8") as stream:
        for item in queries:
            stream.write(json.dumps({"id": item.id, "figure_id": item.figure_id,
                                     "kind": item.kind, "split": item.split,
                                     "variant": item.variant}) + "\n")
    return 0


def _openrouter_key() -> str | None:
    from dotenv import dotenv_values

    # 金鑰只從環境變數或 .env 讀，不寫進程式碼與結果檔
    return os.getenv("OPENROUTER_API_KEY") or dotenv_values(".env").get("OPENROUTER_API_KEY")


def _embedder(args):
    from news_rag.figures.embedder import (
        ChineseClipEmbedder,
        OpenRouterImageEmbedder,
        QwenVlEmbedder,
    )

    if args.model == "chinese-clip":
        return ChineseClipEmbedder()
    if args.model in CLOUD_MODELS:
        return OpenRouterImageEmbedder(
            httpx.Client(timeout=120), args.api_key, model=CLOUD_MODELS[args.model],
            max_pixels=args.max_pixels or 1_000_000,
        )
    return QwenVlEmbedder(args.revision, max_pixels=args.max_pixels)


def _cmd_embed(args, entries: list[FigureEntry]) -> int:
    if args.model == "qwen3-vl-embedding-2b" and not args.revision:
        print("Qwen3-VL-Embedding 必須指定 --revision，結果才能重現", file=sys.stderr)
        return 1
    args.api_key = _openrouter_key() if args.model in CLOUD_MODELS else None
    if args.model in CLOUD_MODELS and not args.api_key:
        print("缺少 OPENROUTER_API_KEY，請設在環境變數或 .env", file=sys.stderr)
        return 1
    paths = _require_originals([item for item in entries if item.split == "kb"],
                               args.originals)
    if paths is None:
        return 1
    queries = build_queries(entries)
    query_paths = {item.id: args.run_dir / "queries" / f"{item.id}.png" for item in queries}
    absent = [qid for qid, path in query_paths.items() if not path.exists()]
    if absent:
        print("缺查詢圖，請先跑 queries：" + "、".join(absent[:5]), file=sys.stderr)
        return 1
    embedder = _embedder(args)
    started = perf_counter()
    kb = cached_embeddings(embedder, list(paths.items()), args.cache_dir)
    query_vectors = cached_embeddings(embedder, list(query_paths.items()), args.cache_dir)
    elapsed = perf_counter() - started
    folder = args.run_dir / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    _dump(folder / f"{args.model}.json", {
        "profile_key": embedder.profile_key,
        "kb": kb,
        "queries": query_vectors,
        # 快取命中時這個數字會偏低，正式數字要用清空快取的那一次
        "seconds_per_image": elapsed / (len(kb) + len(query_vectors)),
        "peak_memory_mb": peak_memory_mb(),
        "usage": getattr(embedder, "usage", None),
    })
    return 0


def _format(value) -> str:
    return "—" if value is None else f"{value:.1%}"


def _cmd_score(args, entries: list[FigureEntry]) -> int:
    queries = build_queries(entries)
    files = sorted((args.run_dir / "embeddings").glob("*.json"))
    if not files:
        print("找不到 embeddings，請先跑 embed", file=sys.stderr)
        return 1
    for path in files:
        model = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        ranked = rank_queries(queries, payload["queries"], payload["kb"])
        result = score(ranked, entries)
        result.update({key: payload[key]
                       for key in ("profile_key", "seconds_per_image", "peak_memory_mb", "usage")
                       if key in payload})
        _dump(args.run_dir / f"results-{model}.json", result)
        best = result["best"]["all"]
        # 沒有未收錄圖時挑不出門檻，只列已收錄圖的認錯
        threshold = best["threshold"] if best else 1.01
        with (args.run_dir / f"misses-{model}.jsonl").open("w", encoding="utf-8") as stream:
            for row in misses(ranked, entries, threshold):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n## {model}（{payload['profile_key']}）\n")
        print("| 組別 | n | Top-1 | Top-5 |\n| --- | ---: | ---: | ---: |")
        for name, group in sorted(result["groups"].items()):
            print(f"| {name} | {group['n']} | {_format(group['top1'])} | "
                  f"{_format(group['top5'])} |")
        for scope, row in result["best"].items():
            if row:
                print(f"- {scope} 最佳門檻 {row['threshold']:.2f}：接受 "
                      f"{_format(row['known_accept'])}、拒答 {_format(row['unknown_reject'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="比較圖片 embedding 在新聞截圖找 KB 原圖的表現")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "queries", "embed", "score"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path,
                             default=Path("data/figures/eval-figures.jsonl"))
        command.add_argument("--originals", type=Path,
                             default=Path(".cache/figures/originals"))
        if name == "download":
            command.add_argument("--write-sha", action="store_true")
        else:
            command.add_argument("--run-dir", type=Path, required=True)
        if name == "embed":
            command.add_argument("--model", choices=MODELS, required=True)
            command.add_argument("--revision")
            command.add_argument("--max-pixels", type=int)
            command.add_argument("--cache-dir", type=Path,
                                 default=Path(".cache/figure-eval/embeddings"))
    args = parser.parse_args(argv)
    entries = read_manifest(args.manifest)
    handlers = {"download": _cmd_download, "queries": _cmd_queries, "embed": _cmd_embed,
                "score": _cmd_score}
    return handlers[args.command](args, entries)


if __name__ == "__main__":
    raise SystemExit(main())
