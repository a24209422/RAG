"""比較圖片 embedding 模型在「新聞截圖找 KB 原圖」上的 Top-k 與拒答率。"""

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from news_rag.figures.screenshots import VARIANTS, Variant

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
