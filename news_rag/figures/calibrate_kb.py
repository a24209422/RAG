"""圖片 KB 校準：量 OCR 讀頁面數字確認季別的可靠度，並用截圖查詢掃出辨識門檻。"""

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import asdict, astuple, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from PIL import Image

from news_rag.embeddings import _enable_vec
from news_rag.figures.embedder import cached_embeddings, file_sha256
from news_rag.figures.evaluate_embeddings import _http_client, _openrouter_key, original_path
from news_rag.figures.identify import (
    MIN_NUMBER_OVERLAP,
    FigureThresholds,
    Identification,
    decide,
)
from news_rag.figures.import_figures import _download, _make_embedder, expand_source
from news_rag.figures.kb_sources import read_sources
from news_rag.figures.kb_store import FigureHit, KbFigure, figure_profile_keys, nearest_figures
from news_rag.figures.ocr import OcrReader, number_tokens, page_numbers, title_similarity
from news_rag.figures.screenshots import VARIANTS, make_screenshot
from news_rag.store import MissingDatabaseError, NewsStore

Half = Literal["fit", "report"]
Expected = Literal["matched", "ambiguous"]
Outcome = Literal["correct", "correct_event", "wrong_event", "not_accepted", "rejected",
                  "refused_ambiguous", "wrong_event_unknown"]

MARGINS = (0.002, 0.005, 0.01, 0.02)
PHOTO_TWIN = 0.85
SAME_TITLE = 0.9
GATE_CONFIRMED = 0.9
MAIN_VARIANTS = ("webpage", "phone", "crop", "video")
TARGET_ACCEPT = 0.9
TARGET_REJECT = 0.8
# 校準時 KB 全部都要看得到，不受查詢日期的可見性限制
_ALL_VISIBLE = datetime(9999, 12, 31, tzinfo=UTC)


def split_half(figure_id: str) -> Half:
    # 依圖分組而不是依截圖：同一張圖的截圖若跨兩半，挑門檻時等於偷看了回報那一半
    return "fit" if hashlib.sha256(figure_id.encode()).digest()[-1] & 1 == 0 else "report"


def _title(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _numeric_page(figure: KbFigure) -> bool:
    return len(page_numbers(figure)) >= MIN_NUMBER_OVERLAP


def photo_twins(
    db: sqlite3.Connection, profile_key: str, threshold: float = PHOTO_TWIN,
) -> set[str]:
    """KB 照片中和別場次照片向量幾乎相同的 id（例如兩場共用的同一張產品渲染圖）。"""
    _enable_vec(db)
    # 同場次的近似照片不算：認成同場另一張照片引用的新聞相同，本來就算接受
    rows = db.execute(
        """SELECT DISTINCT a.id
           FROM figures a
           JOIN figure_vectors va ON va.figure_id = a.id
           JOIN figures b ON b.kind = 'photo' AND b.news_id != a.news_id
           JOIN figure_vectors vb ON vb.figure_id = b.id AND vb.profile_key = va.profile_key
           WHERE a.kind = 'photo' AND va.profile_key = ?
             AND 1.0 - vec_distance_cosine(va.vector, vb.vector) >= ?""",
        (profile_key, threshold),
    )
    return {row[0] for row in rows}


def expected_outcome(
    figure: KbFigure, kb: list[KbFigure], twins: Collection[str] = frozenset(),
) -> Expected:
    if figure.kind != "chart":
        # 向量分不出兩場共用的照片，辨識會列出可能場次，連人看也分不出是哪一場
        return "ambiguous" if figure.id in twins else "matched"
    numbers = page_numbers(figure)
    # 向量分不出季別，有季別的頁又沒有足夠數字可比，就算 KB 只有這一季也只能列出來
    if figure.period and not _numeric_page(figure):
        return "ambiguous"
    for other in kb:
        if other.kind != "chart" or other.news_id == figure.news_id:
            continue
        # 數字不夠又有別場次的同標題頁（免責聲明、目錄），連人看截圖都分不出是哪一場
        if (len(numbers) < MIN_NUMBER_OVERLAP
                and title_similarity(_title(other.text), figure.text) >= SAME_TITLE):
            return "ambiguous"
        # 兩季放了同一張圖、數字完全相同時，數字也分不出場次
        if len(numbers) >= MIN_NUMBER_OVERLAP and page_numbers(other) == numbers:
            return "ambiguous"
    return "matched"


@dataclass(frozen=True)
class Query:
    id: str
    figure: KbFigure
    variant: str
    known: bool
    expected: Expected

    @property
    def half(self) -> Half:
        return split_half(self.figure.id)


def score_outcome(query: Query, result: Identification) -> Outcome:
    figure = query.figure
    if not query.known:
        if result.status == "not_found":
            return "rejected"
        # 未收錄季別認出版面但不給季別，使用者拿不到任何一場的數字，和拒答一樣安全
        if result.status == "ambiguous":
            return "refused_ambiguous"
        # KB 沒有這張圖卻回某一場，等於答錯場次，和已收錄圖的錯場次一樣是硬性失敗
        return "wrong_event_unknown"
    if result.status == "matched":
        if result.hit.figure.id == figure.id:
            return "correct"
        # 同一場活動的另一張照片：回答引用的新聞相同，算接受，但和認出原圖分開計數
        if (figure.kind == "photo" and result.hit.figure.kind == "photo"
                and result.hit.figure.news_id == figure.news_id):
            return "correct_event"
        # 答錯場次比拒答嚴重：使用者會拿到另一季的數字，所以和一般漏接分開算
        if result.hit.figure.news_id != figure.news_id:
            return "wrong_event"
        return "not_accepted"
    if (result.status == "ambiguous" and query.expected == "ambiguous"
            and figure.news_id in {hit.figure.news_id for hit in result.candidates}):
        return "correct"
    return "not_accepted"


@dataclass(frozen=True)
class Tally:
    correct: int = 0
    correct_event: int = 0
    wrong_event: int = 0
    not_accepted: int = 0
    rejected: int = 0
    refused_ambiguous: int = 0
    wrong_event_unknown: int = 0

    @classmethod
    def of(cls, outcomes: Iterable[Outcome]) -> "Tally":
        return cls(**Counter(outcomes))

    def __add__(self, other: "Tally") -> "Tally":
        return Tally(*(left + right for left, right in zip(astuple(self), astuple(other),
                                                           strict=True)))

    @property
    def known(self) -> int:
        return self.correct + self.correct_event + self.wrong_event + self.not_accepted

    @property
    def unknown(self) -> int:
        return self.rejected + self.refused_ambiguous + self.wrong_event_unknown

    @property
    def any_wrong_event(self) -> bool:
        return bool(self.wrong_event or self.wrong_event_unknown)

    @property
    def accept_rate(self) -> float | None:
        return (self.correct + self.correct_event) / self.known if self.known else None

    @property
    def reject_rate(self) -> float | None:
        refused = self.rejected + self.refused_ambiguous
        return refused / self.unknown if self.unknown else None

    def as_dict(self) -> dict:
        return {**asdict(self), "known": self.known, "unknown": self.unknown,
                "accept_rate": self.accept_rate, "reject_rate": self.reject_rate}


def choose_thresholds(
    candidates: Iterable[tuple[FigureThresholds, Tally, Tally]],
) -> tuple[FigureThresholds, Tally] | None:
    """candidates 是 (門檻, 計分用的成績, 檢查錯場次用的成績)，回傳勝出的門檻與其計分成績。"""
    best: tuple[FigureThresholds, Tally] | None = None
    best_key: tuple | None = None
    for thresholds, tally, guard in candidates:
        # 錯場次是硬性失敗，接受率再高也不能拿來換
        if guard.any_wrong_event or tally.accept_rate is None or tally.reject_rate is None:
            continue
        # 平手取較低的圖表門檻：同樣成績下少擋掉一些邊緣的真截圖；
        # 兩種 margin 也取較小的，和圖表 margin 一致，同成績下少回一些 ambiguous
        key = (min(tally.accept_rate, tally.reject_rate), -thresholds.chart,
               -thresholds.photo, -thresholds.margin, -thresholds.photo_margin)
        if best_key is None or key > best_key:
            best, best_key = (thresholds, tally), key
    return best


@dataclass(frozen=True)
class Prepared:
    query: Query
    hits: list[FigureHit]
    shot_text: str | None


def evaluate(item: Prepared, thresholds: FigureThresholds) -> Identification:
    def read_text() -> str:
        if item.shot_text is None:
            raise RuntimeError(f"{item.query.id} 沒有預先跑 OCR")
        return item.shot_text

    # 直接用 identify 的判斷函式，校準出的門檻才和線上行為一致
    return decide(item.hits, thresholds=thresholds, read_text=read_text)


def needs_ocr(hits: list[FigureHit]) -> bool:
    # 和 decide 一樣只有第一名是圖表時才會讀字；照片 OCR 很慢又用不到
    return bool(hits) and hits[0].figure.kind == "chart"


def _grid(scores: list[float]) -> list[float]:
    if not scores:
        return []
    # 以 0.001 為間距，從最低分涵蓋到比最高分再高一格，確保掃得到「全部拒答」那一端
    low, high = math.floor(min(scores) * 1000), math.ceil(max(scores) * 1000) + 1
    return [round(step / 1000, 3) for step in range(low, high + 1)]


def _counts_toward_score(query: Query) -> bool:
    # recompress 是二次壓縮的轉傳圖，小字讀不出來，接受率只報告不拿來挑門檻；
    # 未收錄查詢則五種都算，任何一種被配到某場都是失敗
    return not query.known or query.variant in MAIN_VARIANTS


def _outcomes(items: list[Prepared], thresholds: FigureThresholds) -> list[Outcome]:
    return [score_outcome(item.query, evaluate(item, thresholds)) for item in items]


def _photo_candidates(
    prepared: list[Prepared], base: FigureThresholds,
) -> Iterator[tuple[FigureThresholds, Tally, Tally]]:
    # 照片門檻只影響第一名是照片的查詢，錯場次就檢查這群（含 recompress）；成績則看照片截圖本身
    guarded = [item for item in prepared if item.hits and item.hits[0].figure.kind == "photo"]
    scored = [item for item in prepared
              if item.query.figure.kind == "photo" and _counts_toward_score(item.query)]
    for photo in _grid([item.hits[0].score for item in guarded]) or [base.photo]:
        # photo_margin 不掃描：fit 半邊沒有能逼出跨場次同圖錯誤的例子，掃描會挑到 0；
        # 沿用 base 帶進來的固定值
        thresholds = replace(base, photo=photo)
        yield (thresholds, Tally.of(_outcomes(scored, thresholds)),
               Tally.of(_outcomes(guarded, thresholds)))


def _chart_candidates(
    prepared: list[Prepared], base: FigureThresholds,
) -> Iterator[tuple[FigureThresholds, Tally, Tally]]:
    guarded = [item for item in prepared if needs_ocr(item.hits)]
    scored = [item for item in prepared
              if item.query.figure.kind == "chart" and _counts_toward_score(item.query)]
    items = list({id(item): item for item in guarded + scored}.values())
    guarded_ids = {id(item) for item in guarded}
    scored_ids = {id(item) for item in scored}
    # 同一張截圖只要過門檻的候選相同，結果就相同；用它當快取鍵，免得每個門檻都重算數字比對
    memo: dict[tuple, Outcome] = {}
    for chart in _grid([hit.score for item in guarded for hit in item.hits]) or [base.chart]:
        for margin in MARGINS:
            thresholds = replace(base, chart=chart, margin=margin)
            guard: list[Outcome] = []
            scores: list[Outcome] = []
            for index, item in enumerate(items):
                key = (index, tuple(hit.score >= chart for hit in item.hits), margin)
                if key not in memo:
                    memo[key] = score_outcome(item.query, evaluate(item, thresholds))
                if id(item) in guarded_ids:
                    guard.append(memo[key])
                if id(item) in scored_ids:
                    scores.append(memo[key])
            yield thresholds, Tally.of(scores), Tally.of(guard)


def calibrate(prepared: list[Prepared]) -> FigureThresholds | None:
    # 照片與圖表各自挑：兩類的分數分布不同，合在一起挑會讓好的一類被差的一類拖著走。
    # 先挑圖表參數（照片門檻不影響它），再在選定的圖表參數下挑照片門檻，
    # 這樣第一名落到另一類的查詢也是用最終門檻計分
    thresholds = FigureThresholds()
    for candidates in (_chart_candidates, _photo_candidates):
        kind = "chart" if candidates is _chart_candidates else "photo"
        # 這一類沒有任何查詢就沒有資料可挑，沿用預設值
        if not any(item.query.figure.kind == kind for item in prepared):
            continue
        choice = choose_thresholds(candidates(prepared, thresholds))
        if choice is None:
            return None
        thresholds = choice[0]
    return thresholds


def _summarize(rows: list[tuple[Prepared, Outcome]]) -> dict:
    def tally(selected) -> dict:
        return Tally.of(outcome for _, outcome in selected).as_dict()

    def grouped(selected) -> dict:
        return {"all": tally(selected),
                **{kind: tally([row for row in selected if row[0].query.figure.kind == kind])
                   for kind in ("photo", "chart")}}

    # all、by_kind 含全部五種截圖，錯場次看這裡；main 是挑門檻與達標判定用的接受率與拒答率
    return {
        "all": tally(rows),
        "by_kind": {kind: tally([row for row in rows if row[0].query.figure.kind == kind])
                    for kind in ("photo", "chart")},
        "main": grouped([row for row in rows if _counts_toward_score(row[0].query)]),
        "recompress": grouped([row for row in rows if row[0].query.known
                               and row[0].query.variant not in MAIN_VARIANTS]),
        "by_variant": {variant: tally([row for row in rows if row[0].query.variant == variant])
                       for variant in VARIANTS},
    }


def _own_verdict(shot: set[str], page: set[str]) -> Literal["confirmed", "unknown", "rejected"]:
    # 和 decide 的圖表規則一致，只是不和別的候選比，單看截圖對自己頁面的證據
    if len(shot & page) >= MIN_NUMBER_OVERLAP:
        return "confirmed"
    if len(shot) >= MIN_NUMBER_OVERLAP and len(page) >= MIN_NUMBER_OVERLAP:
        return "rejected"
    return "unknown"


def gate_rows(kb: list[KbFigure], texts: dict[tuple[str, str], str]) -> list[dict]:
    """texts 的 key 是 (figure_id, variant)，收所有圖表截圖；numeric_page 標出能否用數字判斷。"""
    charts = [figure for figure in kb if figure.kind == "chart"]
    numbers = {figure.id: page_numbers(figure) for figure in charts}
    rows = []
    for figure in charts:
        # 不看標題：截圖數字對上別場任何一頁，辨識時就可能被確認成那一頁，不限同標題
        peers = [other for other in charts if other.news_id != figure.news_id]
        page = numbers[figure.id]
        for variant in VARIANTS:
            key = (figure.id, variant)
            if key not in texts:
                continue
            shot = number_tokens(texts[key])
            overlap = len(shot & page)
            peer_overlaps = [(other.id, len(shot & numbers[other.id])) for other in peers]
            rows.append({
                "figure_id": figure.id, "variant": variant, "period": figure.period,
                "overlap": overlap,
                "numeric_page": len(page) >= MIN_NUMBER_OVERLAP,
                "verdict": _own_verdict(shot, page),
                # 別場重疊嚴格較高時 decide 會選別場，是錯季；相同則回無法判定季別，只算並列
                "wrong_confirmed": [other_id for other_id, other_overlap in peer_overlaps
                                    if other_overlap >= MIN_NUMBER_OVERLAP
                                    and other_overlap > overlap],
                "tied": [other_id for other_id, other_overlap in peer_overlaps
                         if other_overlap >= MIN_NUMBER_OVERLAP and other_overlap == overlap],
            })
    return rows


def gate_summary(rows: list[dict]) -> dict:
    def stats(selected: list[dict]) -> dict:
        # 確認率只算數字頁：封面、議程這類頁本來就無法用數字判斷，放進分母會失真。
        # 錯季與並列則不分頁面都算，任何截圖讓別場被確認都是硬性失敗
        numeric = [row for row in selected if row["numeric_page"]]
        confirmed = sum(1 for row in numeric if row["verdict"] == "confirmed")
        return {"n": len(numeric), "confirmed": confirmed,
                "confirmed_rate": confirmed / len(numeric) if numeric else None,
                "ties": sum(1 for row in selected if row["tied"]),
                "wrong_confirmed": sum(1 for row in selected if row["wrong_confirmed"]),
                "non_numeric": len(selected) - len(numeric)}

    def group(variants: tuple[str, ...]) -> dict:
        selected = [row for row in rows if row["variant"] in variants]
        return {**stats(selected),
                "wrong_rows": [{"figure_id": row["figure_id"], "variant": row["variant"],
                                "wrong_confirmed": row["wrong_confirmed"]}
                               for row in selected if row["wrong_confirmed"]]}

    # recompress 是二次壓縮的轉傳圖，小字本來就讀不出來，只報告不擋關卡；
    # 四種正常截圖才是使用者會上傳的主要情境，任何一列錯季都不能過
    main = group(MAIN_VARIANTS)
    return {
        "all": stats(rows),
        "by_variant": {variant: stats([row for row in rows if row["variant"] == variant])
                       for variant in VARIANTS},
        "main": main,
        "recompress": group(("recompress",)),
        "passed": (main["confirmed_rate"] is not None
                   and main["confirmed_rate"] >= GATE_CONFIRMED
                   and main["wrong_confirmed"] == 0),
    }


# ---- CLI：以下會碰真資料、OCR 模型與付費向量，測試不經過這裡 ----


class _CachedOcr:
    def __init__(self, folder: Path, make_reader: Callable[[], OcrReader]):
        self.folder = folder
        self.make_reader = make_reader
        self.reader: OcrReader | None = None

    def read(self, path: Path) -> str:
        # 以截圖內容雜湊存檔：OCR 一張要好幾秒，重跑或兩個子命令共用時都不必重讀
        cache = self.folder / f"{file_sha256(path)}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8")
        if self.reader is None:
            self.reader = self.make_reader()
        with Image.open(path) as image:
            text = self.reader.read_text(image.convert("RGB"))
        self.folder.mkdir(parents=True, exist_ok=True)
        cache.write_text(text, encoding="utf-8")
        return text


def _rapid_ocr() -> OcrReader:
    from news_rag.figures.ocr import RapidOcrReader

    return RapidOcrReader()


def _load_kb(db: sqlite3.Connection) -> list[KbFigure]:
    names = [field.name for field in fields(KbFigure)]
    rows = db.execute(f"SELECT {', '.join(names)} FROM figures ORDER BY id")
    return [KbFigure(*(row[name] for name in names)) for row in rows]


def _kb_image(cache_dir: Path, figure: KbFigure) -> Path | None:
    # 路徑規則跟 import_figures 一致：簡報頁在 pages/<來源>/p<頁>.png，照片與單張圖是原檔
    if figure.page is None:
        path = original_path(cache_dir / "files", figure.source_id)
    else:
        path = cache_dir / "pages" / figure.source_id / f"p{figure.page}.png"
    # 雜湊對不上代表快取檔換過，截圖會和 KB 向量對應到不同的圖
    if path is None or not path.exists() or file_sha256(path) != figure.sha256:
        return None
    return path


def _screenshot(run_dir: Path, figure: KbFigure, image_path: Path, variant: str) -> Path:
    # 檔名帶 figure 的內容雜湊：原圖換版就會產生新截圖，不會沿用舊的
    name = hashlib.sha256(f"{figure.id}\n{figure.sha256}".encode()).hexdigest()[:16]
    path = run_dir / "screenshots" / f"{name}-{variant}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as image:
            # 存 PNG：截圖種類自己的 JPEG 壓縮已經做過，不再疊加一次失真
            make_screenshot(image, variant, figure.id).save(path)
    return path


def _kb_images(cache_dir: Path, kb: list[KbFigure]) -> dict[str, Path] | None:
    images = {figure.id: _kb_image(cache_dir, figure) for figure in kb}
    missing = [figure_id for figure_id, path in images.items() if path is None]
    if missing:
        # 一次列出全部，重跑 import_figures 補齊後再來
        print("KB 圖檔不存在或雜湊不符，請重跑 import_figures：" + "、".join(missing[:20]),
              file=sys.stderr)
        return None
    return images


def _open_kb(db_path: Path) -> tuple[NewsStore, list[KbFigure]] | None:
    try:
        store = NewsStore(db_path, create=False)
        with store.connection() as db:
            kb = _load_kb(db)
    except MissingDatabaseError as error:
        print(error, file=sys.stderr)
        return None
    if not kb:
        print("figures 表是空的，請先跑 import_figures", file=sys.stderr)
        return None
    return store, kb


def _dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _cmd_ocr_gate(args) -> int:
    opened = _open_kb(args.db)
    if opened is None:
        return 1
    _, kb = opened
    images = _kb_images(args.cache_dir, kb)
    if images is None:
        return 1
    ocr = _CachedOcr(args.run_dir / "ocr", _rapid_ocr)
    texts = {}
    # 數字不足的頁面也要截圖：雖然不進確認率的分母，仍可能讓別場的頁面被確認
    for figure in kb:
        if figure.kind != "chart":
            continue
        for variant in VARIANTS:
            shot = _screenshot(args.run_dir, figure, images[figure.id], variant)
            texts[(figure.id, variant)] = ocr.read(shot)
    rows = gate_rows(kb, texts)
    summary = gate_summary(rows)
    _dump(args.run_dir / "ocr-gate.json", {**summary, "rows": rows})
    print("| 截圖種類 | 數字頁 n | confirmed | 比例 | 並列 | 錯季 | 數字不足 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, stats in [*summary["by_variant"].items(), ("主要四種", summary["main"]),
                        ("recompress", summary["recompress"]), ("全部", summary["all"])]:
        print(f"| {name} | {stats['n']} | {stats['confirmed']} | "
              f"{_rate(stats['confirmed_rate'])} | {stats['ties']} | "
              f"{stats['wrong_confirmed']} | {stats['non_numeric']} |")
    # recompress 錯季不擋關卡，但要列出是哪幾張，留給校準步驟用實際流程確認
    for row in summary["recompress"]["wrong_rows"]:
        print(f"recompress 錯季：{row['figure_id']} 對上 {'、'.join(row['wrong_confirmed'])}")
    print(f"\nOCR 關卡：{'達標' if summary['passed'] else '未達標'}"
          f"（四種截圖數字頁 confirmed ≥ {GATE_CONFIRMED:.0%} 且錯季 = 0；"
          "recompress 與並列只報告）")
    return 0 if summary["passed"] else 1


def _holdout_figures(args, kb: list[KbFigure]) -> list[KbFigure] | None:
    try:
        sources = read_sources(args.holdout)
    except ValueError as error:
        print(error, file=sys.stderr)
        return None
    overlap = sorted({source.id for source in sources} & {figure.source_id for figure in kb})
    if overlap:
        print("holdout 來源已收進 KB，無法當未收錄查詢：" + "、".join(overlap), file=sys.stderr)
        return None
    figures: list[KbFigure] = []
    failed: list[str] = []
    # 只下載並展開成圖，不寫進資料庫：holdout 就是要模擬「KB 裡沒有」的截圖
    with _http_client() as client:
        for source in sources:
            path = _download(source, args.cache_dir / "files", client)
            if path is None:
                failed.append(source.id)
                continue
            figures.extend(figure for figure, _ in
                           expand_source(source, path, args.cache_dir / "pages"))
    if failed:
        print("下載失敗，請手動放到 %s：%s" % (args.cache_dir / "files", "、".join(failed)),
              file=sys.stderr)
        return None
    return figures


def _check_targets(summary: dict) -> dict[str, bool]:
    # 照片與圖表各自判定，一類未達標時才看得出是哪一類要處理
    passed = {}
    for kind in ("photo", "chart"):
        main, every = summary["main"][kind], summary["by_kind"][kind]
        accept, reject = main["accept_rate"], main["reject_rate"]
        # 照片要零錯場次就得拉高門檻，手機翻拍與轉傳的照片會被拒絕，所以接受率只報告；
        # 被拒時回「沒有在 KB 找到」，不會給錯答案
        accept_ok = kind == "photo" or (accept is not None and accept >= TARGET_ACCEPT)
        # 接受率只看主要四種；錯場次則連 recompress 也算，轉傳圖被認錯場次一樣是硬性失敗
        passed[kind] = (accept_ok
                        and reject is not None and reject >= TARGET_REJECT
                        and not every["wrong_event"] and not every["wrong_event_unknown"])
    return passed


def _verdict_line(passed_by_kind: dict[str, bool]) -> str:
    verdicts = "、".join(f"{kind} {'達標' if ok else '未達標'}"
                         for kind, ok in passed_by_kind.items())
    # 說明要和 _check_targets 的判定一致，照片接受率沒有門檻，寫錯會誤導讀報告的人
    return (f"report 半邊：{verdicts}"
            f"（chart 主要四種接受率 ≥ {TARGET_ACCEPT:.0%}；photo 接受率不設門檻、只報告；"
            f"兩類拒答率 ≥ {TARGET_REJECT:.0%}、含 recompress 的錯場次與未收錄錯配 = 0）")


def _print_table(results: dict) -> None:
    # 已收錄 n、接受率、同場另一張只算主要四種；錯場次含 recompress；拒答五種都算
    print("| 半邊 | 種類 | 已收錄 n | 接受率 | 同場另一張 | 錯場次 | 未收錄 n | 拒答率 "
          "| 其中 ambiguous | 未收錄錯配 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for half in ("fit", "report"):
        summary = results[half]
        every = {"all": summary["all"], **summary["by_kind"]}
        for kind, name in (("all", "全部"), ("photo", "photo"), ("chart", "chart")):
            main = summary["main"][kind]
            print(f"| {half} | {name} | {main['known']} | {_rate(main['accept_rate'])} | "
                  f"{main['correct_event']} | {every[kind]['wrong_event']} | "
                  f"{main['unknown']} | {_rate(main['reject_rate'])} | "
                  f"{main['refused_ambiguous']} | {every[kind]['wrong_event_unknown']} |")
    print("\n| 半邊 | 種類 | recompress n | 接受率（只報告） | 同場另一張 | 錯場次 |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for half in ("fit", "report"):
        recompress = results[half]["recompress"]
        for kind, name in (("all", "全部"), ("photo", "photo"), ("chart", "chart")):
            stats = recompress[kind]
            print(f"| {half} | {name} | {stats['known']} | {_rate(stats['accept_rate'])} | "
                  f"{stats['correct_event']} | {stats['wrong_event']} |")


def _cmd_thresholds(args) -> int:
    opened = _open_kb(args.db)
    if opened is None:
        return 1
    store, kb = opened
    images = _kb_images(args.cache_dir, kb)
    if images is None:
        return 1
    holdout = _holdout_figures(args, kb)
    if holdout is None:
        return 1
    holdout_images = {figure.id: _kb_image(args.cache_dir, figure) for figure in holdout}

    planned: list[tuple[KbFigure, bool, str, Path]] = []
    for known, figures, sources in ((True, kb, images), (False, holdout, holdout_images)):
        for figure in figures:
            for variant in VARIANTS:
                shot = _screenshot(args.run_dir, figure, sources[figure.id], variant)
                planned.append((figure, known, variant, shot))

    # 向量要付費，先讓使用者看到張數再決定
    print(f"要計算向量的查詢圖：{len(planned)} 張（已算過的沿用 {args.run_dir / 'embeddings'}"
          " 的快取，不重複計費）")
    if not args.yes:
        print("確認費用後加 --yes 重跑")
        return 0
    api_key = _openrouter_key()
    if not api_key:
        print("缺少 OPENROUTER_API_KEY，請設在環境變數或 .env", file=sys.stderr)
        return 1
    embedder = _make_embedder(api_key)
    with store.connection() as db:
        profiles = figure_profile_keys(db)
    if embedder.profile_key not in profiles:
        print(f"KB 向量不是用 {embedder.profile_key} 算的，查詢與 KB 不可比", file=sys.stderr)
        embedder.client.close()
        return 1
    # 照片的預期結果要看 KB 向量：和別場照片幾乎相同的，連人看也分不出是哪一場
    with store.connection() as db:
        twins = photo_twins(db, embedder.profile_key)
    queries = [(Query(f"{figure.id}@{variant}", figure, variant, known,
                      expected_outcome(figure, kb, twins)), shot)
               for figure, known, variant, shot in planned]
    try:
        vectors = cached_embeddings(embedder, [(query.id, shot) for query, shot in queries],
                                    args.run_dir / "embeddings")
    finally:
        embedder.client.close()

    ocr = _CachedOcr(args.run_dir / "ocr", _rapid_ocr)
    prepared: list[Prepared] = []
    with store.connection() as db:
        for query, shot in queries:
            hits = nearest_figures(db, vectors[query.id], upper=_ALL_VISIBLE,
                                   profile_key=embedder.profile_key, limit=5)
            prepared.append(Prepared(query, hits, ocr.read(shot) if needs_ocr(hits) else None))

    halves = {half: [item for item in prepared if item.query.half == half]
              for half in ("fit", "report")}
    thresholds = calibrate(halves["fit"])
    if thresholds is None:
        _dump(args.run_dir / "thresholds.json", {"chosen": None, "usage": embedder.usage})
        print("fit 半邊找不到錯場次 = 0 的門檻組合", file=sys.stderr)
        return 1
    rows = {half: [(item, score_outcome(item.query, evaluate(item, thresholds)))
                   for item in items] for half, items in halves.items()}
    results = {half: _summarize(half_rows) for half, half_rows in rows.items()}
    passed_by_kind = _check_targets(results["report"])
    passed = all(passed_by_kind.values())
    _dump(args.run_dir / "thresholds.json", {
        "chosen": asdict(thresholds),
        "fit": results["fit"],
        "report": results["report"],
        "passed": passed,
        "passed_by_kind": passed_by_kind,
        "photo_twins": sorted(twins),
        "usage": embedder.usage,
        "report_rows": [
            {"query": item.query.id, "half": half, "known": item.query.known,
             "expected": item.query.expected, "outcome": outcome,
             "hits": [[hit.figure.id, round(hit.score, 4)] for hit in item.hits]}
            for half, half_rows in rows.items() for item, outcome in half_rows
        ],
    })
    print(f"\n門檻：photo={thresholds.photo:.3f} chart={thresholds.chart:.3f} "
          f"margin={thresholds.margin} photo_margin={thresholds.photo_margin}\n")
    _print_table(results)
    print("\n" + _verdict_line(passed_by_kind))
    print(f"向量費用：{embedder.usage}")
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="圖片 KB 的 OCR 關卡與辨識門檻校準")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ocr-gate", "thresholds"):
        command = commands.add_parser(name)
        command.add_argument("--db", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--cache-dir", type=Path, default=Path(".cache/figures/kb"))
        if name == "thresholds":
            command.add_argument("--holdout", type=Path,
                                 default=Path("data/figures/kb-holdout.jsonl"))
            command.add_argument("--yes", action="store_true",
                                 help="確認查詢圖張數與費用後才真的呼叫付費向量")
    args = parser.parse_args(argv)
    handlers = {"ocr-gate": _cmd_ocr_gate, "thresholds": _cmd_thresholds}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
