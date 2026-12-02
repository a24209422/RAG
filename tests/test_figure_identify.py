import json
import math
from datetime import UTC, date, datetime

from PIL import Image

from news_rag.figures.identify import FigureThresholds, identify
from news_rag.figures.kb_store import KbFigure, replace_source
from news_rag.import_news import import_jsonl
from news_rag.retrieval import visibility_upper
from news_rag.store import NewsStore

PROFILE = "fake-embedder"
UPPER = visibility_upper(date(2027, 2, 1), datetime(2027, 2, 1, tzinfo=UTC))
QUARTERS = {
    "tsmc-2026q1": "2026-04-16T14:00:00+08:00",
    "tsmc-2026q2": "2026-07-16T14:00:00+08:00",
    "tsmc-2026q3": "2026-10-16T14:00:00+08:00",
    "tsmc-2026q4": "2027-01-15T14:00:00+08:00",
}


class FakeEmbedder:
    profile_key = PROFILE

    def embed_images(self, images):
        return [[1.0, 0.0] for _ in images]


class FakeOcr:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def read_text(self, image):
        self.calls += 1
        return self.text


class ForbiddenOcr:
    def read_text(self, image):
        raise AssertionError("照片不應該跑 OCR")


def seeded_store(tmp_path):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    rows = [
        {
            "id": news_id, "url": f"https://example.org/{news_id}",
            "title": f"台積電法說 {news_id}", "summary": "法說會重點。",
            "publisher": "TSMC", "source_kind": "company", "language": "zh",
            "topics": ["taiwan_supply_chain"], "aliases": ["台積電"],
            "published_at": published_at, "source_timezone": "Asia/Taipei",
            "event_id": news_id, "claim_status": "confirmed",
        }
        for news_id, published_at in QUARTERS.items()
    ]
    batch.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import_jsonl(store, batch)
    return store


def figure(figure_id, news_id="tsmc-2026q3", *, kind="chart", period="2026Q3",
           text="營收趨勢"):
    return KbFigure(
        id=figure_id, news_id=news_id, kind=kind, source_id=news_id, page=3,
        period=period if kind == "chart" else None, sha256="0" * 64, text=text,
        credit="TSMC", source_url=f"https://example.org/{news_id}.pdf",
    )


def vector_with_score(score):
    # 查詢向量固定是 [1, 0]，這個向量與它的 cosine 正好是 score
    return [score, math.sqrt(1.0 - score * score)]


def add(db, *entries):
    by_source = {}
    for kb_figure, score in entries:
        by_source.setdefault(kb_figure.source_id, []).append(
            (kb_figure, vector_with_score(score)))
    for source_id, figures in by_source.items():
        replace_source(db, source_id, figures, PROFILE)


def run(db, ocr):
    return identify(
        db, Image.new("RGB", (8, 8)), embedder=FakeEmbedder(), ocr=ocr, upper=UPPER,
        profile_key=PROFILE, thresholds=FigureThresholds(),
    )


def test_photo_above_threshold_matches_without_ocr(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db, (figure("photo", kind="photo", text=""), 0.9))
        result = run(db, ForbiddenOcr())
    assert result.status == "matched"
    assert result.hit.figure.id == "photo"


def test_photo_below_threshold_is_not_found(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db, (figure("photo", kind="photo", text=""), 0.5))
        result = run(db, ForbiddenOcr())
    assert result.status == "not_found"
    assert result.hit is None
    assert result.candidates == []


def test_chart_picks_quarter_by_period(tmp_path):
    ocr = FakeOcr("營收趨勢\n2Q26 3Q26")
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q3", "tsmc-2026q3", period="2026Q3"), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4"), 0.995))
        result = run(db, ocr)
    assert result.status == "matched"
    assert result.hit.figure.id == "q3"
    assert ocr.calls == 1


def test_chart_with_wrong_period_only_is_not_found(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db, (figure("q4", "tsmc-2026q4", period="2026Q4"), 0.995))
        result = run(db, FakeOcr("營收趨勢\n2Q26"))
    assert result.status == "not_found"
    assert result.hit is None


def test_generic_page_without_period_is_ambiguous_across_quarters(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q1", "tsmc-2026q1", period="2026Q1", text="免責聲明"), 0.984),
            (figure("q2", "tsmc-2026q2", period="2026Q2", text="免責聲明"), 0.986),
            (figure("q3", "tsmc-2026q3", period="2026Q3", text="免責聲明"), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4", text="免責聲明"), 0.988))
        result = run(db, FakeOcr("免責聲明\n本簡報包含前瞻性陳述"))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.news_id for hit in result.candidates] == [
        "tsmc-2026q3", "tsmc-2026q4", "tsmc-2026q2", "tsmc-2026q1",
    ]


def test_ambiguous_keeps_one_candidate_per_news(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q3-a", "tsmc-2026q3", text="免責聲明"), 0.990),
            (figure("q3-b", "tsmc-2026q3", text="免責聲明"), 0.989),
            (figure("q4", "tsmc-2026q4", period="2026Q4", text="免責聲明"), 0.985))
        result = run(db, FakeOcr("免責聲明"))
    assert result.status == "ambiguous"
    assert [hit.figure.id for hit in result.candidates] == ["q3-a", "q4"]


def test_generic_page_from_single_event_is_matched(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("p2", "tsmc-2026q3", text="免責聲明"), 0.990),
            (figure("p9", "tsmc-2026q3", text="免責聲明"), 0.986))
        result = run(db, FakeOcr("免責聲明"))
    assert result.status == "matched"
    assert result.hit.figure.id == "p2"


def test_title_mismatch_excludes_candidate(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("revenue", "tsmc-2026q3", text="營收趨勢"), 0.990),
            (figure("capex", "tsmc-2026q4", period="2026Q4", text="資本支出規劃"), 0.995))
        result = run(db, FakeOcr("營收趨勢"))
    assert result.status == "matched"
    assert result.hit.figure.id == "revenue"


def test_confirmed_period_beats_higher_unknown_beyond_margin(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("single", "tsmc-2026q4", period=None), 0.995),
            (figure("deck-q3", "tsmc-2026q3", period="2026Q3"), 0.970))
        result = run(db, FakeOcr("營收趨勢\n3Q26"))
    assert result.status == "matched"
    assert result.hit.figure.id == "deck-q3"


def test_confirmed_period_beats_higher_unknown_within_margin(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("single", "tsmc-2026q4", period=None), 0.995),
            (figure("deck-q3", "tsmc-2026q3", period="2026Q3"), 0.990))
        result = run(db, FakeOcr("營收趨勢\n3Q26"))
    assert result.status == "matched"
    assert result.hit.figure.id == "deck-q3"
