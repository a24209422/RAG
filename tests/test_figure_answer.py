import json
from dataclasses import replace

import httpx

from news_rag.answer import Statement
from news_rag.figures.figure_answer import FigureAnswer, build_figure_answer, figure_record
from news_rag.figures.identify import Identification
from news_rag.figures.kb_store import FigureHit, KbFigure
from news_rag.import_news import import_jsonl
from news_rag.models import NewsRecord
from news_rag.store import NewsStore


def news_row(news_id, title, published_at):
    return {
        "id": news_id, "url": f"https://example.org/{news_id}", "title": title,
        "summary": f"{title}的新聞摘要。", "publisher": "TSMC", "source_kind": "company",
        "language": "zh", "topics": ["taiwan_supply_chain"], "aliases": ["台積電"],
        "published_at": published_at, "source_timezone": "Asia/Taipei",
        "event_id": news_id, "claim_status": "confirmed",
    }


def seeded_store(tmp_path):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    rows = [
        news_row("tsmc-2026q2", "台積電 2026 第二季法說", "2026-07-16T14:00:00+08:00"),
        news_row("tsmc-2026q3", "台積電 2026 第三季法說", "2026-10-16T14:00:00+08:00"),
    ]
    batch.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import_jsonl(store, batch)
    return store


def figure(figure_id="q3-p3", news_id="tsmc-2026q3", *, kind="chart", text="營收季增 5.2%"):
    return KbFigure(
        id=figure_id, news_id=news_id, kind=kind, source_id=news_id,
        page=3 if kind == "chart" else None, period="2026Q3" if kind == "chart" else None,
        sha256="0" * 64, text=text, credit="TSMC",
        source_url=f"https://example.org/{news_id}.pdf",
    )


def matched(kb_figure):
    return Identification("matched", FigureHit(kb_figure, 0.9))


class FakeGenerator:
    def __init__(self, statements=None, error=None):
        self.statements = statements
        self.error = error
        self.calls = []

    def generate(self, question, evidence):
        self.calls.append((question, list(evidence)))
        if self.error is not None:
            raise self.error
        return self.statements


def test_figure_record_borrows_news_fields_with_figure_identity(tmp_path):
    store = seeded_store(tmp_path)
    with store.connection() as db:
        news = NewsRecord.model_validate_json(
            db.execute("SELECT record FROM news WHERE id = 'tsmc-2026q3'").fetchone()["record"])
    chart = figure_record(figure(), news)
    assert chart.id == "q3-p3"
    assert chart.title == "台積電 2026 第三季法說（簡報第 3 頁）"
    assert chart.summary == "營收季增 5.2%"
    assert chart.body is None
    assert chart.url == news.url
    photo = figure_record(figure("p1", kind="photo", text=""), news)
    assert photo.title == "台積電 2026 第三季法說（照片）"
    # 照片沒有文字時摘要退回標題，NewsRecord 不接受空摘要
    assert photo.summary == photo.title


def test_matched_answer_cites_figure_and_news(tmp_path):
    generator = FakeGenerator([
        Statement(text="第三季營收季增 5.2%。", source_ids=["q3-p3"]),
        Statement(text="法說會於 10 月 16 日舉行。", source_ids=["tsmc-2026q3"]),
    ])
    result = build_figure_answer(seeded_store(tmp_path), matched(figure()), "營收？", generator)
    assert result.status == "matched"
    assert result.figure.id == "q3-p3"
    assert result.figure.news_title == "台積電 2026 第三季法說"
    assert result.figure.page == 3
    assert result.answer.answer_mode == "generated"
    assert result.answer.retrieval_mode == "keyword"
    assert [source.id for source in result.answer.sources] == ["q3-p3", "tsmc-2026q3"]
    # 證據只能有這張圖與它所屬的新聞，模型看不到別季的資料
    (_, evidence), = generator.calls
    assert [record.id for record in evidence] == ["q3-p3", "tsmc-2026q3"]


def test_evidence_mode_without_generator_returns_page_text(tmp_path):
    result = build_figure_answer(seeded_store(tmp_path), matched(figure()), "營收？", None)
    assert result.answer.answer_mode == "evidence"
    assert [(item.text, item.source_ids) for item in result.answer.statements] == [
        ("營收季增 5.2%", ["q3-p3"]),
        ("台積電 2026 第三季法說的新聞摘要。", ["tsmc-2026q3"]),
    ]


def test_generator_citing_unknown_source_falls_back_to_evidence(tmp_path):
    generator = FakeGenerator([Statement(text="編的。", source_ids=["tsmc-2026q2"])])
    result = build_figure_answer(seeded_store(tmp_path), matched(figure()), "營收？", generator)
    assert result.answer.answer_mode == "evidence"
    assert result.answer.statements[0].source_ids == ["q3-p3"]


def test_generator_http_error_falls_back_to_evidence(tmp_path):
    generator = FakeGenerator(error=httpx.ConnectError("down"))
    result = build_figure_answer(seeded_store(tmp_path), matched(figure()), "營收？", generator)
    assert result.status == "matched"
    assert result.answer.answer_mode == "evidence"


def test_not_found_never_calls_generator(tmp_path):
    generator = FakeGenerator([])
    result = build_figure_answer(
        seeded_store(tmp_path), Identification("not_found"), "營收？", generator)
    assert result == FigureAnswer(
        status="not_found", figure=None, candidates=[], answer=None,
        message="沒有在 KB 找到這張圖")
    assert generator.calls == []


def test_ambiguous_lists_candidate_events_without_numbers(tmp_path):
    hits = [FigureHit(figure("q2-p3", "tsmc-2026q2"), 0.98),
            FigureHit(figure("q3-p3", "tsmc-2026q3"), 0.98)]
    generator = FakeGenerator([])
    result = build_figure_answer(
        seeded_store(tmp_path), Identification("ambiguous", None, hits), "營收？", generator)
    assert result.status == "ambiguous"
    assert result.message == "認出是簡報頁，但無法判定是哪一季或哪一場"
    assert result.answer is None
    assert result.figure is None
    assert [ref.news_id for ref in result.candidates] == ["tsmc-2026q2", "tsmc-2026q3"]
    assert result.candidates[0].news_title == "台積電 2026 第二季法說"
    assert generator.calls == []


def test_ambiguous_photos_use_photo_message(tmp_path):
    hits = [FigureHit(figure("p2", "tsmc-2026q2", kind="photo", text=""), 0.9),
            FigureHit(figure("p3", "tsmc-2026q3", kind="photo", text=""), 0.9)]
    result = build_figure_answer(
        seeded_store(tmp_path), Identification("ambiguous", None, hits), "他是誰？", None)
    assert result.message == "認出這張照片，但無法判定是哪一場活動"
    assert [ref.kind for ref in result.candidates] == ["photo", "photo"]
    assert result.answer is None


def test_evidence_includes_ocr_numbers_when_text_layer_has_none(tmp_path):
    # 圖片型投影片的 PDF 文字層只有標題，數字只在收錄時跑的 OCR 裡；不放進證據，
    # 模型只看得到標題，問數字就答不出來
    page = replace(figure(text="營收趨勢"), ocr_text="1,494.3\n59.5%\n37.2")
    generator = FakeGenerator([Statement(text="營收 1,494.3。", source_ids=["q3-p3"])])
    build_figure_answer(seeded_store(tmp_path), matched(page), "營收？", generator)
    (_, evidence), = generator.calls
    summary = evidence[0].summary
    assert "營收趨勢" in summary
    assert all(number in summary for number in ("1,494.3", "59.5%", "37.2"))
    # 只有這一頁自己的內容，新聞那筆不變
    assert evidence[1].summary == "台積電 2026 第三季法說的新聞摘要。"


def test_evidence_skips_ocr_when_text_layer_has_its_numbers(tmp_path):
    page = replace(figure(text="營收季增 5.2% 1,494.3 37.2"), ocr_text="營收季增 5.2% 1,494.3 37.2")
    result = build_figure_answer(seeded_store(tmp_path), matched(page), "營收？", None)
    assert result.answer.statements[0].text == "營收季增 5.2% 1,494.3 37.2"
