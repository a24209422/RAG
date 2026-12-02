from news_rag.figures.calibrate_kb import (
    Prepared,
    Query,
    Tally,
    calibrate,
    choose_thresholds,
    evaluate,
    expected_outcome,
    gate_rows,
    gate_summary,
    score_outcome,
    split_half,
)
from news_rag.figures.identify import FigureThresholds, Identification
from news_rag.figures.kb_store import FigureHit, KbFigure


def figure(figure_id, news_id="tsmc-2026q3", *, kind="chart", period="2026Q3",
           text="營收趨勢"):
    return KbFigure(
        id=figure_id, news_id=news_id, kind=kind, source_id=news_id, page=3,
        period=period if kind == "chart" else None, sha256="0" * 64, text=text,
        credit="TSMC", source_url=f"https://example.org/{news_id}.pdf",
    )


def query(kb_figure, *, known=True, expected="matched", variant="webpage"):
    return Query(id=f"{kb_figure.id}@{variant}", figure=kb_figure, variant=variant,
                 known=known, expected=expected)


def test_split_half_is_stable_and_roughly_even():
    ids = [f"tsmc-2026q{n % 4 + 1}#p{n}" for n in range(1000)]
    halves = [split_half(figure_id) for figure_id in ids]
    assert set(halves) == {"fit", "report"}
    assert 400 <= halves.count("fit") <= 600
    # 同一張圖的五種截圖只看 figure_id，一定落在同一半
    assert [split_half(figure_id) for figure_id in ids] == halves


def test_expected_outcome_marks_generic_pages_ambiguous():
    disclaimer_q3 = figure("q3#p2", "tsmc-2026q3", text="免責聲明\n前瞻性陳述")
    disclaimer_q4 = figure("q4#p2", "tsmc-2026q4", period="2026Q4", text="免責聲明\n前瞻性陳述")
    revenue_q3 = figure("q3#p5", "tsmc-2026q3", text="3Q26 營收趨勢")
    revenue_q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4", text="4Q26 營收趨勢")
    single_event = figure("gtc#p1", "gtc-2026", period=None, text="Blackwell 架構")
    photo = figure("photo", "tsmc-2026q3", kind="photo", text="")
    kb = [disclaimer_q3, disclaimer_q4, revenue_q3, revenue_q4, single_event, photo]

    assert expected_outcome(disclaimer_q3, kb) == "ambiguous"
    # 頁面讀得到季別，OCR 可以分辨場次
    assert expected_outcome(revenue_q3, kb) == "matched"
    # 讀不到季別但沒有別場次的相似頁面，向量就能找到唯一答案
    assert expected_outcome(single_event, kb) == "matched"
    assert expected_outcome(photo, kb) == "matched"


def test_wrong_event_match_is_counted_separately_from_misses():
    target = figure("q3#p5", "tsmc-2026q3")
    same_event_other_page = figure("q3#p6", "tsmc-2026q3")
    other_event = figure("q4#p5", "tsmc-2026q4", period="2026Q4")
    known = query(target)

    assert score_outcome(known, Identification("matched", FigureHit(target, 0.99))) == "correct"
    assert score_outcome(
        known, Identification("matched", FigureHit(other_event, 0.99))) == "wrong_event"
    assert score_outcome(
        known, Identification("matched", FigureHit(same_event_other_page, 0.99))
    ) == "not_accepted"
    assert score_outcome(known, Identification("not_found")) == "not_accepted"

    generic = query(target, expected="ambiguous")
    both = [FigureHit(target, 0.99), FigureHit(other_event, 0.98)]
    assert score_outcome(generic, Identification("ambiguous", None, both)) == "correct"
    assert score_outcome(
        generic, Identification("ambiguous", None, [FigureHit(other_event, 0.98)])
    ) == "not_accepted"

    unknown_chart = query(figure("h#p1", "holdout", text="營收趨勢"), known=False)
    unreadable = query(figure("h#p2", "holdout", text="免責聲明"), known=False)
    assert score_outcome(unknown_chart, Identification("not_found")) == "rejected"
    assert score_outcome(
        unknown_chart, Identification("matched", FigureHit(other_event, 0.99))
    ) == "wrong_event_unknown"
    readable = query(figure("h#p3", "holdout", text="3Q26 營收趨勢"), known=False)
    assert score_outcome(
        readable, Identification("ambiguous", None, both)) == "accepted_unknown"
    assert score_outcome(
        unreadable, Identification("ambiguous", None, both)) == "unreadable_ambiguous"

    tally = Tally.of(["correct", "wrong_event", "not_accepted", "rejected",
                      "accepted_unknown", "wrong_event_unknown", "unreadable_ambiguous"])
    assert tally.wrong_event == 1
    assert tally.wrong_event_unknown == 1
    assert tally.accept_rate == 1 / 3
    # 未收錄圖被配到某場算進拒答率分母；讀不到季別回 ambiguous 另外統計，不算進拒答率
    assert tally.reject_rate == 1 / 3
    assert tally.unreadable_ambiguous == 1


def test_threshold_choice_rejects_any_wrong_event():
    best_but_wrong = FigureThresholds(chart=0.90)
    safe = FigureThresholds(chart=0.95)
    safe_higher = FigureThresholds(chart=0.96)
    good = Tally(correct=8, not_accepted=2, rejected=9, accepted_unknown=1)
    choice = choose_thresholds([
        (best_but_wrong, Tally(correct=10, rejected=10), Tally(wrong_event=1)),
        (safe_higher, good, Tally()),
        (safe, good, Tally()),
    ])
    # 平手取較低的圖表門檻
    assert choice == (safe, good)
    assert choose_thresholds(
        [(best_but_wrong, Tally(correct=1, rejected=1), Tally(wrong_event=1))]) is None


def test_threshold_choice_rejects_holdout_matched_to_an_event():
    loose = FigureThresholds(chart=0.90)
    strict = FigureThresholds(chart=0.97)
    choice = choose_thresholds([
        (loose, Tally(correct=10, rejected=9), Tally(wrong_event_unknown=1)),
        (strict, Tally(correct=5, not_accepted=5, rejected=10), Tally()),
    ])
    assert choice is not None and choice[0] == strict


def test_sweep_picks_chart_threshold_that_avoids_wrong_event():
    q3 = figure("q3#p5", "tsmc-2026q3", period=None, text="營收趨勢")
    q4 = figure("q4#p5", "tsmc-2026q4", period=None, text="營收趨勢")
    holdout = figure("h#p5", "holdout", text="營收趨勢 3Q26")
    prepared = [
        # 截圖是 q3，但 q4 分數較高：門檻太低時會配到別場
        Prepared(query(q3), [FigureHit(q4, 0.960), FigureHit(q3, 0.950)], "營收趨勢"),
        Prepared(query(q4), [FigureHit(q4, 0.990)], "營收趨勢"),
        Prepared(query(holdout, known=False), [FigureHit(q4, 0.900)], "營收趨勢"),
    ]
    thresholds = calibrate(prepared)
    assert thresholds is not None
    tally = Tally.of(score_outcome(item.query, evaluate(item, thresholds)) for item in prepared)
    assert tally.wrong_event == tally.wrong_event_unknown == 0
    assert (tally.accept_rate, tally.reject_rate) == (0.5, 1.0)
    # 門檻 ≤ 0.95 時 margin 要夠大讓 q3 變成 ambiguous 才不會錯場次；平手取最低的圖表門檻，
    # 0.900 會讓未收錄圖配到 q4，所以是 0.901
    assert (thresholds.chart, thresholds.margin) == (0.901, 0.01)


def test_each_kind_picks_its_own_thresholds():
    photo = figure("photo", "tsmc-2026q3", kind="photo", text="")
    photo_holdout = figure("photo-h", "holdout", kind="photo", text="")
    chart = figure("chart", "tsmc-2026q3", period=None, text="營收趨勢")
    chart_holdout = figure("chart-h", "holdout", period=None, text="營收趨勢")
    prepared = [
        Prepared(query(photo), [FigureHit(photo, 0.80)], None),
        Prepared(query(photo_holdout, known=False), [FigureHit(photo, 0.70)], None),
        Prepared(query(chart), [FigureHit(chart, 0.95)], "營收趨勢"),
        # 未收錄圖表比真截圖還像 KB：圖表這邊只能全部拒答，不該拖累照片門檻
        Prepared(query(chart_holdout, known=False), [FigureHit(chart, 0.97)], "營收趨勢"),
    ]
    thresholds = calibrate(prepared)
    assert thresholds is not None
    assert thresholds.photo == 0.701
    assert thresholds.chart == 0.971


def test_ocr_gate_counts_confirmed_and_wrong_quarter_confirmations():
    q3 = figure("q3#p5", "tsmc-2026q3", text="3Q26 營收趨勢")
    # 標題不同也要算：讀錯季就可能被別場任何同季的圖確認
    q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4", text="4Q26 資本支出")
    generic = figure("q3#p2", "tsmc-2026q3", text="免責聲明")
    texts = {
        ("q3#p5", "webpage"): "營收趨勢\n2Q26 3Q26",
        # 把 3 讀成 4：對自己是 rejected，對別場的 2026Q4 圖卻是 confirmed
        ("q3#p5", "video"): "營收趨勢\n2Q26 4Q26",
        ("q4#p5", "webpage"): "資本支出\n4Q26",
        ("q3#p2", "webpage"): "免責聲明",
    }
    rows = gate_rows([q3, q4, generic], texts)
    assert {row["figure_id"] for row in rows} == {"q3#p5", "q4#p5"}
    summary = gate_summary(rows)
    assert summary["all"] == {"n": 3, "confirmed": 2, "confirmed_rate": 2 / 3,
                              "wrong_confirmed": 1}
    assert summary["by_variant"]["video"]["wrong_confirmed"] == 1
    assert summary["passed"] is False
