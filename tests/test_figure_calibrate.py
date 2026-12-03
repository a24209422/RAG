from dataclasses import asdict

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
    revenue_q3 = figure("q3#p5", "tsmc-2026q3", text="營收趨勢\n1,494.3 59.5 37.2")
    revenue_q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4",
                        text="營收趨勢\n1,620.1 61.3 39.8")
    trend_q3 = figure("q3#p7", "tsmc-2026q3", text="五季營收\n812.6 905.2 933.7")
    trend_q4 = figure("q4#p7", "tsmc-2026q4", period="2026Q4",
                      text="近五季營收\n933.7 905.2 812.6")
    single_event = figure("gtc#p1", "gtc-2026", period=None, text="Blackwell 架構")
    photo = figure("photo", "tsmc-2026q3", kind="photo", text="")
    kb = [disclaimer_q3, disclaimer_q4, revenue_q3, revenue_q4, trend_q3, trend_q4,
          single_event, photo]

    assert expected_outcome(disclaimer_q3, kb) == "ambiguous"
    # 頁面數字各季不同，OCR 可以分辨場次；標題相同也不影響
    assert expected_outcome(revenue_q3, kb) == "matched"
    # 兩季放了同一張趨勢圖，數字完全一樣，連人看截圖都分不出是哪一場
    assert expected_outcome(trend_q3, kb) == "ambiguous"
    # 沒有數字但也沒有別場次的同標題頁，向量就能找到唯一答案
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
    readable = query(figure("h#p3", "holdout", text="營收趨勢 1,494.3 59.5 37.2"), known=False)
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


def test_thresholds_no_longer_sweep_title():
    assert "title" not in asdict(FigureThresholds())


def test_ocr_gate_counts_number_overlap_confirmations():
    q3 = figure("q3#p5", "tsmc-2026q3", text="營收趨勢\n1,494.3 59.5 37.2 812.6")
    # 標題不同也要算：截圖數字對上別場任何一頁，辨識時就可能被確認成那一頁
    q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4",
                text="資本支出\n1,494.3 59.5 37.2 905.2 933.7")
    q2 = figure("q2#p5", "tsmc-2026q2", period="2026Q2", text="營收趨勢\n1,494.3 59.5 37.2")
    generic = figure("q3#p2", "tsmc-2026q3", text="免責聲明")
    texts = {
        ("q3#p5", "webpage"): "營收趨勢\n1,494.3 59.5 37.2 812.6",
        # 截圖多讀到別場才有的 905.2、933.7：別場 overlap 比自己高，就是錯季
        ("q3#p5", "video"): "營收趨勢\n1,494.3 59.5 37.2 812.6 905.2 933.7",
        # 只讀到三季都有的數字：自己與 q4、q2 並列，不算錯季，另外計數
        ("q3#p5", "phone"): "營收趨勢\n1,494.3 59.5 37.2",
        ("q3#p2", "webpage"): "免責聲明",
    }
    rows = gate_rows([q3, q4, q2, generic], texts)
    by_key = {(row["figure_id"], row["variant"]): row for row in rows}
    assert set(by_key) == {("q3#p5", "webpage"), ("q3#p5", "video"), ("q3#p5", "phone"),
                           ("q3#p2", "webpage")}
    webpage = by_key[("q3#p5", "webpage")]
    assert (webpage["overlap"], webpage["numeric_page"], webpage["verdict"]) == (
        4, True, "confirmed")
    assert webpage["wrong_confirmed"] == [] and webpage["tied"] == []
    assert by_key[("q3#p5", "video")]["wrong_confirmed"] == ["q4#p5"]
    phone = by_key[("q3#p5", "phone")]
    assert phone["wrong_confirmed"] == []
    assert phone["tied"] == ["q4#p5", "q2#p5"]
    generic_row = by_key[("q3#p2", "webpage")]
    assert (generic_row["numeric_page"], generic_row["verdict"]) == (False, "unknown")

    summary = gate_summary(rows)
    # 非數字頁不進分母，只另外列出張數
    assert summary["all"] == {"n": 3, "confirmed": 3, "confirmed_rate": 1.0, "ties": 1,
                              "wrong_confirmed": 1, "non_numeric": 1}
    assert summary["by_variant"]["video"]["wrong_confirmed"] == 1
    assert summary["by_variant"]["phone"]["ties"] == 1
    assert summary["passed"] is False

    without_wrong = gate_summary([row for row in rows if row["variant"] != "video"])
    assert without_wrong["passed"] is True


def test_ocr_gate_rejects_screenshot_whose_numbers_miss_own_page():
    q3 = figure("q3#p5", "tsmc-2026q3", text="營收趨勢\n1,494.3 59.5 37.2")
    rows = gate_rows([q3], {("q3#p5", "webpage"): "營收趨勢\n1,620.1 61.3 39.8"})
    assert rows[0]["verdict"] == "rejected"
    assert gate_summary(rows)["all"]["confirmed_rate"] == 0.0
    assert gate_summary(rows)["passed"] is False


def _gate_row(variant, *, figure_id="q3#p5", wrong=(), confirmed=True, numeric=True):
    return {"figure_id": figure_id, "variant": variant, "period": "2026Q3", "overlap": 4,
            "numeric_page": numeric, "verdict": "confirmed" if confirmed else "unknown",
            "wrong_confirmed": list(wrong), "tied": []}


def test_gate_passes_on_main_variants_even_if_recompress_wrong():
    rows = [_gate_row(variant) for variant in ("webpage", "phone", "crop", "video")]
    rows.append(_gate_row("recompress", wrong=["q4#p5"]))
    summary = gate_summary(rows)
    assert summary["passed"] is True
    assert summary["recompress"]["wrong_confirmed"] == 1
    assert summary["main"]["wrong_confirmed"] == 0
    assert summary["main"]["confirmed_rate"] == 1.0


def test_gate_fails_on_any_wrong_in_main_variants():
    rows = [_gate_row(variant) for variant in ("phone", "crop", "video")]
    # 非數字頁的錯季也算：任何截圖讓別季被確認都是硬性失敗
    rows.append(_gate_row("webpage", figure_id="q3#p2", wrong=["q4#p2"], numeric=False,
                          confirmed=False))
    assert gate_summary(rows)["passed"] is False
