import json
import math
from dataclasses import asdict, replace

from news_rag.figures.calibrate_kb import (
    MAIN_VARIANTS,
    Prepared,
    Query,
    Tally,
    _chart_candidates,
    _check_targets,
    _photo_candidates,
    _summarize,
    _verdict_line,
    calibrate,
    choose_thresholds,
    evaluate,
    expected_outcome,
    gate_rows,
    gate_summary,
    photo_twins,
    score_outcome,
    split_half,
)
from news_rag.figures.identify import FigureThresholds, Identification
from news_rag.figures.kb_store import FigureHit, KbFigure, replace_source
from news_rag.import_news import import_jsonl
from news_rag.store import NewsStore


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
    # keynote 頁沒有數字，辨識只會列出可能場次：沒收錄的下一場 keynote 版面一樣像
    assert expected_outcome(single_event, kb) == "ambiguous"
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
    assert score_outcome(unknown_chart, Identification("not_found")) == "rejected"
    assert score_outcome(
        unknown_chart, Identification("matched", FigureHit(other_event, 0.99))
    ) == "wrong_event_unknown"

    tally = Tally.of(["correct", "wrong_event", "not_accepted", "rejected",
                      "wrong_event_unknown"])
    assert tally.wrong_event == 1
    assert tally.wrong_event_unknown == 1
    assert tally.accept_rate == 1 / 3
    # 未收錄圖被配到某場算進拒答率分母
    assert tally.reject_rate == 1 / 2


def test_threshold_choice_rejects_any_wrong_event():
    best_but_wrong = FigureThresholds(chart=0.90)
    safe = FigureThresholds(chart=0.95)
    safe_higher = FigureThresholds(chart=0.96)
    good = Tally(correct=8, not_accepted=2, rejected=9, wrong_event_unknown=1)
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
    q3 = figure("q3#p5", "tsmc-2026q3", text="營收趨勢 1,494.3 59.5 37.2")
    q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4", text="營收趨勢 1,620.1 61.3 39.8")
    holdout = figure("h#p5", "holdout", text="營收趨勢 3Q26")
    prepared = [
        # 截圖是 q3，q4 分數較高但數字對不上
        Prepared(query(q3), [FigureHit(q4, 0.960), FigureHit(q3, 0.950)],
                 "營收趨勢 1,494.3 59.5 37.2"),
        Prepared(query(q4), [FigureHit(q4, 0.990)], "營收趨勢 1,620.1 61.3 39.8"),
        # 未收錄的那一頁剛好讀到 q4 的數字：門檻太低就會配到 q4
        Prepared(query(holdout, known=False), [FigureHit(q4, 0.900)],
                 "營收趨勢 1,620.1 61.3 39.8"),
    ]
    thresholds = calibrate(prepared)
    assert thresholds is not None
    tally = Tally.of(score_outcome(item.query, evaluate(item, thresholds)) for item in prepared)
    assert tally.wrong_event == tally.wrong_event_unknown == 0
    assert (tally.accept_rate, tally.reject_rate) == (1.0, 1.0)
    # 平手取最低的圖表門檻，0.900 會讓未收錄圖配到 q4，所以是 0.901
    assert thresholds.chart == 0.901


def test_each_kind_picks_its_own_thresholds():
    photo = figure("photo", "tsmc-2026q3", kind="photo", text="")
    photo_holdout = figure("photo-h", "holdout", kind="photo", text="")
    chart = figure("chart", "tsmc-2026q3", text="營收趨勢 1,494.3 59.5 37.2")
    chart_holdout = figure("chart-h", "holdout", text="營收趨勢 1,494.3 59.5 37.2")
    shot = "營收趨勢 1,494.3 59.5 37.2"
    prepared = [
        Prepared(query(photo), [FigureHit(photo, 0.80)], None),
        Prepared(query(photo_holdout, known=False), [FigureHit(photo, 0.70)], None),
        Prepared(query(chart), [FigureHit(chart, 0.95)], shot),
        # 未收錄圖表比真截圖還像 KB：圖表這邊只能全部拒答，不該拖累照片門檻
        Prepared(query(chart_holdout, known=False), [FigureHit(chart, 0.97)], shot),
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


def test_same_event_other_photo_counts_as_correct_event():
    target = figure("gtc-a", "gtc-2026", kind="photo", text="")
    same_event = figure("gtc-b", "gtc-2026", kind="photo", text="")
    other_event = figure("computex", "computex-2026", kind="photo", text="")
    known = query(target)
    # 回答引用的新聞相同，對使用者來說就是答對，但和認出原圖分開計數
    assert score_outcome(
        known, Identification("matched", FigureHit(same_event, 0.9))) == "correct_event"
    assert score_outcome(
        known, Identification("matched", FigureHit(other_event, 0.9))) == "wrong_event"

    tally = Tally.of(["correct", "correct_event", "not_accepted", "wrong_event"])
    assert tally.correct_event == 1
    assert tally.known == 4
    assert tally.accept_rate == 0.5


def test_unknown_ambiguous_counts_as_refusal():
    q3 = figure("q3#p5", "tsmc-2026q3")
    q4 = figure("q4#p5", "tsmc-2026q4", period="2026Q4")
    both = [FigureHit(q3, 0.99), FigureHit(q4, 0.98)]
    readable = query(figure("h#p5", "holdout", text="營收趨勢 1,494.3 59.5 37.2"), known=False)
    unreadable = query(figure("h#p2", "holdout", text="免責聲明"), known=False)
    photo = query(figure("h-photo", "holdout", kind="photo", text=""), known=False)
    for unknown in (readable, unreadable, photo):
        assert score_outcome(unknown, Identification("ambiguous", None, both)) == (
            "refused_ambiguous")

    tally = Tally.of(["rejected", "refused_ambiguous", "refused_ambiguous",
                      "wrong_event_unknown"])
    assert tally.unknown == 4
    assert tally.reject_rate == 3 / 4


def _rows(figure_, outcomes, *, known=True):
    return [(Prepared(query(figure_, known=known, variant=variant), [], None), outcome)
            for variant, outcome in outcomes.items()]


def test_recompress_excluded_from_acceptance_but_wrong_still_fails():
    chart = figure("q3#p5", "tsmc-2026q3")
    holdout = figure("h#p5", "holdout")
    main = {variant: "correct" for variant in MAIN_VARIANTS}
    refused = {variant: "rejected" for variant in (*MAIN_VARIANTS, "recompress")}

    rows = (_rows(chart, {**main, "recompress": "not_accepted"})
            + _rows(holdout, refused, known=False))
    summary = _summarize(rows)
    assert summary["main"]["chart"]["accept_rate"] == 1.0
    assert summary["main"]["chart"]["known"] == 4
    # 拒答率五種截圖都算
    assert summary["main"]["chart"]["unknown"] == 5
    assert summary["recompress"]["chart"]["accept_rate"] == 0.0
    assert _check_targets(summary)["chart"] is True

    wrong = (_rows(chart, {**main, "recompress": "wrong_event"})
             + _rows(holdout, refused, known=False))
    assert _check_targets(_summarize(wrong))["chart"] is False
    wrong_unknown = (_rows(chart, {**main, "recompress": "not_accepted"})
                     + _rows(holdout, {**refused, "recompress": "wrong_event_unknown"},
                             known=False))
    assert _check_targets(_summarize(wrong_unknown))["chart"] is False


def test_threshold_sweep_scores_main_variants_but_guards_recompress():
    own = figure("a#p5", "gtc-2026", period=None, text="Blackwell 1.4 3.6 72.5 25.8")
    other = figure("b#p5", "computex-2026", period=None, text="Blackwell 2.1 4.8 36.5 11.3")
    holdout = figure("h#p5", "holdout", period=None, text="Blackwell")
    # 轉傳壓糊的截圖 OCR 讀錯，數字剛好對上別場：門檻太低就會錯場次
    recompress = Prepared(query(own, variant="recompress"),
                          [FigureHit(other, 0.97), FigureHit(own, 0.95)],
                          "Blackwell 2.1 4.8 36.5 11.3")
    prepared = [
        Prepared(query(own), [FigureHit(own, 0.95)], "Blackwell 1.4 3.6 72.5 25.8"),
        # 即使它不算進接受率也要擋
        recompress,
        Prepared(query(holdout, known=False), [FigureHit(own, 0.50)], "Blackwell"),
    ]
    candidates = list(_chart_candidates(prepared, FigureThresholds()))
    assert {tally.known for _, tally, _ in candidates} == {1}
    assert {tally.unknown for _, tally, _ in candidates} == {1}
    assert any(guard.wrong_event for _, _, guard in candidates)

    thresholds = calibrate(prepared)
    assert thresholds is not None
    assert score_outcome(recompress.query, evaluate(recompress, thresholds)) != "wrong_event"


def test_photo_margin_not_scanned():
    gtc = figure("gtc", "gtc-2026", kind="photo", text="")
    computex = figure("computex", "computex-2026", kind="photo", text="")
    holdout = figure("h", "holdout", kind="photo", text="")
    prepared = [
        Prepared(query(gtc), [FigureHit(gtc, 0.80), FigureHit(computex, 0.79)], None),
        Prepared(query(holdout, known=False), [FigureHit(gtc, 0.50)], None),
    ]
    margins = {thresholds.photo_margin
               for thresholds, _, _ in _photo_candidates(prepared, FigureThresholds())}
    assert margins == {0.035}
    chosen = calibrate(prepared)
    assert chosen is not None
    assert chosen.photo_margin == 0.035


def test_photo_acceptance_has_no_target():
    photo = figure("p", "gtc-2026", kind="photo", text="")
    holdout = figure("h", "holdout", kind="photo", text="")
    known = _rows(photo, {"webpage": "correct", "phone": "correct",
                          "crop": "not_accepted", "video": "not_accepted"})
    refused = {variant: "rejected" for variant in (*MAIN_VARIANTS, "recompress")}
    summary = _summarize(known + _rows(holdout, refused, known=False))
    assert summary["main"]["photo"]["accept_rate"] == 0.5
    assert _check_targets(summary)["photo"] is True

    mismatched = {**refused, "recompress": "wrong_event_unknown"}
    summary = _summarize(known + _rows(holdout, mismatched, known=False))
    assert _check_targets(summary)["photo"] is False


PROFILE = "fake-embedder"


def _seeded_db(tmp_path):
    store = NewsStore(tmp_path / "db.sqlite3")
    batch = tmp_path / "news.jsonl"
    rows = [
        {
            "id": news_id, "url": f"https://example.org/{news_id}", "title": news_id,
            "summary": "發表會重點。", "publisher": "NVIDIA", "source_kind": "company",
            "language": "en", "topics": ["global_ai"], "aliases": ["NVIDIA"],
            "published_at": "2026-06-01T10:00:00+08:00", "source_timezone": "Asia/Taipei",
            "event_id": news_id, "claim_status": "confirmed",
        }
        for news_id in ("gtc-2026", "computex-2026")
    ]
    batch.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import_jsonl(store, batch)
    return store


def test_photo_twins_marks_cross_event_near_duplicates(tmp_path):
    side = math.sqrt(1 - 0.9 * 0.9)

    def photo(figure_id, news_id):
        kb_figure = figure(figure_id, news_id, kind="photo", text="")
        return replace(kb_figure, source_id=figure_id)

    entries = [
        (photo("gtc-render", "gtc-2026"), [1.0, 0.0]),
        # 和 gtc-render 的 cosine 0.9：兩場共用的同一張產品渲染圖
        (photo("computex-render", "computex-2026"), [0.9, side]),
        # 同場次的近似照片不算：認成同場另一張照片本來就算接受
        (photo("gtc-stage", "gtc-2026"), [0.9, -side]),
        (photo("computex-crowd", "computex-2026"), [0.0, 1.0]),
        # 圖表靠數字分季別，不列進照片的雙胞胎
        (replace(figure("computex#p1", "computex-2026"), source_id="computex#p1"),
         [1.0, 0.0]),
    ]
    with _seeded_db(tmp_path).connection() as db:
        for kb_figure, vector in entries:
            replace_source(db, kb_figure.source_id, [(kb_figure, vector)], PROFILE)
        # 別的向量模型算的向量不可比
        other_profile = photo("computex-other-model", "computex-2026")
        replace_source(db, other_profile.source_id, [(other_profile, [1.0, 0.0])], "other")
        twins = photo_twins(db, PROFILE)
    assert twins == {"gtc-render", "computex-render"}


def test_expected_ambiguous_for_chart_page_without_numbers():
    agenda = figure("q3#p1", "tsmc-2026q3", text="議程\n11.1 12.2")
    keynote = figure("gtc#p3", "gtc-2026", period=None, text="Keynote 議程")
    revenue = figure("q3#p5", "tsmc-2026q3", text="營收\n1,494.3 59.5 37.2")
    twin = figure("gtc-render", "gtc-2026", kind="photo", text="")
    single = figure("gtc-stage", "gtc-2026", kind="photo", text="")
    kb = [agenda, keynote, revenue, twin, single]
    twins = {"gtc-render"}
    # 沒有足夠數字：向量分不出是哪一季或哪一場，就算 KB 只有這一場也只能列出來，
    # 有沒有季別都一樣
    assert expected_outcome(agenda, kb, twins) == "ambiguous"
    assert expected_outcome(keynote, kb, twins) == "ambiguous"
    assert expected_outcome(revenue, kb, twins) == "matched"
    assert expected_outcome(twin, kb, twins) == "ambiguous"
    assert expected_outcome(single, kb, twins) == "matched"


def test_verdict_line_says_photo_acceptance_has_no_target():
    line = _verdict_line({"photo": True, "chart": False})
    assert "photo 達標" in line and "chart 未達標" in line
    assert "photo 接受率不設門檻、只報告" in line
    assert "chart 主要四種接受率 ≥ 90%" in line
    assert "各類主要四種接受率" not in line


def test_chart_sweep_has_one_candidate_per_chart_threshold():
    # 圖表已不靠分數差距判斷，margin 拿掉後每個圖表門檻只該有一組候選，不再重複四次
    page = figure("q3#p5", "tsmc-2026q3", text="營收趨勢 1,494.3 59.5 37.2")
    prepared = [Prepared(query(page), [FigureHit(page, 0.950)], "營收趨勢 1,494.3 59.5 37.2")]
    charts = [thresholds.chart for thresholds, _, _ in _chart_candidates(prepared,
                                                                        FigureThresholds())]
    assert len(charts) == len(set(charts))
    assert "margin" not in asdict(FigureThresholds())
