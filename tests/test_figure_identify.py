import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime

from PIL import Image

from news_rag.figures.identify import FigureThresholds, decide, identify
from news_rag.figures.kb_store import FigureHit, KbFigure, replace_source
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


def seeded_store(tmp_path, name="db.sqlite3", topics=None):
    topics = topics or {}
    store = NewsStore(tmp_path / name)
    batch = tmp_path / f"{name}.jsonl"
    rows = [
        {
            "id": news_id, "url": f"https://example.org/{news_id}",
            "title": f"台積電法說 {news_id}", "summary": "法說會重點。",
            "publisher": "TSMC", "source_kind": "company", "language": "zh",
            "topics": [topics.get(news_id, "taiwan_supply_chain")], "aliases": ["台積電"],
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


def run(db, ocr, *, upper=UPPER, topic=None):
    return identify(
        db, Image.new("RGB", (8, 8)), embedder=FakeEmbedder(), ocr=ocr, upper=upper,
        profile_key=PROFILE, thresholds=FigureThresholds(), topic=topic,
    )


# 只看得到 2026Q2（7 月）以前的新聞，2026Q3、Q4 都還沒公開
BEFORE_Q3 = visibility_upper(date(2026, 9, 1), datetime(2027, 2, 1, tzinfo=UTC))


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


def test_keynote_page_from_single_event_without_numbers_is_ambiguous(tmp_path):
    # keynote 頁沒有季別，但同樣分不出是今年還是沒收錄的明年那場，數字不足就不能給
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("p2", "tsmc-2026q3", period=None, text="免責聲明"), 0.990),
            (figure("p9", "tsmc-2026q3", period=None, text="免責聲明"), 0.986))
        result = run(db, FakeOcr("免責聲明"))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.id for hit in result.candidates] == ["p2"]


def test_chart_confirmed_by_number_overlap_beats_higher_score(tmp_path):
    ocr = FakeOcr("營收趨勢\n1,494.3\n59.5%\n37.2")
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q3", "tsmc-2026q3", text="營收趨勢\n1,494.3 59.5% 37.2 812.6"), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4",
                    text="營收趨勢\n1,620.1 61.3% 39.8 905.2"), 0.995))
        result = run(db, ocr)
    assert result.status == "matched"
    assert result.hit.figure.id == "q3"
    assert ocr.calls == 1


def test_guidance_page_listing_next_quarter_is_not_wrong_quarter(tmp_path):
    # 3Q26 簡報的展望頁寫的是 4Q26 的預估，這些數字只出現在 3Q26 這份
    guidance = figure("q3-guidance", "tsmc-2026q3",
                      text="4Q26 Guidance\nRevenue 32.2 to 33.4 billion\n"
                           "Gross margin 59.5 to 61.5")
    actual = figure("q4-revenue", "tsmc-2026q4", period="2026Q4",
                    text="4Q26 Revenue\n33.73 billion\nGross margin 62.3 net income 16.42")
    with seeded_store(tmp_path).connection() as db:
        add(db, (guidance, 0.990), (actual, 0.995))
        result = run(db, FakeOcr("4Q26 Guidance\n32.2 33.4\n59.5 61.5"))
    assert result.status == "matched"
    assert result.hit.figure.id == "q3-guidance"


def test_same_numbers_in_two_events_is_ambiguous(tmp_path):
    trend = "營收趨勢\n1,494.3 1,620.1 1,733.8"
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q3", "tsmc-2026q3", text=trend), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4", text=trend), 0.950))
        result = run(db, FakeOcr("營收趨勢 1,494.3 1,620.1 1,733.8"))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert {hit.figure.news_id for hit in result.candidates} == {"tsmc-2026q3", "tsmc-2026q4"}


def test_keynote_page_without_numbers_is_ambiguous_even_far_ahead(tmp_path):
    # 分數領先再多也只代表版面像：沒收錄的那場 keynote 一樣能拿到很高的分數
    shot = FakeOcr("Earnings Conference\n1,494.3 59.5 37.2")
    q3 = figure("q3", "tsmc-2026q3", period=None, text="Earnings Conference")
    q4 = figure("q4", "tsmc-2026q4", period=None, text="Earnings Conference")
    with seeded_store(tmp_path, "near.sqlite3").connection() as db:
        add(db, (q3, 0.990), (q4, 0.985))
        near = run(db, shot)
    with seeded_store(tmp_path, "far.sqlite3").connection() as db:
        add(db, (q3, 0.990), (q4, 0.700))
        far = run(db, shot)
    assert near.status == "ambiguous"
    assert {hit.figure.id for hit in near.candidates} == {"q3", "q4"}
    assert far.status == "ambiguous"
    assert far.hit is None
    assert {hit.figure.id for hit in far.candidates} == {"q3"}


def test_screenshot_numbers_not_on_page_reject_candidate(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db, (figure("q4", "tsmc-2026q4", period="2026Q4",
                        text="營收趨勢\n1,620.1 61.3% 39.8 905.2"), 0.995))
        result = run(db, FakeOcr("營收趨勢\n1,494.3 59.5% 37.2"))
    assert result.status == "not_found"
    assert result.hit is None


def test_same_event_pages_pick_most_distinct_numbers(tmp_path):
    # 1,494.3、59.5、37.2 兩場都有，只有其餘的獨有數字算數；同場次的頁不互相抵銷
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("p5", "tsmc-2026q3", text="1,494.3 59.5 37.2 812.6 905.2 933.7"), 0.995),
            (figure("p6", "tsmc-2026q3",
                    text="1,494.3 59.5 37.2 812.6 905.2 933.7 1,021.4"), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4", text="1,494.3 59.5 37.2"), 0.999))
        result = run(db, FakeOcr("1,494.3 59.5 37.2 812.6 905.2 933.7 1,021.4"))
    assert result.status == "matched"
    assert result.hit.figure.id == "p6"


def test_chart_confirmed_by_ocr_numbers_when_pdf_text_has_none(tmp_path):
    # 圖片型投影片的 PDF 文字層沒有數字，頁面的數字只在 KB 收錄時跑的 OCR 裡
    page = figure("q3", "tsmc-2026q3", text="營收趨勢")
    page = replace(page, ocr_text="1,494.3 59.5 37.2")
    other = figure("q4", "tsmc-2026q4", period="2026Q4", text="營收趨勢")
    other = replace(other, ocr_text="1,620.1 61.3 39.8")
    with seeded_store(tmp_path).connection() as db:
        add(db, (page, 0.990), (other, 0.995))
        result = run(db, FakeOcr("營收趨勢\n1,494.3 59.5 37.2"))
    assert result.status == "matched"
    assert result.hit.figure.id == "q3"


# 兩季同版面的趨勢頁：共用的歷史季數字與各季獨有的數字
SHARED = ["11.1", "12.2", "13.3", "14.4", "15.5", "16.6"]
ONLY_Q4 = ["21.1", "22.2", "23.3"]
ONLY_Q2 = ["31.1", "32.2", "33.3"]
UNSEEN = ["41.1", "42.2", "43.3", "44.4", "45.5", "46.6"]


def trend_hits():
    q4 = figure("q4#p7", "tsmc-2026q4", period="2026Q4", text=" ".join(SHARED + ONLY_Q4))
    q2 = figure("q2#p7", "tsmc-2026q2", period="2026Q2", text=" ".join(SHARED + ONLY_Q2))
    return [FigureHit(q4, 0.99), FigureHit(q2, 0.98)]


def decide_text(hits, text):
    return decide(hits, thresholds=FigureThresholds(), read_text=lambda: text)


def test_shared_history_numbers_do_not_confirm_unseen_quarter():
    # 沒收錄的鄰季截圖：讀到的是兩季共用的歷史數字，加上兩頁都沒有的自己那季數字
    result = decide_text(trend_hits(), " ".join(SHARED + UNSEEN[:2]))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.news_id for hit in result.candidates] == ["tsmc-2026q4", "tsmc-2026q2"]


def test_distinct_numbers_confirm_quarter():
    q4, q2 = trend_hits()
    # 分數較高的是別季，但只有 q4 的獨有數字對上
    hits = [FigureHit(q2.figure, 0.99), FigureHit(q4.figure, 0.98)]
    result = decide_text(hits, " ".join(SHARED + ONLY_Q4))
    assert result.status == "matched"
    assert result.hit.figure.id == "q4#p7"


def test_two_distinct_numbers_do_not_confirm_unseen_quarter():
    # 只對上 2 個獨有數字可能是巧合，覆蓋率夠高也不能據此給季別
    result = decide_text(trend_hits(), " ".join(SHARED + ONLY_Q4[:2] + UNSEEN[:2]))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert {hit.figure.news_id for hit in result.candidates} == {"tsmc-2026q4", "tsmc-2026q2"}


def test_rival_event_with_equal_distinct_numbers_is_ambiguous():
    # 兩季的獨有數字都讀到一樣多，分數高的那季也不能勝出
    result = decide_text(trend_hits(), " ".join(SHARED + ONLY_Q4 + ONLY_Q2))
    assert result.status == "ambiguous"
    assert result.hit is None
    assert {hit.figure.news_id for hit in result.candidates} == {"tsmc-2026q4", "tsmc-2026q2"}


def test_low_coverage_is_ambiguous():
    # 獨有數字都讀到了，但截圖還有一堆這頁沒有的數字，比較像是沒收錄的別季
    result = decide_text(trend_hits(), " ".join(SHARED + ONLY_Q4 + UNSEEN))
    assert result.status == "ambiguous"
    assert {hit.figure.news_id for hit in result.candidates} == {"tsmc-2026q4", "tsmc-2026q2"}


def test_neighbor_below_threshold_still_counts_as_shared():
    # 鄰季頁分數低於圖表門檻被濾掉，但它的數字仍要拿來扣除：
    # 只看過門檻的那頁，兩季共有的數字會被當成這頁獨有
    q4 = figure("q4#p7", "tsmc-2026q4", period="2026Q4", text=" ".join(SHARED[:3] + ONLY_Q4))
    q2 = figure("q2#p7", "tsmc-2026q2", period="2026Q2", text=" ".join(SHARED[:3] + ONLY_Q2))
    hits = [FigureHit(q4, 0.99), FigureHit(q2, 0.90)]
    result = decide_text(hits, " ".join(SHARED[:3] + UNSEEN[:2]))
    assert result.status == "ambiguous"
    assert result.hit is None


def test_coverage_half_required():
    # 獨有重疊 3，扣除共有後截圖還有 7 個數字，覆蓋率 0.43 不夠
    result = decide_text(trend_hits(), " ".join(ONLY_Q4 + UNSEEN[:4]))
    assert result.status == "ambiguous"
    assert result.hit is None


def test_period_page_without_numbers_is_ambiguous_even_alone():
    agenda = figure("q3#p2", "tsmc-2026q3", text="Agenda")
    result = decide_text([FigureHit(agenda, 0.99)], "Agenda")
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.id for hit in result.candidates] == ["q3#p2"]


def test_keynote_page_without_numbers_is_ambiguous():
    gtc = figure("gtc#p3", "gtc-2026", period=None, text="Blackwell")
    computex = figure("computex#p3", "computex-2026", period=None, text="Blackwell")
    pair = decide_text([FigureHit(gtc, 0.990), FigureHit(computex, 0.970)], "Blackwell")
    alone = decide_text([FigureHit(gtc, 0.990)], "Blackwell 2027")
    assert pair.status == "ambiguous"
    assert [hit.figure.id for hit in pair.candidates] == ["gtc#p3", "computex#p3"]
    assert alone.status == "ambiguous"
    assert alone.hit is None
    assert [hit.figure.id for hit in alone.candidates] == ["gtc#p3"]


def test_keynote_page_with_distinct_numbers_still_matches():
    gtc = figure("gtc#p3", "gtc-2026", period=None, text="Blackwell 1.4 3.6 72.5 25.8")
    computex = figure("computex#p3", "computex-2026", period=None,
                      text="Blackwell 2.1 4.8 36.5 11.3")
    result = decide_text([FigureHit(computex, 0.990), FigureHit(gtc, 0.985)],
                         "Blackwell 1.4 3.6 72.5 25.8")
    assert result.status == "matched"
    assert result.hit.figure.id == "gtc#p3"


def _no_ocr():
    raise AssertionError("照片不應該跑 OCR")


def test_photo_near_other_event_is_ambiguous():
    gtc = figure("gtc-photo", "gtc-2026", kind="photo", text="")
    computex = figure("computex-photo", "computex-2026", kind="photo", text="")
    thresholds = FigureThresholds(photo=0.7, photo_margin=0.035)
    result = decide([FigureHit(gtc, 0.80), FigureHit(computex, 0.78)], thresholds=thresholds,
                    read_text=_no_ocr)
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.id for hit in result.candidates] == ["gtc-photo", "computex-photo"]


def test_photo_same_event_neighbors_still_match():
    first = figure("gtc-a", "gtc-2026", kind="photo", text="")
    second = figure("gtc-b", "gtc-2026", kind="photo", text="")
    other = figure("computex-photo", "computex-2026", kind="photo", text="")
    thresholds = FigureThresholds(photo=0.7, photo_margin=0.035)
    result = decide([FigureHit(first, 0.80), FigureHit(second, 0.79), FigureHit(other, 0.70)],
                    thresholds=thresholds, read_text=_no_ocr)
    assert result.status == "matched"
    assert result.hit.figure.id == "gtc-a"


def test_cutoff_hiding_neighbour_quarter_does_not_confirm_unseen_quarter(tmp_path):
    # 截止日把鄰季藏起來後，兩季共用的歷史數字若只跟看得到的那季比，會全變成它「獨有」，
    # 沒收錄的季別就被確認成看得到的那季；辨識要在整個 KB 上做，可見性只套在結果
    q2 = figure("q2#p7", "tsmc-2026q2", period="2026Q2", text=" ".join(SHARED + ONLY_Q2))
    q3 = figure("q3#p7", "tsmc-2026q3", period="2026Q3", text=" ".join(SHARED + ONLY_Q4))
    with seeded_store(tmp_path).connection() as db:
        add(db, (q2, 0.99), (q3, 0.98))
        result = run(db, FakeOcr(" ".join(SHARED + UNSEEN[:2])), upper=BEFORE_Q3)
    assert result.status == "ambiguous"
    assert result.hit is None
    assert [hit.figure.id for hit in result.candidates] == ["q2#p7"]


def test_matched_figure_newer_than_cutoff_is_not_found(tmp_path):
    q2 = figure("q2#p7", "tsmc-2026q2", period="2026Q2", text=" ".join(SHARED + ONLY_Q2))
    q3 = figure("q3#p7", "tsmc-2026q3", period="2026Q3", text=" ".join(SHARED + ONLY_Q4))
    shot = FakeOcr(" ".join(SHARED + ONLY_Q4))
    with seeded_store(tmp_path).connection() as db:
        add(db, (q2, 0.99), (q3, 0.98))
        visible = run(db, shot)
        hidden = run(db, shot, upper=BEFORE_Q3)
    assert visible.status == "matched"
    assert visible.hit.figure.id == "q3#p7"
    # 認出的是截止日之後才公開的那季：不能退而求其次給看得到的鄰季，也不透露未來那季
    assert hidden.status == "not_found"
    assert hidden.hit is None
    assert hidden.candidates == []


def test_ambiguous_candidates_are_filtered_by_cutoff(tmp_path):
    with seeded_store(tmp_path).connection() as db:
        add(db,
            (figure("q1", "tsmc-2026q1", period="2026Q1", text="免責聲明"), 0.984),
            (figure("q2", "tsmc-2026q2", period="2026Q2", text="免責聲明"), 0.986),
            (figure("q3", "tsmc-2026q3", period="2026Q3", text="免責聲明"), 0.990),
            (figure("q4", "tsmc-2026q4", period="2026Q4", text="免責聲明"), 0.988))
        result = run(db, FakeOcr("免責聲明"), upper=BEFORE_Q3)
        before_all = run(db, FakeOcr("免責聲明"),
                         upper=visibility_upper(date(2026, 1, 1), datetime(2027, 2, 1, tzinfo=UTC)))
    assert result.status == "ambiguous"
    assert [hit.figure.news_id for hit in result.candidates] == ["tsmc-2026q2", "tsmc-2026q1"]
    assert before_all.status == "not_found"
    assert before_all.candidates == []


def test_topic_filter_cannot_cause_cross_topic_match(tmp_path):
    # 同上，只是鄰季被主題篩掉而不是被截止日藏起來
    q2 = figure("q2#p7", "tsmc-2026q2", period="2026Q2", text=" ".join(SHARED + ONLY_Q2))
    q3 = figure("q3#p7", "tsmc-2026q3", period="2026Q3", text=" ".join(SHARED + ONLY_Q4))
    store = seeded_store(tmp_path, topics={"tsmc-2026q3": "global_ai"})
    with store.connection() as db:
        add(db, (q2, 0.99), (q3, 0.98))
        unseen = run(db, FakeOcr(" ".join(SHARED + UNSEEN[:2])), topic="taiwan_supply_chain")
        other_topic = run(db, FakeOcr(" ".join(SHARED + ONLY_Q4)), topic="taiwan_supply_chain")
        own_topic = run(db, FakeOcr(" ".join(SHARED + ONLY_Q4)), topic="global_ai")
    assert unseen.status == "ambiguous"
    assert [hit.figure.id for hit in unseen.candidates] == ["q2#p7"]
    assert other_topic.status == "not_found"
    assert own_topic.status == "matched"
    assert own_topic.hit.figure.id == "q3#p7"
