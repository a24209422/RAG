import subprocess
import sys

import pytest

from news_rag.figures.ocr import parse_periods, period_verdict, title_similarity


@pytest.mark.parametrize("text, expected", [
    ("3Q26 Revenue by Platform", {"2026Q3"}),
    ("2026 年第三季營收", {"2026Q3"}),
    ("Q3 FY27 Data Center", {"FY2027Q3"}),
    ("Third Quarter 2026", {"2026Q3"}),
    ("Safe Harbor Notice", set()),
])
def test_parse_periods(text, expected):
    assert parse_periods(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("3Q'26 Results", {"2026Q3"}),
    ("Q3 2026 Highlights", {"2026Q3"}),
    ("Q3'26 Gross Margin", {"2026Q3"}),
    ("2026年第3季", {"2026Q3"}),
    ("Q3 FY2027", {"FY2027Q3"}),
    ("FY27 Q3 Revenue", {"FY2027Q3"}),
    ("1Q26 2Q26 3Q26 4Q26", {"2026Q1", "2026Q2", "2026Q3", "2026Q4"}),
])
def test_parse_periods_other_formats(text, expected):
    assert parse_periods(text) == expected


@pytest.mark.parametrize("text", ["FY27 Q3", "Q3 FY27", "Q3 FY2027", "FY2027 Q3"])
def test_fiscal_period_does_not_also_produce_calendar_period(text):
    # 同一段文字同時算出 FY 與日曆季，會讓「格式不混用」的判斷失效
    assert parse_periods(text) == {"FY2027Q3"}


def test_period_rule_uses_latest_period_in_screenshot():
    trend = {"2026Q1", "2026Q2", "2026Q3", "2026Q4"}
    assert period_verdict(trend, "2026Q3") == "rejected"
    assert period_verdict(trend, "2026Q4") == "confirmed"


def test_period_formats_do_not_mix():
    assert period_verdict({"2026Q3"}, "FY2027Q3") == "unknown"
    assert period_verdict({"FY2027Q3"}, "2026Q3") == "unknown"


def test_period_verdict_unknown_and_rejected_cases():
    assert period_verdict({"2026Q3"}, None) == "unknown"
    assert period_verdict(set(), "2026Q3") == "unknown"
    assert period_verdict({"2026Q2"}, "2026Q3") == "rejected"
    assert period_verdict({"FY2027Q3", "2026Q4"}, "FY2027Q3") == "confirmed"


def test_title_similarity_matches_same_title_and_tolerates_ocr_noise():
    page = "Revenue by Platform\nData Center 85%\nGaming 10%"
    assert title_similarity("Revenue by Platform\n3Q26", page) >= 0.8
    assert title_similarity("Revenue by Platfonn", page) >= 0.6
    assert title_similarity("Safe Harbor Notice", page) <= 0.2
    assert title_similarity("anything", "") == 1.0
    assert title_similarity("anything", "  \n\n ") == 1.0

    zh_page = "\n2026 年第三季營收\n先進製程占比"
    assert title_similarity("2026年第三季營收", zh_page) >= 0.8
    assert title_similarity("2026年第三季營权", zh_page) >= 0.6
    assert title_similarity("股東會議程", zh_page) <= 0.2


def test_ocr_module_does_not_import_rapidocr():
    # 用子程序才不會被其他測試已載入的模組干擾
    code = (
        "import sys\n"
        "import news_rag.figures.ocr\n"
        "assert 'rapidocr_onnxruntime' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("text, expected", [
    ("２０２６年第三季", {"2026Q3"}),
    ("２０２６年第３季", {"2026Q3"}),
    ("３Ｑ２６ Revenue", {"2026Q3"}),
])
def test_parse_periods_normalizes_full_width_digits(text, expected):
    # 全形數字若原樣留下，季別不符 PERIOD_PATTERN，字串比大小也會排在最前面
    assert parse_periods(text) == expected


@pytest.mark.parametrize("text", [
    "4Q\n58",
    "Q3\n2026",
    "Q3\n'26",
    "2026\n年第三季",
    "Third\nQuarter 2026",
    "Q3\nFY27",
    "FY27\nQ3",
])
def test_parse_periods_does_not_join_across_ocr_lines(text):
    # OCR 每行是獨立字段，跨行湊起來的季別多半是軸標配上數值，會變成假的「更晚季別」
    assert parse_periods(text) == set()
