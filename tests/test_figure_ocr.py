import subprocess
import sys

from news_rag.figures.kb_store import KbFigure
from news_rag.figures.ocr import number_tokens, page_numbers, title_similarity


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


def test_number_tokens_skip_years_ticks_and_single_digits():
    # 年份與座標軸刻度每季簡報都一樣，個位數多半是頁碼或圖例編號，都不能當季別證據
    text = "Revenue 1,494.3 in 2026, margin 59.5%, axis 100 200 7"
    assert number_tokens(text) == {"1494.3", "59.5"}
    assert number_tokens("５９．５") == {"59.5"}


def test_number_tokens_strip_quarter_labels():
    # 季別標籤裡的兩位數（25、23）每季都不同，留著會讓數字比對把標籤當內容；
    # OCR 會把座標軸標籤連成一串，所以不能依賴字邊界
    text = "4Q25 Revenue 1Q232Q233Q23 Q1 FY27 FY2027 1H26 margin 59.5%"
    assert number_tokens(text) == {"59.5"}


def test_page_numbers_merge_pdf_text_and_ocr():
    figure = KbFigure(
        id="deck#p1", news_id="n", kind="chart", source_id="deck", page=1, period=None,
        sha256="0" * 64, text="Revenue 59.5", credit="TSMC", source_url="https://example.org",
        ocr_text="12.3 45.6",
    )
    assert page_numbers(figure) == {"59.5", "12.3", "45.6"}
