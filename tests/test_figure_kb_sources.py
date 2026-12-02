import json
from pathlib import Path

import pytest

from news_rag.figures.kb_sources import FigureSource, read_sources


def _row(**overrides) -> dict:
    row = {
        "id": "x1",
        "news_id": "n1",
        "kind": "photo",
        "source_url": "https://example.com/page",
        "file_url": "https://example.com/a.jpg",
        "credit": "TSMC",
        "license_note": "新聞稿附圖",
        "caption": "說明",
    }
    row.update(overrides)
    return row


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "sources.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def test_deck_requires_period_and_photo_requires_caption(tmp_path):
    path = _write(tmp_path, [
        _row(id="deck-no-period", kind="deck", caption=None),
        _row(id="photo-no-caption", kind="photo", caption=None),
        _row(id="image-no-caption", kind="image", caption=None),
    ])
    with pytest.raises(ValueError) as error:
        read_sources(path)
    message = str(error.value)
    assert "deck-no-period" in message
    assert "photo-no-caption" in message
    assert "image-no-caption" in message


def test_keynote_deck_has_no_period(tmp_path):
    # 發表會簡報沒有季別；季報簡報漏填季別仍要擋下，所以用不同種類區分而不是放寬 deck
    ok = _write(tmp_path, [_row(id="gtc", kind="keynote", caption=None)])
    assert [s.kind for s in read_sources(ok)] == ["keynote"]
    bad = _write(tmp_path, [_row(id="gtc-period", kind="keynote", period="2026Q1", caption=None)])
    with pytest.raises(ValueError, match="gtc-period"):
        read_sources(bad)


def test_period_format(tmp_path):
    ok = _write(tmp_path, [
        _row(id="a", kind="deck", period="2026Q3", caption=None),
        _row(id="b", kind="deck", period="FY2027Q3", caption=None),
    ])
    assert [s.period for s in read_sources(ok)] == ["2026Q3", "FY2027Q3"]
    for bad in ("3Q26", "2026Q5"):
        path = _write(tmp_path, [_row(id="bad", kind="deck", period=bad, caption=None)])
        with pytest.raises(ValueError, match="bad"):
            read_sources(path)


def test_duplicate_ids_and_bad_pages_listed_together(tmp_path):
    path = _write(tmp_path, [
        _row(id="dup"),
        _row(id="dup"),
        _row(id="zero-page", kind="deck", period="2026Q3", pages=[0, 2], caption=None),
    ])
    with pytest.raises(ValueError) as error:
        read_sources(path)
    message = str(error.value)
    assert "dup" in message
    assert "zero-page" in message


def test_round_trip_keeps_order(tmp_path):
    rows = [
        _row(id="c"),
        _row(id="a", kind="deck", period="FY2027Q1", pages=[1, 5], caption=None),
        _row(id="b", kind="image"),
    ]
    sources = read_sources(_write(tmp_path, rows))
    assert [s.id for s in sources] == ["c", "a", "b"]
    assert all(isinstance(s, FigureSource) for s in sources)
    assert sources[1].pages == [1, 5]
