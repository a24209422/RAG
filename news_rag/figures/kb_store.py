import sqlite3
from collections.abc import Collection
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from typing import Literal

from news_rag.embeddings import _enable_vec, _encode
from news_rag.models import Topic


@dataclass(frozen=True)
class KbFigure:
    id: str
    news_id: str
    kind: Literal["photo", "chart"]
    source_id: str
    page: int | None
    period: str | None
    sha256: str
    text: str
    credit: str
    source_url: str
    # 圖片型投影片的 PDF 文字層幾乎沒有數字，收錄時對頁圖跑 OCR 補上
    ocr_text: str = ""


@dataclass(frozen=True)
class FigureHit:
    figure: KbFigure
    score: float


_COLUMNS = [field.name for field in fields(KbFigure)]

# 辨識要在整個 KB 上做：截止日或主題篩掉鄰季後，共用的數字會被當成剩下那季獨有，
# 門檻也是在全部看得到的條件下校準的
ALL_VISIBLE = datetime(9999, 12, 31, tzinfo=UTC)


def replace_source(
    db: sqlite3.Connection, source_id: str,
    figures: list[tuple[KbFigure, list[float]]], profile_key: str,
) -> None:
    # 用 savepoint 而不是 BEGIN：呼叫端可能已在 transaction 裡，失敗時仍只退回這一個來源，
    # 不會留下舊列刪了、新列只寫一半的狀態。
    db.execute("SAVEPOINT replace_figure_source")
    try:
        db.execute("DELETE FROM figures WHERE source_id = ?", (source_id,))
        db.executemany(
            f"INSERT INTO figures ({', '.join(_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _COLUMNS)})",
            [astuple(figure) for figure, _ in figures],
        )
        db.executemany(
            "INSERT INTO figure_vectors (figure_id, profile_key, vector) VALUES (?, ?, ?)",
            [(figure.id, profile_key, _encode(vector)) for figure, vector in figures],
        )
    except BaseException:
        db.execute("ROLLBACK TO replace_figure_source")
        db.execute("RELEASE replace_figure_source")
        raise
    db.execute("RELEASE replace_figure_source")


def nearest_figures(
    db: sqlite3.Connection, vector: list[float], *, upper: datetime, profile_key: str,
    topic: Topic | None = None, limit: int = 5,
) -> list[FigureHit]:
    _enable_vec(db)
    # 可見性跟文字新聞一致：看圖片所屬那則新聞的 visible_at，避免查過去日期時看到未來的簡報。
    rows = db.execute(
        f"""SELECT {', '.join(f'f.{name}' for name in _COLUMNS)},
                   1.0 - vec_distance_cosine(v.vector, ?) AS score
            FROM figures f
            JOIN figure_vectors v ON v.figure_id = f.id
            JOIN news n ON n.id = f.news_id
            WHERE v.profile_key = ? AND n.visible_at < ?
              AND (? IS NULL OR EXISTS (
                  SELECT 1 FROM news_topics t WHERE t.id = n.id AND t.topic = ?
              ))
            ORDER BY score DESC, f.id
            LIMIT ?""",
        (_encode(vector), profile_key, upper.astimezone(UTC).isoformat(timespec="microseconds"),
         topic, topic, limit),
    )
    return [FigureHit(KbFigure(*(row[name] for name in _COLUMNS)), row["score"])
            for row in rows]


def visible_news_ids(
    db: sqlite3.Connection, news_ids: Collection[str], *, upper: datetime,
    topic: Topic | None = None,
) -> set[str]:
    if not news_ids:
        return set()
    ids = list(news_ids)
    rows = db.execute(
        f"""SELECT n.id FROM news n
            WHERE n.id IN ({', '.join('?' for _ in ids)}) AND n.visible_at < ?
              AND (? IS NULL OR EXISTS (
                  SELECT 1 FROM news_topics t WHERE t.id = n.id AND t.topic = ?
              ))""",
        (*ids, upper.astimezone(UTC).isoformat(timespec="microseconds"), topic, topic),
    )
    return {row[0] for row in rows}


def figure_profile_keys(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT DISTINCT profile_key FROM figure_vectors")}
