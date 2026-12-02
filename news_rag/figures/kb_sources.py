"""圖片 KB 的來源清單（JSONL）：列出要匯入的簡報 PDF 與新聞照片。"""

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PERIOD_PATTERN = r"^(FY)?\d{4}Q[1-4]$"


class FigureSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    news_id: str
    kind: Literal["deck", "keynote", "photo", "image"]
    source_url: str
    file_url: str
    credit: str = Field(min_length=1)
    license_note: str
    pages: list[int] | None = None
    period: str | None = Field(default=None, pattern=PERIOD_PATTERN)
    caption: str | None = None

    @model_validator(mode="after")
    def _check_kind_fields(self) -> Self:
        # 圖表只靠向量分不出季別，所以簡報一定要有季別供後續驗證
        if self.kind == "deck" and not self.period:
            raise ValueError("deck 必須有 period")
        # 發表會簡報沒有季別，填了會讓季別驗證拿假季別去比
        if self.kind == "keynote" and self.period:
            raise ValueError("keynote 不可有 period")
        if self.kind in ("photo", "image") and not self.caption:
            raise ValueError(f"{self.kind} 必須有 caption")
        # 頁碼從 1 起算，0 或負數代表來源清單寫錯
        if self.pages is not None and any(page < 1 for page in self.pages):
            raise ValueError("pages 必須從 1 起算")
        return self


def _row_id(line: str) -> str:
    # 驗證失敗時仍要指出是哪一筆，所以盡量從原始內容撈 id
    try:
        raw = json.loads(line)
    except json.JSONDecodeError:
        return "?"
    return str(raw.get("id", "?")) if isinstance(raw, dict) else "?"


def read_sources(path: Path) -> list[FigureSource]:
    sources: list[FigureSource] = []
    errors: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = FigureSource.model_validate_json(line)
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '-'}: {e['msg']}"
                for e in error.errors())
            errors.append(f"第 {number} 行 id={_row_id(line)}：{details}")
            continue
        if item.id in seen:
            errors.append(f"第 {number} 行 id={item.id}：id 重複")
        seen.add(item.id)
        sources.append(item)
    # 一次列出所有錯誤，使用者不必改一個跑一次
    if errors:
        raise ValueError("來源清單有錯：\n" + "\n".join(errors))
    return sources
