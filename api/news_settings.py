from pathlib import Path

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from news_rag.embeddings import DEFAULT_MODEL_FAMILY, ModelFamily
from news_rag.figures.identify import FigureThresholds

ROOT = Path(__file__).resolve().parents[1]


class NewsSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NEWS_", env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore",
    )

    db_path: Path = ROOT / "data" / "ai-news.sqlite3"
    embed_model_dir: Path | None = None
    embed_model_family: ModelFamily = DEFAULT_MODEL_FAMILY
    citation_evidence: bool = False
    exact_sec_filing: bool = False
    chat_url: AnyHttpUrl | None = None
    chat_model: str | None = None
    chat_api_key: SecretStr | None = None
    backtest_report: Path | None = None
    # 圖片 KB 的向量只能用 OpenRouter 查；金鑰沿用其他工具的變數名，不加 NEWS_ 前綴
    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENROUTER_API_KEY",
    )
    # 預設值取自校準結果，改門檻只改 FigureThresholds 一處
    figure_photo_threshold: float = FigureThresholds().photo
    figure_chart_threshold: float = FigureThresholds().chart
    figure_ambiguity_margin: float = FigureThresholds().margin
    figure_photo_margin: float = FigureThresholds().photo_margin

    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", validation_alias="CORS_ORIGINS",
    )
    # 允許 Vite 在預設連接埠已被佔用時改用另一個本機連接埠。
    cors_origin_regex: str = Field(
        default=r"http://(localhost|127\.0\.0\.1)(:\d+)?", validation_alias="CORS_ORIGIN_REGEX",
    )
