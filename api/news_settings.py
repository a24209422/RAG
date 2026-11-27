from pathlib import Path

from pydantic import AnyHttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class NewsSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NEWS_", env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore",
    )

    db_path: Path = ROOT / "data" / "ai-news.sqlite3"
    embed_model_dir: Path | None = None
    chat_url: AnyHttpUrl | None = None
    chat_model: str | None = None
    chat_api_key: SecretStr | None = None
