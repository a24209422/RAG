import pytest

from api.deps import get_settings
from api.main import app
from api.news_settings import NewsSettings


@pytest.fixture(autouse=True)
def isolated_api_settings():
    # 不讀開發者本機的 .env，測試結果才不會隨各自的模型目錄或功能開關改變；
    # 測試仍可用 monkeypatch.setenv 調整個別設定。
    app.dependency_overrides[get_settings] = lambda: NewsSettings(_env_file=None)
    yield
    app.dependency_overrides.clear()
