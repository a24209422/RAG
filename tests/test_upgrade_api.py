import pytest
from fastapi.testclient import TestClient

from api.main import app

SOURCE = """\
from pydantic import BaseModel as BM
class User(BM):
    name: str
user = User(name='Ada')
user.dict()
"""


@pytest.fixture
def client():
    return TestClient(app)


def test_scan_reports_only_pydantic_call(client):
    source = SOURCE + "class Other:\n    def dict(self): return {}\nother = Other()\nother.dict()\n"
    response = client.post("/upgrade/scan", json={"filename": "users.py", "source": source})
    assert response.status_code == 200
    assert response.json() == {
        "filename": "users.py",
        "package": "pydantic",
        "from_version": "1",
        "to_version": "2",
        "findings": [
            {"line": 5, "symbol": "pydantic.BaseModel.dict", "receiver": "user", "model": "User"},
        ],
    }


@pytest.mark.parametrize("source", ["dict()\n", ""])
def test_scan_reports_empty_findings(client, source):
    response = client.post("/upgrade/scan", json={"filename": "users.py", "source": source})
    assert response.status_code == 200
    assert response.json()["findings"] == []


def test_scan_reports_syntax_error(client):
    response = client.post(
        "/upgrade/scan", json={"filename": "broken.py", "source": "def broken(:"},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_python"
    assert detail["line"] == 1
    assert detail["message"]


@pytest.mark.parametrize(("field", "value"), [
    ("filename", "sub/users.py"),
    ("filename", r"sub\users.py"),
    ("filename", "users.txt"),
    pytest.param("filename", "us\u0085ers.py", id="filename-control-character"),
    pytest.param("source", "x" * 262_145, id="source-too-long"),
])
def test_scan_rejects_invalid_payload(client, field, value):
    payload = {"filename": "users.py", "source": SOURCE, field: value}
    response = client.post("/upgrade/scan", json=payload)
    assert response.status_code == 422
    assert ["body", field] in [error["loc"] for error in response.json()["detail"]]


def test_scan_accepts_uppercase_suffix(client):
    response = client.post("/upgrade/scan", json={"filename": "USERS.PY", "source": SOURCE})
    assert response.status_code == 200
    assert response.json()["filename"] == "USERS.PY"
