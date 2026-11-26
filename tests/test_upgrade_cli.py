import json

import pytest

from upgrade_analyzer.__main__ import main

SOURCE = """\
from pydantic import BaseModel as BM
class User(BM):
    name: str
user = User(name="Ada")
user.dict()
"""


def test_main_emits_findings_as_json(tmp_path, capsys):
    path = tmp_path / "sample.py"
    path.write_text(SOURCE + 'raise RuntimeError("掃描器不可執行來源檔")\n', encoding="utf-8")

    result = main([str(path)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "path": str(path),
        "package": "pydantic",
        "from_version": "1",
        "to_version": "2",
        "findings": [
            {"line": 5, "symbol": "pydantic.BaseModel.dict", "receiver": "user", "model": "User"},
        ],
    }


def test_main_emits_empty_findings(tmp_path, capsys):
    path = tmp_path / "empty.py"
    path.write_text("dict()\n", encoding="utf-8")

    result = main([str(path)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert json.loads(captured.out)["findings"] == []


def test_main_keeps_stdout_json_and_stderr_empty_for_source_warning(tmp_path, capsys, recwarn):
    path = tmp_path / "regex.py"
    path.write_text("pattern = '\\d'\n", encoding="utf-8")

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["findings"] == []
    assert captured.err == ""
    assert not recwarn.list


def test_main_reads_declared_encoding(tmp_path, capsys):
    path = tmp_path / "模型.py"
    path.write_text("# coding: cp950\n" + SOURCE.replace("User", "使用者"), encoding="cp950")

    result = main([str(path)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["path"] == str(path)
    assert report["findings"][0]["model"] == "使用者"
    assert report["findings"][0]["line"] == 6


@pytest.mark.parametrize(("name", "content", "messages"), [
    ("missing.py", None, ("讀取失敗",)),
    ("broken.py", b"def broken(:", ("語法錯誤", "第 1 行")),
    ("encoding.py", b"\xff", ("編碼錯誤",)),
    ("binary_codec.py", b"# coding: base64_codec\n", ("編碼錯誤",)),
    ("wrong.txt", b"dict()", ("副檔名必須是 .py",)),
])
def test_main_reports_input_error(tmp_path, capsys, name, content, messages):
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)

    result = main([str(path)])

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert name in captured.err
    for message in messages:
        assert message in captured.err
