import pytest

from upgrade_analyzer.scan import Finding, scan_source

SOURCE = """\
from pydantic import BaseModel as BM
class User(BM):
    name: str
user = User(name="Ada")
user.dict()
"""


def hit(line):
    return Finding(line, "pydantic.BaseModel.dict", "user", "User")


@pytest.mark.parametrize(("imports", "base"), [
    ("from pydantic import BaseModel as BM", "BM"),
    ("from pydantic import BaseModel", "BaseModel"),
    ("import pydantic", "pydantic.BaseModel"),
    ("import pydantic as pd", "pd.BaseModel"),
])
def test_scan_resolves_import_and_model(imports, base):
    source = SOURCE.replace(SOURCE.splitlines()[0], imports).replace("(BM)", f"({base})")
    assert scan_source(source) == [hit(5)]


def test_scan_ignores_unrelated_dict_calls():
    source = """\
class Other:
    def dict(self): return {}
obj = Other()
obj.dict()
dict()
unknown.dict()
"""
    assert scan_source(source) == []


def test_scan_ignores_overridden_method():
    source = SOURCE.replace("name: str", "def dict(self): return {}")
    assert scan_source(source) == []


def test_scan_requires_a_direct_base_model_reference():
    source = SOURCE.replace("class User(BM)", "class User(select_base(BM))")
    assert scan_source(source) == []


def test_scan_accepts_docstring_and_pass_in_model():
    source = SOURCE.replace("name: str", '"""使用者模型。"""\n    pass')
    assert scan_source(source) == [hit(6)]


@pytest.mark.parametrize("rebind", [
    "user = factory()",
    "User = factory\nuser = User()",
    "BM = factory\nclass User(BM): pass\nuser = User()",
    "user.dict = custom",
    "from helpers import *",
    "from helpers import BaseModel as BM\nclass User(BM): pass\nuser = User()",
    "import helpers as BM\nclass User(BM): pass\nuser = User()",
    "(user := object())",
    "other = (user := object())",
    "def show(value=(user := object())): pass",
])
def test_scan_discards_rebound_names(rebind):
    assert scan_source(SOURCE + rebind + "\nuser.dict()\n") == [hit(5)]


def test_scan_requires_fresh_bindings_after_branch():
    source = SOURCE + "if flag:\n    user = factory()\nuser.dict()\n" + SOURCE
    assert scan_source(source) == [hit(5), hit(13)]


def test_scan_skips_function_bodies():
    source = SOURCE + (
        "def show(user):\n    user.dict()\n    (user := object())\nresult = user.dict()\n"
    )
    assert scan_source(source) == [hit(5), hit(9)]
