import ast
from dataclasses import dataclass
from enum import Enum, auto


class _Kind(Enum):
    PACKAGE = auto()
    BASE_MODEL = auto()
    MODEL = auto()


type _Bindings = dict[str, _Kind | str]


@dataclass(frozen=True)
class Finding:
    line: int
    symbol: str
    receiver: str
    model: str


def scan_source(source: str, *, filename: str = "<source>") -> list[Finding]:
    bindings: _Bindings = {}
    findings: list[Finding] = []
    for statement in ast.parse(source, filename=filename).body:
        if _has_assignment_expression(statement):
            bindings.clear()
            continue
        match statement:
            case ast.Import() | ast.ImportFrom():
                _track_import(statement, bindings)
            case ast.ClassDef(name=name):
                is_model = _is_model(statement, bindings)
                bindings.pop(name, None)
                if is_model:
                    bindings[name] = _Kind.MODEL
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                bindings.pop(name, None)
            case ast.Assign(targets=[ast.Name()], value=value) | ast.Expr(value=value):
                if finding := _find_call(value, bindings):
                    findings.append(finding)
                if isinstance(statement, ast.Assign):
                    _track_assignment(statement.targets[0].id, value, bindings)
            case _:
                # 未分析的語句可能改綁名稱，後續須重新建立證據。
                bindings.clear()
    return findings


def _has_assignment_expression(statement: ast.stmt) -> bool:
    roots = (statement,)
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # 函式定義會求值預設參數等運算式，但此時尚未執行函式本體。
        roots = tuple(node for node in ast.iter_child_nodes(statement)
                      if not isinstance(node, ast.stmt))
    return any(isinstance(node, ast.NamedExpr) for root in roots for node in ast.walk(root))


def _track_import(statement: ast.Import | ast.ImportFrom, bindings: _Bindings) -> None:
    for item in statement.names:
        if item.name == "*":
            bindings.clear()
            return
        name = item.asname or item.name.split(".", 1)[0]
        bindings.pop(name, None)
        match statement, item.name:
            case ast.Import(), "pydantic":
                bindings[name] = _Kind.PACKAGE
            case ast.ImportFrom(module="pydantic", level=0), "BaseModel":
                bindings[name] = _Kind.BASE_MODEL


def _is_model(statement: ast.ClassDef, bindings: _Bindings) -> bool:
    if statement.decorator_list or statement.keywords or len(statement.bases) != 1:
        return False
    return _is_base_model(statement.bases[0], bindings) and all(
        _plain_class_statement(item) for item in statement.body
    )


def _is_base_model(value: ast.expr, bindings: _Bindings) -> bool:
    match value:
        case ast.Name(id=name):
            return bindings.get(name) is _Kind.BASE_MODEL
        case ast.Attribute(value=ast.Name(id=name), attr="BaseModel"):
            return bindings.get(name) is _Kind.PACKAGE
        case _:
            return False


def _plain_class_statement(statement: ast.stmt) -> bool:
    match statement:
        case ast.Pass() | ast.Expr(value=ast.Constant(value=str())):
            return True
        case ast.AnnAssign(target=ast.Name(id=name), simple=1):
            return name != "dict" and not name.startswith("__")
        case _:
            return False


def _track_assignment(target: str, value: ast.expr, bindings: _Bindings) -> None:
    match value:
        case ast.Call(func=ast.Name(id=model)) if bindings.get(model) is _Kind.MODEL:
            bindings[target] = model
        case _:
            bindings.pop(target, None)


def _find_call(value: ast.expr, bindings: _Bindings) -> Finding | None:
    match value:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=receiver), attr="dict")):
            model = bindings.get(receiver)
            if isinstance(model, str):
                return Finding(value.lineno, "pydantic.BaseModel.dict", receiver, model)
    return None
