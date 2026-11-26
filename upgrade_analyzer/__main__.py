import argparse
import json
import sys
import tokenize
import warnings
from dataclasses import asdict
from pathlib import Path

from upgrade_analyzer.scan import scan_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="找出 Pydantic v1 舊版方法的呼叫位置")
    parser.add_argument("file", help="要掃描的 Python 原始碼檔案")
    args = parser.parse_args(argv)
    path = Path(args.file)
    if path.suffix.lower() != ".py":
        return _input_error(args.file, "副檔名必須是 .py")

    try:
        with tokenize.open(path) as source_file:
            source = source_file.read()
    except (LookupError, SyntaxError, UnicodeError) as exc:
        return _input_error(args.file, f"編碼錯誤 ({exc})")
    except OSError as exc:
        return _input_error(args.file, f"讀取失敗 ({exc.strerror})")

    try:
        # 來源檔的語法警告不影響分析，讓成功輸出維持可預期的串流格式。
        with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
            findings = scan_source(source, filename=args.file)
    except SyntaxError as exc:
        location = f"第 {exc.lineno} 行 " if exc.lineno is not None else ""
        return _input_error(args.file, f"{location}語法錯誤 ({exc.msg})")

    print(json.dumps({
        "path": args.file,
        "package": "pydantic",
        "from_version": "1",
        "to_version": "2",
        "findings": [asdict(finding) for finding in findings],
    }, indent=2))
    return 0


def _input_error(filename: str, reason: str) -> int:
    print(f"{filename}：{reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
