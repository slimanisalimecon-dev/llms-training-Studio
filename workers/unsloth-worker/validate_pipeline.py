#!/usr/bin/env python3
"""Pure-stdlib validator for Jupyter .ipynb notebooks and Python worker scripts."""

import ast
import json
import sys
from pathlib import Path


def validate_python_file(path: Path) -> list[str]:
    errors: list[str] = []
    src = path.read_text(encoding="utf-8")
    try:
        ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        errors.append(f"{path}: SyntaxError line {exc.lineno}: {exc.msg}")
    return errors


def validate_notebook(path: Path) -> list[str]:
    errors: list[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("nbformat") != 4:
        errors.append(f"{path}: expected nbformat == 4")
    if not isinstance(data.get("cells"), list) or len(data["cells"]) == 0:
        errors.append(f"{path}: notebook has no cells")
        return errors

    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        lines = cell.get("source", [])
        # Strip notebook magics (!pip ...) before AST parsing
        cleaned = [ln for ln in lines if not ln.lstrip().startswith(("!", "%"))]
        code = "".join(cleaned)
        if not code.strip():
            continue
        try:
            ast.parse(code, filename=f"{path}#cell_{idx}")
        except SyntaxError as exc:
            errors.append(f"{path} cell {idx}: SyntaxError line {exc.lineno}: {exc.msg}")
    return errors


def main() -> int:
    targets = [Path(p) for p in sys.argv[1:]]
    if not targets:
        print("Usage: validate_pipeline.py <file.py | file.ipynb> ...", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    for t in targets:
        if t.suffix == ".ipynb":
            all_errors.extend(validate_notebook(t))
        elif t.suffix == ".py":
            all_errors.extend(validate_python_file(t))
        else:
            all_errors.append(f"Unsupported file type: {t}")

    if all_errors:
        for err in all_errors:
            print("ERROR:", err, file=sys.stderr)
        return 1

    print(f"OK: validated {len(targets)} file(s) with zero syntax errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
