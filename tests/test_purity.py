"""The engines are pure (AGENTS.md Rule 3).

No module under ``src/eurogas_quant`` imports a database, ORM, HTTP, web or network library:
callers load the data and keep the results. The check reads every import, including those
inside functions, so a lazy import cannot slip past it.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "eurogas_quant"

#: Top-level packages no engine may import.
FORBIDDEN = frozenset(
    {
        "sqlalchemy",
        "alembic",
        "psycopg",
        "psycopg2",
        "pg8000",
        "asyncpg",
        "sqlite3",
        "duckdb",
        "fastapi",
        "starlette",
        "flask",
        "django",
        "httpx",
        "requests",
        "urllib3",
        "aiohttp",
        "socket",
        "http",
        "smtplib",
        "ftplib",
        "eurogas_nexus",
    }
)
#: Standard-library modules that open connections, refused by their dotted name.
FORBIDDEN_DOTTED = frozenset({"urllib.request"})


def _imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_no_engine_imports_a_database_web_or_network_library() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        for name in _imports(ast.parse(path.read_text(encoding="utf-8"))):
            if name.split(".")[0] in FORBIDDEN or name in FORBIDDEN_DOTTED:
                found.append(f"{path.relative_to(SRC.parent.parent)}: {name}")
    assert not found, f"AGENTS.md Rule 3: engines stay pure; remove these imports: {found}"


def test_the_check_sees_imports_inside_functions() -> None:
    tree = ast.parse("def f():\n    import httpx\n    from sqlalchemy.orm import Session\n")
    assert {"httpx", "sqlalchemy.orm"} <= _imports(tree)
