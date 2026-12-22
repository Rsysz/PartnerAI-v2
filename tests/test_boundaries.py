"""The dependency rule: core decides, adapters connect, only entry points wire them together."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "partnerai"
PURE = {
    "asyncio", "base64", "collections", "contextlib", "dataclasses", "datetime", "enum",
    "functools", "hashlib", "heapq", "itertools", "json", "logging", "math", "random", "re",
    "secrets", "statistics", "types", "typing", "unicodedata",
}  # fmt: skip
ENTRY = {"partnerai.app", "partnerai.muse", "partnerai.schemas", "partnerai.spine.__main__"}


def modules() -> dict[str, ast.Module]:
    found = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        found[name] = ast.parse(path.read_text(encoding="utf-8"))
    return found


def imports(name: str, tree: ast.Module, known: set[str]) -> set[str]:
    """Absolute names of everything a module imports."""
    package = name if name in packages(known) else name.rpartition(".")[0]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*anchor, *([node.module] if node.module else [])])
            found.add(base)
            found |= {f"{base}.{a.name}" for a in node.names if f"{base}.{a.name}" in known}
    return found


def packages(known: set[str]) -> set[str]:
    return {name for name in known if any(k.startswith(name + ".") for k in known)}


def test_core_stays_pure():
    trees = modules()
    for name, tree in trees.items():
        if not name.startswith("partnerai.core"):
            continue
        for used in imports(name, tree, set(trees)):
            top = used.split(".")[0]
            allowed = top in PURE or top == "pydantic" or used.startswith("partnerai.core")
            assert allowed, f"{name} must not import {used}"


def test_only_entry_points_know_the_adapters():
    trees = modules()
    for name, tree in trees.items():
        if name in ENTRY or name.startswith("partnerai.adapters"):
            continue
        used = imports(name, tree, set(trees))
        wrong = {u for u in used if u.startswith(("partnerai.adapters", *ENTRY))}
        assert not wrong, f"{name} must not import {wrong}"


def test_no_import_cycles():
    trees = modules()
    known = set(trees)
    graph = {}
    for name, tree in trees.items():
        used = imports(name, tree, known) & known
        # `from .core import x` names the package too, which only re-exports nothing here.
        graph[name] = {u for u in used if u != name and not name.startswith(u + ".")}
    TopologicalSorter(graph).prepare()
