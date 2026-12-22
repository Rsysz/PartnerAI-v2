"""Write the desktop messages as JSON Schema: `python -m partnerai.schemas`."""

import json
from pathlib import Path
from typing import Any

from .core.contracts import from_desktop, to_desktop

SHARED = Path(__file__).resolve().parent.parent / "shared"


def _tidy(node: Any) -> Any:
    """Require the tag and the version, and drop the titles that would become type aliases."""
    if isinstance(node, list):
        return [_tidy(item) for item in node]
    if not isinstance(node, dict):
        return node
    clean = {
        key: {name: _tidy(value) for name, value in item.items()}
        if key in ("properties", "$defs")
        else _tidy(item)
        for key, item in node.items()
        if key != "title"
    }
    fields = clean.get("properties", {})
    if "schema_version" in fields:
        given = clean.get("required", [])
        clean["required"] = [f for f in fields if f in (*given, "schema_version", "type")]
    return clean


def schemas() -> dict[str, str]:
    """File name to content. Python writes every field of `to-desktop`, also the defaults."""
    documents = {
        "from-desktop.schema.json": from_desktop.json_schema(mode="validation"),
        "to-desktop.schema.json": to_desktop.json_schema(mode="serialization"),
    }
    return {
        name: json.dumps(_tidy(document), indent=2, ensure_ascii=False) + "\n"
        for name, document in documents.items()
    }


def main() -> None:
    SHARED.mkdir(exist_ok=True)
    for name, text in schemas().items():
        (SHARED / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"shared/{name}")


if __name__ == "__main__":
    main()
