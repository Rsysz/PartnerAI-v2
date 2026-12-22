"""Stands in for llama-server in the integration tests: the same HTTP, without a model or a GPU.

It chooses the option that the sentence names, such as `wave`, and repeats the sentence. When the
sentence asks for it, it speaks slowly. Of a picture it only sees the size.
"""

import base64
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from tests.support import JAPANESE


def command(folder: Path) -> Path:
    """A program that takes the arguments of llama-server."""
    file = folder / "llama-server.cmd"
    file.write_text(f'@"{sys.executable}" -m tests.fake_llama %*\n', encoding="mbcs")
    return file


def fill(name: str, field: dict, said: str):
    if name == "text":
        return f"收到：{said}" if "。" in said else f"收到「{said}」"
    if name == "data":
        return {key: value["enum"][0] for key, value in field.get("properties", {}).items()}
    if name.isdigit():
        return JAPANESE
    if field.get("type") == "array":
        return [field["items"]["enum"][0]]
    if "enum" in field:
        return next((o for o in field["enum"] if str(o) in said), field["enum"][0])
    return field.get("const", field.get("minimum", ""))


def answer(body: dict) -> str:
    schema = body["response_format"]["json_schema"]["schema"]
    schema = schema["oneOf"][0] if "oneOf" in schema else schema
    content = body["messages"][-1]["content"]
    prompt = content if isinstance(content, str) else content[-1]["text"]
    said = prompt.partition("他說：「")[2] or prompt.partition("\n")[0]
    filled = {name: fill(name, field, said) for name, field in schema["properties"].items()}
    if "picture" in filled:
        jpeg = base64.b64decode(content[0]["image_url"]["url"].partition(",")[2])
        filled["picture"] = "{} x {}".format(*Image.open(io.BytesIO(jpeg), formats=["JPEG"]).size)
    return json.dumps(filled, ensure_ascii=False)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text, pause = answer(body), 0.3 if "慢慢說" in str(body["messages"][-1]) else 0.02
        self.send_response(200)
        self.end_headers()
        for start in range(0, len(text), 12):
            part = {"choices": [{"delta": {"content": text[start : start + 12]}}]}
            self.wfile.write(f"data: {json.dumps(part)}\n".encode())
            time.sleep(pause)
        self.wfile.write(b"data: [DONE]\n")

    def log_message(self, *about: object) -> None:
        """Nobody reads it."""


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1])
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
