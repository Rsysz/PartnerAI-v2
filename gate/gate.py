#!/usr/bin/env python3
"""T3 · Runs on the Mac that is always on. It tells MUSE how the PC is, and wakes it.

A single file that needs nothing but the Python 3.9 of the Mac. It listens on the Mac's Tailscale
address and only answers the one device that the settings name:

    GET  /pc     ready (PartnerAI can be reached), awake (only the PC is on) or asleep
    POST /wake   send the wake signal, then wait for ready: {"wait": seconds}

    python3 gate.py serve     answer MUSE. launchd starts this
    python3 gate.py state     how the PC is
    python3 gate.py wake      wake the PC

The settings are in gate.json beside this file. Without `host` Tailscale is asked for it:

    {"pc_mac": "00:11:22:33:44:55", "pc_direct": "100.64.0.2:8713", "broadcast": "192.168.0.255",
     "port": 8712, "peer": "muse", "host": "100.64.0.1"}
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SETTINGS = Path(__file__).with_name("gate.json")
APP = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
TEXT = {
    "ready": "電腦醒著，PartnerAI 也開著",
    "awake": "電腦醒著，但 PartnerAI 沒開（可能還沒登入）",
    "asleep": "電腦睡著或關機了",
}
LONGEST = 180
"""Seconds that one call may wait for the PC."""
AGAIN = 20
"""Seconds without an answer until the wake signal is sent once more."""

Settings = dict[str, Any]


def note(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# ── Tailscale ──


def tailscale(*words: str) -> str | None:
    program = shutil.which("tailscale") or (APP if Path(APP).exists() else None)
    if not program:
        return None
    try:
        # On the Mac the program is the app itself, and launchd would make it open a window.
        done = subprocess.run(
            [program, *words],
            capture_output=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "TAILSCALE_BE_CLI": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        note(f"tailscale {words[0]} 失敗：{err}")
        return None
    if done.returncode:
        problem = done.stderr.decode("utf-8", "replace").strip()[-200:]
        note(f"tailscale {words[0]} 失敗：{problem}")
        return None
    return done.stdout.decode("utf-8", "replace")


def is_peer(address: str, peer: str) -> bool:
    """Whether the caller is the device with this name."""
    said = tailscale("whois", "--json", address) or ""
    try:
        node = json.loads(said)["Node"]
        name = node.get("ComputedName") or node.get("Name") or ""
        return bool(name.split(".")[0].lower() == peer.lower())
    except (ValueError, TypeError, KeyError, AttributeError) as err:
        note(f"查不到 {address}：{type(err).__name__}")
        return False


def is_online(settings: Settings) -> bool:
    """Tailscale only sees the PC while it is awake."""
    host = settings["pc_direct"].rsplit(":", 1)[0]
    try:
        peers = json.loads(tailscale("status", "--json") or "null")["Peer"].values()
        return any(host in it.get("TailscaleIPs", []) and it.get("Online") for it in peers)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


# ── The PC ──


def answers(address: str) -> bool:
    host, port = address.rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=1.5).close()
        return True
    except OSError:
        return False


def state(settings: Settings) -> str:
    if answers(settings["pc_direct"]):
        return "ready"
    return "awake" if is_online(settings) else "asleep"


def signal(mac: str) -> bytes:
    """The packet that a sleeping network card listens for."""
    address = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if len(address) != 6:
        raise ValueError(f"網卡位址不對：{mac}")
    return b"\xff" * 6 + address * 16


def send(settings: Settings) -> None:
    packet = signal(settings["pc_mac"])
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as line:
        line.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for port in (9, 7):
            line.sendto(packet, (settings.get("broadcast", "255.255.255.255"), port))


def wake(settings: Settings, wait: float) -> str:
    """Returns how the PC is once PartnerAI can be reached or the time is over."""
    now = state(settings)
    end, sent = time.time() + max(0.0, min(wait, LONGEST)), 0.0
    while now != "ready":
        if now == "asleep" and time.time() - sent > AGAIN:
            send(settings)
            sent = time.time()
        if time.time() >= end:
            break
        time.sleep(2)
        now = state(settings)
    return now


# ── MUSE's side ──


def server(settings: Settings) -> ThreadingHTTPServer:
    found = [word for word in (tailscale("ip", "-4") or "").split() if word.startswith("100.")]
    host = settings.get("host") or (found[0] if found else None)
    if not host:
        sys.exit("還沒連上 Tailscale")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.is_allowed("/pc"):
                self.answer(lambda: state(settings))

        def do_POST(self) -> None:
            if not self.is_allowed("/wake"):
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                wait = float(json.loads(self.rfile.read(length) or b"{}").get("wait", 120))
            except (ValueError, TypeError, AttributeError):
                return self.reply(400, {"text": "看不懂"})
            self.answer(lambda: wake(settings, wait))

        def is_allowed(self, path: str) -> bool:
            caller = self.client_address[0]
            if not is_peer(caller, settings.get("peer", "muse")):
                note(f"拒絕 {caller}")
                self.reply(403, {"text": "不是 MUSE"})
                return False
            if self.path != path:
                self.reply(404, {"text": "沒有這個"})
                return False
            return True

        def answer(self, look: Any) -> None:
            began = time.time()
            now = look()
            direct = settings["pc_direct"] if now == "ready" else None
            self.reply(200, {"state": now, "text": TEXT[now], "direct": direct})
            at, took = time.strftime("%m-%d %H:%M:%S"), time.time() - began
            note(f"{at} {self.command} {self.path} → {now}（{took:.1f} 秒）")

        def reply(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer((host, int(settings.get("port", 8712))), Handler)


def main() -> None:
    word = sys.argv[1] if len(sys.argv) > 1 else ""
    if word not in ("serve", "state", "wake"):
        sys.exit(__doc__)
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    if word == "serve":
        gate = server(settings)
        note(f"在連接埠 {gate.server_port} 等 MUSE")
        gate.serve_forever()
    else:
        print(TEXT[state(settings) if word == "state" else wake(settings, LONGEST)])


if __name__ == "__main__":
    main()
