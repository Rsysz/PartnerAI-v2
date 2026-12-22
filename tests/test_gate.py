"""T3 · The program on the always-on Mac, and the half of MUSE that asks it."""

import json
import threading
from contextlib import contextmanager

import pytest

from gate import gate
from partnerai.adapters.gate import Gate

PC = "127.0.0.1:1"
SETTINGS = {
    "pc_mac": "02:00:5E:10:20:30", "pc_direct": PC, "broadcast": "127.0.0.1",
    "port": 0, "peer": "muse", "host": "127.0.0.1",
}  # fmt: skip


@pytest.fixture
def pc(monkeypatch):
    """How the PC is, one look after the other. The last one stays."""
    looks, sent, clock = ["asleep"], [], [1000.0]
    monkeypatch.setattr(gate, "state", lambda _: looks.pop(0) if len(looks) > 1 else looks[0])
    monkeypatch.setattr(gate, "send", lambda _: sent.append(clock[0]))
    monkeypatch.setattr(gate.time, "time", lambda: clock[0])
    monkeypatch.setattr(gate.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    return looks, sent


def test_the_signal_repeats_the_address_of_the_network_card():
    packet = gate.signal("02-00-5E-10-20-30")
    assert packet == b"\xff" * 6 + bytes.fromhex("02005e102030") * 16
    with pytest.raises(ValueError, match="網卡位址不對"):
        gate.signal("02:00")


def test_the_signal_goes_to_the_network_at_home(monkeypatch):
    sent = []

    class Line:
        __init__ = setsockopt = __exit__ = lambda *_: None
        __enter__ = lambda self: self  # noqa: E731
        sendto = lambda self, *what: sent.append(what)  # noqa: E731

    monkeypatch.setattr(gate.socket, "socket", Line)
    gate.send(SETTINGS)
    packet = gate.signal(SETTINGS["pc_mac"])
    assert sent == [(packet, ("127.0.0.1", 9)), (packet, ("127.0.0.1", 7))]


@pytest.mark.parametrize(
    ("answers", "online", "state"),
    [(True, False, "ready"), (False, True, "awake"), (False, False, "asleep")],
)
def test_how_the_pc_is(monkeypatch, answers, online, state):
    peers = {"a": {"TailscaleIPs": ["127.0.0.1"], "Online": online},
             "b": {"TailscaleIPs": ["100.1.1.1"], "Online": True}}  # fmt: skip
    monkeypatch.setattr(gate, "answers", lambda _: answers)
    monkeypatch.setattr(gate, "tailscale", lambda *_: json.dumps({"Peer": peers}))
    assert gate.state(SETTINGS) == state


def test_without_tailscale_the_pc_counts_as_asleep(monkeypatch):
    monkeypatch.setattr(gate, "answers", lambda _: False)
    monkeypatch.setattr(gate, "tailscale", lambda *_: None)
    assert gate.state(SETTINGS) == "asleep"


def test_one_signal_is_enough_when_the_pc_wakes_up(pc):
    looks, sent = pc
    looks[:] = ["asleep", "asleep", "awake", "ready"]
    assert gate.wake(SETTINGS, 60) == "ready"
    assert len(sent) == 1


def test_a_deep_sleeper_gets_more_signals_until_the_time_is_over(pc):
    _, sent = pc
    assert gate.wake(SETTINGS, 45) == "asleep"
    assert [at - sent[0] for at in sent] == [0, 22, 44]


def test_nobody_waits_longer_than_three_minutes(pc):
    began = gate.time.time()
    gate.wake(SETTINGS, 9999)
    assert gate.time.time() - began == gate.LONGEST


def test_a_pc_that_is_ready_gets_no_signal(pc):
    looks, sent = pc
    looks[:] = ["ready"]
    assert gate.wake(SETTINGS, 60) == "ready" and sent == []


# ── Both halves together ──


@contextmanager
def serving(settings):
    with gate.server(settings) as mac:
        thread = threading.Thread(target=mac.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield Gate(f"127.0.0.1:{mac.server_port}")
        finally:
            mac.shutdown()
            thread.join()


def whois(name):
    return lambda *words: json.dumps({"Node": {"ComputedName": name}}) if "whois" in words else None


@pytest.mark.integration
async def test_muse_asks_and_wakes(pc, monkeypatch):
    looks, sent = pc
    monkeypatch.setattr(gate, "tailscale", whois("muse"))
    with serving(SETTINGS) as mac:
        assert await mac.state() == "asleep"
        looks[:] = ["asleep", "ready"]
        assert await mac.wake(30) == "ready" and len(sent) == 1


@pytest.mark.integration
@pytest.mark.parametrize("answer", [whois("phone"), lambda *_: None, lambda *_: "[]"])
async def test_nobody_else_may_ask(pc, monkeypatch, answer):
    monkeypatch.setattr(gate, "tailscale", answer)
    with serving(SETTINGS) as mac:
        assert await mac.state() is None and await mac.wake(0) is None
    assert pc[1] == []
