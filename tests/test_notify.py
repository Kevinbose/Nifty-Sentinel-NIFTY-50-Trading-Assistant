"""Notification layer: de-dup, rate limit, quiet hours, mute, digests, outbox retry, token
scrubbing, message splitting. No network: a fake transport stands in for Telegram."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.common.config import load_yaml
from src.notify.notifier import DryRunNotifier, Notifier
from src.notify.outbox import Outbox
from src.notify.telegram import TelegramClient, TelegramError, split_text

IST = "Asia/Kolkata"
CFG = load_yaml("notify.yaml")


def t(hhmm: str, day: str = "2026-12-08") -> datetime:
    return pd.Timestamp(f"{day} {hhmm}", tz=IST).to_pydatetime()


class Clock:
    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += timedelta(minutes=minutes)


class FakeTransport:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.sent: list[tuple[str, str, bool]] = []

    def send_message(self, chat_id, text, silent=False, buttons=None):
        if self.fail:
            raise TelegramError("sendMessage failed: network down")
        self.sent.append((chat_id, text, silent))
        return [len(self.sent)]


def make(tmp_path, start="10:00", fail=False):
    clock = Clock(t(start))
    tr = FakeTransport(fail)
    n = Notifier(tr, ["trader"], "admin", cfg=CFG, clock=clock, base=tmp_path / "live")
    return n, tr, clock


def test_signal_sent_once_per_day(tmp_path):
    n, tr, clock = make(tmp_path)
    assert n.send("signal", "BUY", "SIGNAL", dedup_key="sig:1") is not None
    clock.advance(120)
    assert n.send("signal", "BUY", "SIGNAL", dedup_key="sig:1") is None
    assert len(tr.sent) == 1


def test_cooldown_then_allowed(tmp_path):
    n, tr, clock = make(tmp_path)
    n.send("sharp_move", "drop", "WARN", dedup_key="sharp:down")
    clock.advance(5)
    assert n.send("sharp_move", "drop", "WARN", dedup_key="sharp:down") is None
    clock.advance(11)
    assert n.send("sharp_move", "drop", "WARN", dedup_key="sharp:down") is not None
    assert len(tr.sent) == 2


def test_rate_limit_moves_to_digest_but_critical_passes(tmp_path):
    n, tr, clock = make(tmp_path)
    for i in range(25):
        n.send("signal", f"s{i}", "SIGNAL", dedup_key=f"k{i}")
    assert len(tr.sent) == CFG["rate_limit"]["max_messages"]
    assert len(Outbox(clock().date(), tmp_path / "live").pending("digest")) == 5
    n.send("feed_down", "FEED DOWN", "CRITICAL", dedup_key="feed")
    assert tr.sent[-1][1] == "FEED DOWN"


def test_quiet_hours_and_mute(tmp_path):
    n, tr, clock = make(tmp_path, start="22:00")
    n.send("signal", "late", "SIGNAL", dedup_key="a")
    n.send("feed_down", "urgent", "CRITICAL", dedup_key="b")
    assert [x[1] for x in tr.sent] == ["urgent"]
    clock.now = t("11:00", "2026-12-09")
    n.mute(30)
    n.send("signal", "muted", "SIGNAL", dedup_key="c")
    clock.advance(31)
    n.send("signal", "after", "SIGNAL", dedup_key="d")
    assert [x[1] for x in tr.sent] == ["urgent", "after"]


def test_info_digest_is_silent_batch(tmp_path):
    n, tr, clock = make(tmp_path)
    n.send("note", "first", "INFO")
    n.send("note", "second", "INFO")
    assert tr.sent == []
    clock.advance(CFG["digest_every_min"] + 1)
    n.send("note", "third", "INFO")             # triggers the digest
    assert len(tr.sent) == 1 and tr.sent[0][2] is True
    assert "first" in tr.sent[0][1] and "third" in tr.sent[0][1]


def test_failed_send_stays_pending_and_resends(tmp_path):
    n, tr, clock = make(tmp_path, fail=True)
    mid = n.send("signal", "BUY", "SIGNAL", dedup_key="x")
    ob = Outbox(clock().date(), tmp_path / "live")
    assert ob.pending("pending")[0]["id"] == mid
    tr.fail = False
    assert n.resend_pending() == 1
    assert ob.pending("pending") == [] and len(tr.sent) == 1


def test_restart_does_not_repeat(tmp_path):
    n, tr, clock = make(tmp_path)
    n.send("kit", "morning kit", "SIGNAL", dedup_key="kit:2026-12-08")
    n2 = Notifier(tr, ["trader"], "admin", cfg=CFG, clock=clock, base=tmp_path / "live")
    assert n2.send("kit", "morning kit", "SIGNAL", dedup_key="kit:2026-12-08") is None
    assert len(tr.sent) == 1


def test_admin_audience_goes_to_admin_only(tmp_path):
    n, tr, _ = make(tmp_path)
    n.send("health", "disk low", "WARN", audience="admin")
    assert tr.sent[0][0] == "admin"


def test_dry_run_writes_outbox(tmp_path):
    clock = Clock(t("09:20"))
    n = DryRunNotifier(cfg=CFG, clock=clock, base=tmp_path / "live")
    n.send("signal", "BUY", "SIGNAL", dedup_key="z")
    recs = Outbox(clock().date(), tmp_path / "live").records()
    assert recs[0]["status"] == "dry"


def test_token_never_in_errors():
    token = "123456:SECRET-token-value"

    class Boom:
        def post(self, url, json=None, timeout=None):
            raise ConnectionError(f"failed to reach {url}")

    c = TelegramClient(token, timeout=1, retries=1, session=Boom())
    with pytest.raises(TelegramError) as e:
        c.call("sendMessage", chat_id="1", text="x")
    assert token not in str(e.value) and "<token>" in str(e.value)


def test_split_long_message():
    text = "\n".join(f"line {i} " + "x" * 90 for i in range(200))
    parts = split_text(text)
    assert all(len(p) <= 4096 for p in parts) and "".join(p.replace("\n", "") for p in parts) == text.replace("\n", "")
