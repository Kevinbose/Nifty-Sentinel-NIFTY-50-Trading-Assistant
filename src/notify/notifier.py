"""Notifier = policy + outbox + transport. The one object the rest of the system talks to.

    n = get_notifier()            # Telegram if configured, else dry-run
    n.send("signal", text, "SIGNAL", dedup_key="sig:orb15:2026-12-08T09:35:long",
           buttons=[[("Took", "fb:<id>:took"), ("Skipped", "fb:<id>:skipped")]])

Record lifecycle in outbox.jsonl: status = sent | dry | pending (send failed, retried later)
| digest (waiting for the next digest) | digested | suppressed (mute / quiet hours).
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from ..common.config import PATHS, load_yaml
from ..common.market import IST
from .outbox import Outbox
from .policy import Policy
from .telegram import TelegramClient, TelegramError

log = logging.getLogger("notify")


def now_ist() -> datetime:
    return pd.Timestamp.now(tz=IST).to_pydatetime()


class Notifier:
    dry = False

    def __init__(self, transport: TelegramClient | None, trader_chats: list[str], admin_chat: str | None,
                 cfg: dict | None = None, clock: Callable[[], datetime] = now_ist,
                 base: Path | None = None) -> None:
        self.cfg = cfg or load_yaml("notify.yaml")
        self.transport = transport
        self.trader_chats = [c for c in trader_chats if c]
        self.admin_chat = admin_chat or (self.trader_chats[0] if self.trader_chats else None)
        self.clock = clock
        self.base = base or PATHS.live
        self.policy = Policy(self.cfg, mute_file=self.base.parent / "ops" / "notify_mute.json")
        self._day = None
        self._last_digest: datetime | None = None

    # ------------------------------------------------------------ day state
    def outbox(self, now: datetime | None = None) -> Outbox:
        day = (now or self.clock()).date()
        ob = Outbox(day, self.base)
        if day != self._day:                       # new day or restart: rebuild de-dup state
            self._day = day
            self.policy.last_sent.clear()
            self.policy.sent_times.clear()
            for r in ob.records():
                ts = datetime.fromisoformat(r["ts"])
                if r.get("status") in ("sent", "dry", "pending", "digest", "digested", "suppressed"):
                    self.policy.seen(r.get("dedup_key") or "", ts, counted=r.get("status") in ("sent", "dry"))
        return ob

    def _chats(self, audience: str) -> list[str]:
        if audience == "admin":
            return [self.admin_chat] if self.admin_chat else []
        return self.trader_chats

    # ------------------------------------------------------------ public API
    def send(self, msg_type: str, text: str, severity: str = "INFO", dedup_key: str | None = None,
             audience: str = "trader", payload: dict | None = None,
             buttons: list[list[tuple[str, str]]] | None = None) -> str | None:
        """Returns the outbox id, or None when dropped as a duplicate."""
        now = self.clock()
        ob = self.outbox(now)
        d = self.policy.decide(msg_type, severity, dedup_key, now)
        if d.action == "drop":
            log.debug("drop %s %s: %s", msg_type, dedup_key, d.reason)
            return None
        rec = {"id": uuid.uuid4().hex[:12], "ts": now.isoformat(), "type": msg_type, "severity": severity,
               "dedup_key": dedup_key, "audience": audience, "text": text, "payload": payload or {},
               "buttons": buttons or [], "status": {"send": "pending", "digest": "digest",
                                                    "suppress": "suppressed"}[d.action],
               "reason": d.reason, "attempts": 0, "message_ids": {}}
        ob.append(rec)
        self.policy.seen(dedup_key or "", now, counted=d.action == "send")
        if d.action == "send":
            self._deliver(ob, rec, silent=d.silent)
        if self._digest_due(now):
            self.flush_digest(now)
        return rec["id"]

    def mute(self, minutes: int) -> datetime:
        return self.policy.mute(minutes, self.clock())

    def resend_pending(self) -> int:
        ob = self.outbox()
        n = 0
        for rec in ob.pending("pending"):
            n += self._deliver(ob, rec, silent=False)
        return n

    def flush_digest(self, now: datetime | None = None) -> str | None:
        now = now or self.clock()
        ob = self.outbox(now)
        waiting = ob.pending("digest")
        self._last_digest = now
        if not waiting or self.policy.in_quiet_hours(now):
            return None
        lines = [f"• {datetime.fromisoformat(r['ts']):%H:%M} {r['text']}" for r in waiting]
        rec = {"id": uuid.uuid4().hex[:12], "ts": now.isoformat(), "type": "digest", "severity": "INFO",
               "dedup_key": None, "audience": "trader", "text": "<b>Updates</b>\n" + "\n".join(lines),
               "payload": {"ids": [r["id"] for r in waiting]}, "buttons": [], "status": "pending",
               "reason": "", "attempts": 0, "message_ids": {}}
        ob.append(rec)
        for r in waiting:
            ob.update(r["id"], status="digested", digest_id=rec["id"])
        self._deliver(ob, rec, silent=True)
        return rec["id"]

    def _digest_due(self, now: datetime) -> bool:
        if self._last_digest is None:
            self._last_digest = now
            return False
        return (now - self._last_digest).total_seconds() >= 60 * self.cfg["digest_every_min"]

    # ------------------------------------------------------------ delivery
    def _deliver(self, ob: Outbox, rec: dict, silent: bool) -> int:
        chats = self._chats(rec["audience"])
        ids, err = dict(rec.get("message_ids") or {}), None
        for chat in chats:
            if str(chat) in ids:
                continue                              # already delivered to this chat
            try:
                ids[str(chat)] = self.transport.send_message(chat, rec["text"], silent=silent,
                                                             buttons=rec.get("buttons") or None)
            except TelegramError as exc:
                err = str(exc)
        done = bool(chats) and all(str(c) in ids for c in chats)
        ob.update(rec["id"], status="sent" if done else "pending", attempts=rec.get("attempts", 0) + 1,
                  message_ids=ids, error=err)
        if not done:
            log.warning("telegram delivery failed (%s); will retry: %s", rec["type"], err or "no chat configured")
        return int(done)


class DryRunNotifier(Notifier):
    """Same policy and outbox, no network: messages are logged and marked `dry`."""
    dry = True

    def __init__(self, **kw) -> None:
        super().__init__(transport=None, trader_chats=["dry"], admin_chat="dry-admin", **kw)

    def _deliver(self, ob: Outbox, rec: dict, silent: bool) -> int:
        log.info("[dry %s/%s] %s", rec["severity"], rec["audience"], rec["text"].replace("\n", " | ")[:300])
        ob.update(rec["id"], status="dry", attempts=rec.get("attempts", 0) + 1)
        return 1
