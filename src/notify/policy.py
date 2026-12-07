"""When a message may go out: de-duplication, rate limit, quiet hours, mute, INFO digests.

Pure logic with an explicit `now`, so it is testable and the same rules apply live and in replay.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

SEVERITIES = ("INFO", "SIGNAL", "WARN", "CRITICAL")


@dataclass(frozen=True)
class Decision:
    action: str          # "send" | "digest" | "suppress" | "drop"
    reason: str = ""
    silent: bool = False


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


class Policy:
    def __init__(self, cfg: dict, mute_file: Path | None = None) -> None:
        self.cfg = cfg
        self.max_n = int(cfg["rate_limit"]["max_messages"])
        self.window = timedelta(minutes=int(cfg["rate_limit"]["window_min"]))
        self.quiet = (_t(cfg["quiet_hours"]["start"]), _t(cfg["quiet_hours"]["end"]))
        self.mute_file = mute_file
        self.last_sent: dict[str, datetime] = {}
        self.sent_times: deque[datetime] = deque()

    # ------------------------------------------------------------ state
    def cooldown(self, msg_type: str) -> timedelta | None:
        m = self.cfg["cooldown_min"].get(msg_type, self.cfg["cooldown_min"]["default"])
        return None if m == 0 else timedelta(minutes=m)          # None = once per day

    def seen(self, dedup_key: str, ts: datetime, counted: bool) -> None:
        """Register a message already in today's outbox (also used after every send)."""
        if dedup_key:
            prev = self.last_sent.get(dedup_key)
            self.last_sent[dedup_key] = ts if prev is None else max(prev, ts)
        if counted:
            self.sent_times.append(ts)

    def mute(self, minutes: int, now: datetime) -> datetime:
        until = now + timedelta(minutes=minutes)
        if self.mute_file is not None:
            self.mute_file.parent.mkdir(parents=True, exist_ok=True)
            self.mute_file.write_text(json.dumps({"until": until.isoformat()}))
        self._mute_until = until
        return until

    def muted_until(self) -> datetime | None:
        if self.mute_file is not None and self.mute_file.exists():
            try:
                return datetime.fromisoformat(json.loads(self.mute_file.read_text())["until"])
            except (ValueError, KeyError):
                return None
        return getattr(self, "_mute_until", None)

    def in_quiet_hours(self, now: datetime) -> bool:
        a, b = self.quiet
        t = now.time()
        return (t >= a or t < b) if a > b else (a <= t < b)

    # ------------------------------------------------------------ decision
    def decide(self, msg_type: str, severity: str, dedup_key: str | None, now: datetime) -> Decision:
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        if dedup_key and dedup_key in self.last_sent:
            cd = self.cooldown(msg_type)
            last = self.last_sent[dedup_key]
            if cd is None and last.date() == now.date():
                return Decision("drop", "duplicate (once per day)")
            if cd is not None and now - last < cd:
                return Decision("drop", f"duplicate within {int(cd.total_seconds() // 60)} min")
        if severity == "CRITICAL":
            return Decision("send")
        mu = self.muted_until()
        if mu is not None and now < mu:
            return Decision("suppress", f"muted until {mu:%H:%M}")
        if self.in_quiet_hours(now):
            return Decision("suppress", "quiet hours")
        if severity == "INFO":
            return Decision("digest", "info batched", silent=True)
        while self.sent_times and now - self.sent_times[0] > self.window:
            self.sent_times.popleft()
        if len(self.sent_times) >= self.max_n:
            return Decision("digest", "rate limit", silent=True)
        return Decision("send", silent=False)
