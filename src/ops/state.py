"""Per-day job status + a single-instance lock, so jobs are idempotent and restarts are safe."""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..common.config import ROOT
from .calendar import IST

OPS = ROOT / "data" / "ops"


class DayState:
    def __init__(self, d: date, base: Path | None = None):
        self.path = (base or OPS / "state") / f"{d}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def status(self, job: str) -> str:
        return self.data.get(job, {}).get("status", "pending")

    def get(self, job: str) -> dict:
        return self.data.get(job, {})

    def set(self, job: str, status: str, **kw) -> None:
        rec = self.data.setdefault(job, {"attempts": 0})
        rec.update(status=status, at=str(pd.Timestamp.now(tz=IST).floor("s")), **kw)
        if status == "running":
            rec["attempts"] = rec.get("attempts", 0) + 1
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, SystemError):
        return False


class Lock:
    """data/ops/daemon.lock with pid + heartbeat. A stale lock (dead pid or >3 min old) is taken over."""

    def __init__(self, path: Path | None = None):
        self.path = path or OPS / "daemon.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def acquire(self) -> bool:
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text())
                age = (datetime.now().timestamp() - d.get("beat", 0))
                if d.get("pid") != os.getpid() and _alive(int(d.get("pid", -1))) and age < 180:
                    return False
            except (ValueError, OSError):
                pass
        self.beat()
        return True

    def beat(self) -> None:
        self.path.write_text(json.dumps({"pid": os.getpid(), "beat": datetime.now().timestamp()}))

    def release(self) -> None:
        try:
            if json.loads(self.path.read_text()).get("pid") == os.getpid():
                self.path.unlink()
        except (OSError, ValueError):
            pass
