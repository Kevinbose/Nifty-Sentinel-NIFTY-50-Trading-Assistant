"""Every message is written to data/live/<date>/outbox.jsonl before delivery.

The file is the single record of what the system said and when: the dashboard reads it, the
bot's /today command summarises it, failed sends are retried from it, and on restart the
notifier rebuilds its de-dup state from it (so a re-run never repeats a message).
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from ..common.config import PATHS


class Outbox:
    def __init__(self, day: date, base: Path | None = None) -> None:
        self.path = (base or PATHS.live) / str(day) / "outbox.jsonl"

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue                      # a torn last line after a crash
        return out

    def append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def update(self, msg_id: str, **fields) -> None:
        recs = self.records()
        for r in recs:
            if r.get("id") == msg_id:
                r.update(fields)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in recs),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def pending(self, status: str = "pending") -> list[dict]:
        return [r for r in self.records() if r.get("status") == status]
