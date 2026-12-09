"""Telegram command bot (long polling, no public web server needed).

    .venv/Scripts/python -m src.notify.bot

Only chats listed in TELEGRAM_CHAT_IDS / TELEGRAM_ADMIN_CHAT_ID get answers.
Commands: /status /levels /today /mute N /help
Buttons on signal messages ("fb:<signal_id>:<action>") are logged to
data/live/<date>/feedback.jsonl so the weekly report can compare what the trader did.
"""
from __future__ import annotations

import html
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..common.config import PATHS
from . import get_notifier, telegram_settings
from .notifier import now_ist
from .outbox import Outbox
from .telegram import TelegramClient, TelegramError

log = logging.getLogger("bot")
HELP = ("<b>Commands</b>\n/status – is the system running, last price update\n"
        "/levels – today's key Nifty levels\n/today – today's alerts so far\n"
        "/mute 30 – pause non-urgent alerts for 30 minutes\n/help – this list")
ACTIONS = {"took": "Took it", "skipped": "Skipped", "exited": "Exited"}


def day_dir(now: datetime, base: Path | None = None) -> Path:
    return (base or PATHS.live) / str(now.date())


def cmd_status(now: datetime, base: Path | None = None) -> str:
    hb = day_dir(now, base) / "heartbeat.json"
    if not hb.exists():
        return "No live feed today yet (it starts at 09:05 on trading days)."
    h = json.loads(hb.read_text())
    last = h.get("last_tick") or "never"
    return (f"<b>Status</b>: {html.escape(str(h.get('state', '?')))}\nLast price update: {html.escape(str(last)[11:19] or last)}\n"
            f"Symbols streaming: {h.get('symbols_seen', 0)} · reconnects: {h.get('reconnects', 0)}")


def cmd_levels(now: datetime, base: Path | None = None) -> str:
    f = day_dir(now, base) / "index_levels_today.csv"
    if not f.exists():
        f = day_dir(now, base) / "levels_today.csv"
    if not f.exists():
        return "Today's levels are not ready yet (built around 08:30)."
    lv = pd.read_csv(f)
    row = lv[lv["symbol"] == "NIFTY50"] if "symbol" in lv else lv
    if row.empty:
        return "No Nifty levels in today's file."
    r = row.iloc[0]
    keys = [c for c in r.index if c != "symbol" and pd.notna(r[c]) and isinstance(r[c], (int, float))]
    lines = [f"{html.escape(k)}: {r[k]:,.1f}" for k in keys[:20]]
    return "<b>Nifty levels today</b>\n" + "\n".join(lines)


def cmd_today(now: datetime, base: Path | None = None) -> str:
    recs = [r for r in Outbox(now.date(), base).records() if r.get("type") != "digest"]
    if not recs:
        return "No alerts today yet."
    lines = [f"{r['ts'][11:16]} [{r['severity']}] {html.escape(r['text'].splitlines()[0][:80])}" for r in recs[-15:]]
    return f"<b>Today's alerts</b> ({len(recs)})\n" + "\n".join(lines)


def record_feedback(signal_id: str, chat_id: str, action: str, now: datetime, base: Path | None = None) -> None:
    f = day_dir(now, base) / "feedback.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"signal_id": signal_id, "chat_id": chat_id, "action": action,
                             "ts": now.isoformat()}) + "\n")


DECISION_NOTE = {"took": "✅ Your decision: Took it ({t}). Tap Exited when you close it; you'll also get "
                          "a message if it hits its stop or target.",
                 "skipped": "⏭ Your decision: Skipped ({t}). The next signal will be sent.",
                 "exited": "🏁 Your decision: Exited ({t})."}


def mark_card(client: TelegramClient, chat: str, message_id: int, signal_id: str, action: str, now: datetime,
              base: Path | None = None) -> None:
    """Edit the signal card to show the trader's latest tap (buttons stay, so he can tap Exited later)."""
    rec = next((r for r in Outbox(now.date(), base).records()
                if r.get("type") == "signal" and (r.get("payload") or {}).get("signal_id") == signal_id), None)
    if rec is None:
        return
    from ..reports.signal_card import buttons
    text = rec["text"] + "\n\n<b>" + html.escape(DECISION_NOTE[action].format(t=f"{now:%H:%M}"), quote=False) + "</b>"
    try:
        client.edit_message(chat, message_id, text, buttons=buttons(signal_id))
    except TelegramError as exc:
        log.warning("could not mark card: %s", exc)


def handle(update: dict, client: TelegramClient, allowed: set[str], notifier, base: Path | None = None) -> None:
    now = now_ist()
    if "callback_query" in update:
        cq = update["callback_query"]
        chat = str(cq.get("message", {}).get("chat", {}).get("id", ""))
        if chat not in allowed:
            return
        parts = (cq.get("data") or "").split(":")
        if len(parts) == 3 and parts[0] == "fb" and parts[2] in ACTIONS:
            record_feedback(parts[1], chat, parts[2], now, base)
            client.answer_callback(cq["id"], f"Noted: {ACTIONS[parts[2]]}")
            mid = cq.get("message", {}).get("message_id")
            if mid is not None:
                mark_card(client, chat, mid, parts[1], parts[2], now, base)
        return
    msg = update.get("message") or {}
    chat = str(msg.get("chat", {}).get("id", ""))
    text = (msg.get("text") or "").strip()
    if chat not in allowed or not text.startswith("/"):
        return
    cmd, *args = text.split()
    cmd = cmd.split("@")[0].lower()
    if cmd == "/status":
        reply = cmd_status(now, base)
    elif cmd == "/levels":
        reply = cmd_levels(now, base)
    elif cmd == "/today":
        reply = cmd_today(now, base)
    elif cmd == "/mute":
        mins = int(args[0]) if args and args[0].isdigit() else 30
        until = notifier.mute(min(mins, 24 * 60))
        reply = f"Muted non-urgent alerts until {until:%H:%M}. Urgent ones still come through."
    else:
        reply = HELP
    client.send_message(chat, reply)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    token, chats, admin = telegram_settings()
    if not token:
        raise SystemExit("set TELEGRAM_BOT_TOKEN in .env first")
    client = TelegramClient(token)
    allowed = set(chats) | ({admin} if admin else set())
    notifier = get_notifier()
    off_file = PATHS.live.parent / "ops" / "bot_offset.json"
    offset = json.loads(off_file.read_text())["offset"] if off_file.exists() else None
    log.info("bot running for %d chats", len(allowed))
    while True:
        try:
            for upd in client.get_updates(offset, timeout=30):
                offset = upd["update_id"] + 1
                try:
                    handle(upd, client, allowed, notifier)
                except (TelegramError, ValueError, KeyError) as exc:
                    log.warning("update failed: %s", exc)
                off_file.parent.mkdir(parents=True, exist_ok=True)
                off_file.write_text(json.dumps({"offset": offset}))
        except TelegramError as exc:
            log.warning("polling: %s", exc)
            time.sleep(10)


if __name__ == "__main__":
    main()
