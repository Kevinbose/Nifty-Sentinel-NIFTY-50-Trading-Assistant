"""One-time helper: list chats that have messaged the bot, and send a test message.

    .venv/Scripts/python -m src.notify.setup            # prints chat ids (names only, no token)
    .venv/Scripts/python -m src.notify.setup --test     # sends "test" to TELEGRAM_CHAT_IDS
"""
from __future__ import annotations

import argparse

from . import get_notifier, telegram_settings
from .telegram import TelegramClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    token, chats, admin = telegram_settings()
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is empty in .env")
    if a.test:
        n = get_notifier("live")
        n.send("test", "✅ Nifty assistant connected. You will get alerts here.", "CRITICAL",
               dedup_key=None)
        n.send("test", "✅ Admin channel connected (system health alerts).", "CRITICAL", audience="admin")
        print("sent; check Telegram")
        return
    seen = {}
    for u in TelegramClient(token).get_updates(None, timeout=1):
        m = u.get("message") or u.get("callback_query", {}).get("message") or {}
        c = m.get("chat", {})
        if c:
            seen[str(c["id"])] = c.get("first_name") or c.get("title") or c.get("username") or "?"
    if not seen:
        print("No messages yet: open your bot in Telegram, press Start / send 'hi', then re-run.")
    for cid, name in seen.items():
        print(f"chat id {cid}  ({name})")
    print("Put these in .env: TELEGRAM_CHAT_IDS=<trader id>,<your id>  TELEGRAM_ADMIN_CHAT_ID=<your id>")


if __name__ == "__main__":
    main()
