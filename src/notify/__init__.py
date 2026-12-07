"""Telegram notifications for the trader (and ops alerts for the admin).

    from src.notify import get_notifier
    n = get_notifier()                    # NOTIFY_MODE=live|dry; dry if Telegram isn't configured
    n.send("kit", text, "SIGNAL", dedup_key="kit:2026-12-08")

.env keys: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS (comma list), TELEGRAM_ADMIN_CHAT_ID.
"""
from __future__ import annotations

import logging
import os

from ..common.env import load_env
from .notifier import DryRunNotifier, Notifier
from .telegram import TelegramClient

log = logging.getLogger("notify")


def telegram_settings() -> tuple[str, list[str], str | None]:
    load_env()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chats = [c.strip() for c in os.environ.get("TELEGRAM_CHAT_IDS", "").split(",") if c.strip()]
    admin = os.environ.get("TELEGRAM_ADMIN_CHAT_ID", "").strip() or None
    return token, chats, admin


def get_notifier(mode: str | None = None, **kw) -> Notifier:
    token, chats, admin = telegram_settings()
    mode = (mode or os.environ.get("NOTIFY_MODE") or ("live" if token and chats else "dry")).lower()
    if mode == "live":
        if not (token and chats):
            raise RuntimeError("NOTIFY_MODE=live needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_IDS in .env")
        from ..common.config import load_yaml
        http = load_yaml("notify.yaml")["http"]
        return Notifier(TelegramClient(token, http["timeout_s"], http["retries"]), chats, admin, **kw)
    if mode != "dry":
        raise ValueError("NOTIFY_MODE must be live or dry")
    return DryRunNotifier(**kw)


__all__ = ["get_notifier", "Notifier", "DryRunNotifier", "telegram_settings"]
