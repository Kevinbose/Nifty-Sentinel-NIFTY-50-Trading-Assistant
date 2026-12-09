"""Minimal Telegram Bot API client over `requests` (no extra packages).

The bot token is part of every request URL, so every error message that leaves this module
is scrubbed of it; nothing here ever logs or prints the token or chat ids' secrets.
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger("telegram")
API = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 4096


class TelegramError(RuntimeError):
    pass


def scrub(text: str, token: str) -> str:
    return text.replace(token, "<token>") if token else text


def split_text(text: str, limit: int = LIMIT) -> list[str]:
    """Split on line breaks so no part exceeds Telegram's 4096-character limit."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:                       # one huge line: hard cut
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            parts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        parts.append(cur)
    return parts


def keyboard(buttons: list[list[tuple[str, str]]] | None) -> dict | None:
    if not buttons:
        return None
    return {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row] for row in buttons]}


class TelegramClient:
    def __init__(self, token: str, timeout: float = 15, retries: int = 3, session=None) -> None:
        if not token:
            raise TelegramError("TELEGRAM_BOT_TOKEN is empty")
        self._token = token
        self.timeout = timeout
        self.retries = retries
        self.http = session or requests.Session()

    def call(self, method: str, http_timeout: float | None = None, **payload) -> dict:
        url = API.format(token=self._token, method=method)
        last = "unknown error"
        for attempt in range(self.retries):
            try:
                r = self.http.post(url, json=payload, timeout=http_timeout or self.timeout)
                body = r.json() if r.content else {}
            except Exception as exc:          # noqa: BLE001 - any failure, scrubbed of the token
                last = scrub(f"{type(exc).__name__}: {exc}", self._token)
                time.sleep(min(2 ** attempt, 10))
                continue
            if body.get("ok"):
                return body.get("result", {})
            if r.status_code == 429:
                wait = int(body.get("parameters", {}).get("retry_after", 5))
                time.sleep(min(wait, 60))
                last = "rate limited by Telegram"
                continue
            last = scrub(f"HTTP {r.status_code}: {body.get('description', '')}", self._token)
            if r.status_code < 500:
                break                                       # bad request: retrying won't help
            time.sleep(min(2 ** attempt, 10))
        raise TelegramError(f"{method} failed: {last}")

    def send_message(self, chat_id: str, text: str, silent: bool = False,
                     buttons: list[list[tuple[str, str]]] | None = None) -> list[int]:
        ids = []
        parts = split_text(text)
        for i, part in enumerate(parts):
            payload = {"chat_id": chat_id, "text": part, "parse_mode": "HTML",
                       "disable_web_page_preview": True, "disable_notification": silent}
            kb = keyboard(buttons) if i == len(parts) - 1 else None
            if kb:
                payload["reply_markup"] = kb
            ids.append(self.call("sendMessage", **payload).get("message_id"))
        return ids

    def edit_message(self, chat_id: str, message_id: int, text: str,
                     buttons: list[list[tuple[str, str]]] | None = None) -> None:
        payload = {"chat_id": chat_id, "message_id": message_id, "text": text[:LIMIT], "parse_mode": "HTML",
                   "disable_web_page_preview": True}
        kb = keyboard(buttons) if buttons else None
        if kb:
            payload["reply_markup"] = kb                 # keep the buttons (Took it -> later Exited)
        self.call("editMessageText", **payload)

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        self.call("answerCallbackQuery", callback_query_id=callback_id, text=text)

    def get_updates(self, offset: int | None, timeout: int = 30) -> list[dict]:
        payload = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            payload["offset"] = offset
        return self.call("getUpdates", http_timeout=timeout + 10, **payload) or []
