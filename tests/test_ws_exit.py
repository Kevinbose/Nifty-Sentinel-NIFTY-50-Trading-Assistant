"""The live stream must return by itself shortly after its stop time, even though the websocket
library's connect() blocks forever: the ticker thread flushes the last bars and closes the socket."""
import sys
import threading
import time
import types

import pandas as pd
import pytest


class FakeWS:
    def __init__(self, *a, **k):
        self.closed = threading.Event()
        self.on_data = self.on_open = self.on_error = None

    def subscribe(self, *a, **k):
        pass

    def connect(self):
        self.on_open(self)
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        for i in range(3):
            self.on_data(self, {"token": "99926000", "exchange_timestamp": int(now.timestamp() * 1000) + i,
                                "last_traded_price": 2560000 + i, "volume_trade_for_the_day": 0})
        self.closed.wait(30)                         # blocks like the real socket

    def close_connection(self):
        self.closed.set()


def test_stream_returns_after_stop(monkeypatch):
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if now.hour == 23 and now.minute >= 58:
        pytest.skip("too close to midnight for a wall-clock stop time")
    from src.live import smartapi_feed as f
    mod = types.ModuleType("SmartApi.smartWebSocketV2")
    mod.SmartWebSocketV2 = FakeWS
    monkeypatch.setitem(sys.modules, "SmartApi.smartWebSocketV2", mod)
    monkeypatch.setattr(f, "login", lambda: (types.SimpleNamespace(getfeedToken=lambda: "x"), {"jwtToken": "t"}))
    monkeypatch.setattr(f, "token_map", lambda syms: {"NIFTY50": "99926000"})
    monkeypatch.setattr(f, "_env", lambda name: "x")
    health = []
    stop = (now + pd.Timedelta(seconds=3)).strftime("%H:%M:%S")
    t0 = time.time()
    f.stream(lambda a, b: None, symbols=["NIFTY50"], stop_at=stop, on_health=health.append)
    assert time.time() - t0 < 15
    assert health and health[-1]["state"] == "closed" and health[-1]["ticks"] == 3
