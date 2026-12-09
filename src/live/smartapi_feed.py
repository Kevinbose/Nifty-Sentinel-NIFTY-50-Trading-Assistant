"""Angel One SmartAPI adapter: historical backfill + WebSocket 2.0 live ticks.

Not imported by the offline pipeline. Needs `pip install smartapi-python pyotp logzero
websocket-client` and these variables in the project's .env (git-ignored) or the environment:
    SMARTAPI_API_KEY, SMARTAPI_CLIENT_CODE, SMARTAPI_PIN, SMARTAPI_TOTP_SECRET
Since 2026-04-01 (SEBI retail-algo framework) API access also needs the static IP registered
with the broker; this module only READS market data, it never places orders.

Facts used (smartapi.angelone.in/docs, read 2026-12-07):
  getCandleData   intervals ONE_MINUTE..ONE_DAY; max days/request 1m:30, 3m:60, 5m:100, 10m:100,
                  15m:200, 30m:200, 1h:400, 1d:2000; "yyyy-MM-dd HH:mm"; rows
                  [timestamp(+05:30, bar OPEN), open, high, low, close, volume];
                  rate limit 2/s, 40/min, 2000/h per client code.
  WebSocket 2.0   wss://smartapisocket.angelone.in/smart-stream; <= 3 connections per client,
                  <= 1000 token-mode subscriptions per session; text "ping" every 30 s;
                  modes 1 LTP, 2 Quote, 3 SnapQuote; Quote carries exchange timestamp (ms),
                  LTP (paise), cumulative volume traded today, OHLC of the day.
  Scrip master    https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json

    python -m src.live.smartapi_feed backfill --interval 5m --days 1100   # once (~15 min)
    python -m src.live.smartapi_feed backfill --interval 1h --days 1100   # once (~3 min)
    python -m src.live.smartapi_feed backfill --interval 5m               # nightly: only new bars
    python -m src.live.smartapi_feed backfill --interval 5m --probe       # how far back index history goes
    python -m src.live.smartapi_feed backfill --interval 5m --symbols NIFTY50 BANKNIFTY INDIAVIX --since 2016-01-01
    python -m src.live.smartapi_feed stream            # during market hours
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import pandas as pd

from ..common.config import PATHS, features_cfg, pipeline_cfg
from ..common.env import load_env
from ..common.market import IST, nifty50

log = logging.getLogger("smartapi")
SCRIP_MASTER = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
INTERVALS = {"1m": ("ONE_MINUTE", 30), "3m": ("THREE_MINUTE", 60), "5m": ("FIVE_MINUTE", 100),
             "15m": ("FIFTEEN_MINUTE", 200), "30m": ("THIRTY_MINUTE", 200), "1h": ("ONE_HOUR", 400),
             "1d": ("ONE_DAY", 2000)}
# our index name -> scrip-master `symbol` (all 13 verified in the master on 2026-12-07)
INDEX_NAMES = {"NIFTY50": "Nifty 50", "BANKNIFTY": "Nifty Bank", "INDIAVIX": "India VIX",
               "NIFTYIT": "Nifty IT", "NIFTYAUTO": "Nifty Auto", "NIFTYFMCG": "Nifty FMCG",
               "NIFTYPHARMA": "Nifty Pharma", "NIFTYMETAL": "Nifty Metal", "NIFTYENERGY": "Nifty Energy",
               "NIFTYREALTY": "Nifty Realty", "NIFTYINFRA": "Nifty Infra", "NIFTYPSUBANK": "Nifty PSU Bank",
               "NIFTYFIN": "Nifty Fin Service"}
MIN_GAP_S = 2.5          # ~24 requests/minute: below the per-minute cap, kinder to the hourly one


def _env(name: str) -> str:
    load_env()
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"set environment variable {name} (see module docstring)")
    return v


def login():
    """Returns (SmartConnect, session dict). TOTP from the secret, PIN never logged."""
    import pyotp
    from SmartApi import SmartConnect
    api = SmartConnect(api_key=_env("SMARTAPI_API_KEY"))
    sess = api.generateSession(_env("SMARTAPI_CLIENT_CODE"), _env("SMARTAPI_PIN"),
                               pyotp.TOTP(_env("SMARTAPI_TOTP_SECRET")).now())
    if not sess.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {sess.get('message')}")
    return api, sess["data"]


def scrip_master(max_age_h: float = 20.0) -> pd.DataFrame:
    cache = PATHS.meta / "smartapi_scrip_master.json"
    if not cache.exists() or time.time() - cache.stat().st_mtime > max_age_h * 3600:
        import requests
        r = requests.get(SCRIP_MASTER, timeout=60)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(r.content)
    return pd.read_json(cache, dtype={"token": str})


def token_map(symbols: list[str]) -> dict[str, str]:
    """Our canonical symbol -> SmartAPI NSE cash token (from the public scrip master, cached
    for a day in data/meta/ so restarts and reconnects don't re-download ~40 MB)."""
    m = scrip_master()
    m = m[m["exch_seg"] == "NSE"]
    out = {}
    for s in symbols:
        if s in INDEX_NAMES:
            row = m[(m["symbol"] == INDEX_NAMES[s]) & (m["instrumenttype"] == "AMXIDX")]
        else:
            row = m[m["symbol"] == f"{s}-EQ"]
        if row.empty:
            log.warning("no SmartAPI token for %s", s)
            continue
        out[s] = str(row.iloc[0]["token"])
    return out


# ------------------------------------------------------------------ historical backfill
BACKOFF_S = [10, 30, 60, 120, 300, 600]   # waits after "exceeding access rate" / network errors


def _candles_with_retry(api, params: dict, sym: str):
    """getCandleData with back-off. Angel One also enforces per-hour/day caps that a steady
    1.6 s pace can hit; it answers with a non-JSON 'Access denied ... access rate' body."""
    for i, wait in enumerate([0] + BACKOFF_S):
        if wait:
            log.warning("%s: rate-limited or network error, waiting %ds (retry %d/%d)", sym, wait, i, len(BACKOFF_S))
            time.sleep(wait)
        try:
            return api.getCandleData(params)
        except Exception as exc:          # SDK raises DataException on the plain-text rate-limit body
            last = exc
            log.warning("%s: %s", sym, str(exc)[:160])
    raise RuntimeError(f"{sym}: still failing after {sum(BACKOFF_S)}s of back-off; re-run later (resumes)") from last


def _fetch_range(api, tok: str, sym: str, api_iv: str, max_days: int, t0, t1, pace: dict) -> list:
    """All candles in [t0, t1), chunked to the API's per-request limit, paced and retried."""
    rows = []
    while t0 < t1:
        t_end = min(t0 + pd.Timedelta(days=max_days), t1)
        wait = MIN_GAP_S - (time.time() - pace["last"])
        if wait > 0:
            time.sleep(wait)
        params = {"exchange": "NSE", "symboltoken": tok, "interval": api_iv,
                  "fromdate": t0.strftime("%Y-%m-%d %H:%M"), "todate": t_end.strftime("%Y-%m-%d %H:%M")}
        r = _candles_with_retry(api, params, sym)
        pace["last"] = time.time()
        if r and r.get("status") and r.get("data"):
            rows += r["data"]
        elif r and not r.get("status"):
            log.warning("%s %s..%s: %s", sym, t0.date(), t_end.date(), r.get("message"))
        t0 = t_end
    return rows


def backfill(interval: str, days: int, symbols: list[str] | None = None, since: str | None = None) -> None:
    """Writes data/raw/smartapi/<interval>/<SYMBOL>.csv.gz in the vendor-neutral raw schema
    (datetime = bar OPEN with +05:30, Open, High, Low, Close, Volume), resumable per symbol.

    Forward: from the newest stored bar (or now - days) up to now.
    Backward (`since`): also from `since` up to the oldest stored bar, walking back in chunks
    and stopping after 3 empty chunks (the broker's history has ended)."""
    api_iv, max_days = INTERVALS[interval]
    symbols = symbols or nifty50()["symbol"].tolist() + list(INDEX_NAMES)
    api, _ = login()
    toks = token_map(symbols)
    out_dir = PATHS.raw / "smartapi" / interval
    out_dir.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp.now(tz=IST).floor("min")
    start = end - pd.Timedelta(days=days)
    pace = {"last": 0.0}
    for sym, tok in toks.items():
        path = out_dir / f"{sym}.csv.gz"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        s0 = pd.Timestamp(old["datetime"].max()) if len(old) else start
        rows = _fetch_range(api, tok, sym, api_iv, max_days, s0, end, pace)
        if since is not None:
            lo = pd.Timestamp(since, tz=IST)
            t1 = pd.Timestamp(old["datetime"].min()) if len(old) else s0
            empty = 0
            while t1 > lo and empty < 3:
                t0 = max(t1 - pd.Timedelta(days=max_days), lo)
                chunk = _fetch_range(api, tok, sym, api_iv, max_days, t0, t1, pace)
                empty = 0 if chunk else empty + 1
                rows += chunk
                t1 = t0
            if empty >= 3:
                log.info("%s: no older history before %s", sym, t1.date())
        if rows:
            new = pd.DataFrame(rows, columns=["datetime", "Open", "High", "Low", "Close", "Volume"])
            df = pd.concat([old, new]).drop_duplicates("datetime", keep="last").sort_values("datetime")
            df.to_csv(path, index=False)
            log.info("%s %s rows=%d first=%s", interval, sym, len(df), df["datetime"].iloc[0][:10])


def probe(interval: str, symbols: list[str], first_year: int = 2010) -> None:
    """One small request per year to see how far back the broker's history goes (no files written)."""
    api_iv, _ = INTERVALS[interval]
    api, _ = login()
    toks = token_map(symbols)
    pace = {"last": 0.0}
    for sym, tok in toks.items():
        found = []
        for y in range(first_year, pd.Timestamp.now(tz=IST).year + 1):
            t0 = pd.Timestamp(f"{y}-03-01 09:15", tz=IST)
            rows = _fetch_range(api, tok, sym, api_iv, 10, t0, t0 + pd.Timedelta(days=7), pace)
            found.append(f"{y}:{len(rows)}")
        print(sym, interval, "rows in the first week of March each year ->", " ".join(found))


def today_bars(symbols: list[str], gap_s: float = 3.0, retry_s: float = 15.0, max_tries: int = 40,
               margin_s: float = 20.0) -> tuple[list[dict], pd.Timestamp]:
    """Late start: today's CLOSED 5-min candles from 09:15 up to `cut`, as aggregator-style dicts.

    Call it just as the live feed starts. `cut` is the first 5-min boundary at least `margin_s`
    after now, so the live feed sees every slot from `cut` on in full; this waits until `cut`
    has passed, then makes ONE request per symbol (09:15 -> now) and keeps bars that start before
    `cut`. Broker throttling is met with steady `retry_s` waits (not the long back-off used for
    big backfills). Returns (bars, cut)."""
    now = pd.Timestamp.now(tz=IST)
    cut = (now + pd.Timedelta(seconds=margin_s)).ceil("5min")
    for i in range(max_tries):                 # the login call is throttled too
        try:
            api, _ = login()
            break
        except Exception as exc:
            log.warning("login for today's candles: %s (retry %d)", str(exc)[:120], i + 1)
            time.sleep(retry_s)
    else:
        raise RuntimeError("could not log in for today's candles")
    toks = token_map(symbols)
    wait = (cut - pd.Timestamp.now(tz=IST)).total_seconds() + 5
    if wait > 0:
        time.sleep(wait)
    t0 = cut.normalize() + pd.Timedelta(hours=9, minutes=15)
    out = []
    for sym, tok in toks.items():
        params = {"exchange": "NSE", "symboltoken": tok, "interval": "FIVE_MINUTE",
                  "fromdate": t0.strftime("%Y-%m-%d %H:%M"),
                  "todate": pd.Timestamp.now(tz=IST).strftime("%Y-%m-%d %H:%M")}
        r = None
        for i in range(max_tries):
            time.sleep(gap_s if i == 0 else retry_s)
            try:
                r = api.getCandleData(params)
                break
            except Exception as exc:          # plain-text "exceeding access rate" body
                log.warning("%s: %s (retry %d)", sym, str(exc)[:120], i + 1)
        if not (r and r.get("status") and r.get("data")):
            log.warning("%s: no candles for today (%s)", sym, (r or {}).get("message"))
            continue
        for ts, o, h, l, c, v in r["data"]:
            bs = pd.Timestamp(ts).tz_convert(IST)
            if bs < cut:
                out.append({"symbol": sym, "bar_start": bs, "open": float(o), "high": float(h),
                            "low": float(l), "close": float(c), "volume": float(v or 0)})
    return out, cut


# ------------------------------------------------------------------ live stream
def stream(on_bars, symbols: list[str] | None = None, stop_at: str | None = None,
           on_health=None, max_reconnects: int = 20) -> None:
    """Subscribe in Quote mode and push closed bars to `on_bars(intraday_df, hourly_df)`.

    Returns shortly after `stop_at` (default: session close): the ticker thread does the final
    flush and closes the socket, and a watchdog closes it too if the ticker is stuck. If the
    socket drops before then, it logs in again and reconnects with back-off (bars are rebuilt
    from cumulative volume, so a short gap loses no volume). `on_health(dict)` is called every
    second with last tick/bar times for heartbeat files and feed-down alerts."""
    import threading

    from SmartApi.smartWebSocketV2 import SmartWebSocketV2

    from .bar_aggregator import BarAggregator

    symbols = symbols or nifty50()["symbol"].tolist() + list(INDEX_NAMES)
    close_t = pd.Timestamp(stop_at or pipeline_cfg()["session"]["close"]).time()
    step = {"1m": 1, "3m": 3, "5m": 5, "15m": 15}[features_cfg()["intraday"]["interval"]]
    agg, agg_h = BarAggregator(step), BarAggregator(60)
    lock = threading.Lock()
    done = threading.Event()
    health = {"state": "starting", "last_tick": None, "last_bar": None, "ticks": 0,
              "symbols_seen": 0, "reconnects": 0}
    seen: set[str] = set()
    holder: dict = {}

    def emit(bars, bars_h):
        if bars or bars_h:
            health["last_bar"] = pd.Timestamp.now(tz=IST).isoformat()
            on_bars(agg.to_frame(bars), agg_h.to_frame(bars_h))

    def past_close(now) -> bool:
        return now.time() > close_t

    def close_ws():
        ws = holder.get("ws")
        if ws is not None:
            try:
                ws.close_connection()
            except Exception as exc:       # already closed
                log.debug("close: %s", exc)

    def ticker():
        while not done.is_set():
            time.sleep(1.0)
            now = pd.Timestamp.now(tz=IST)
            try:
                with lock:
                    emit(agg.flush(now), agg_h.flush(now))
            except Exception:
                log.exception("bar flush failed")
            if on_health is not None:
                try:
                    on_health(dict(health))
                except Exception:
                    log.exception("on_health failed")
            if past_close(now):
                with lock:
                    emit(agg.flush(now + pd.Timedelta(hours=1)), agg_h.flush(now + pd.Timedelta(hours=1)))
                health["state"] = "closed"
                if on_health is not None:
                    try:
                        on_health(dict(health))       # heartbeat shows "closed" after the session
                    except Exception:
                        log.exception("on_health failed")
                done.set()
                close_ws()

    threading.Thread(target=ticker, daemon=True).start()
    attempt = 0
    while not done.is_set() and attempt <= max_reconnects:
        try:
            api, sess = login()
            toks = token_map(symbols)
            by_tok = {v: k for k, v in toks.items()}

            def on_data(_ws, msg, by_tok=by_tok):
                sym = by_tok.get(str(msg.get("token", "")).strip("\x00"))
                if sym is None:
                    return
                ts = int(msg["exchange_timestamp"])
                ltp = msg["last_traded_price"] / 100.0
                cum = float(msg.get("volume_trade_for_the_day", 0))
                health["last_tick"] = pd.Timestamp(ts, unit="ms", tz=IST).isoformat()
                health["ticks"] += 1
                if sym not in seen:
                    seen.add(sym)
                    health["symbols_seen"] = len(seen)
                with lock:
                    emit(agg.on_tick(sym, ts, ltp, cum), agg_h.on_tick(sym, ts, ltp, cum))

            ws = SmartWebSocketV2(sess["jwtToken"], _env("SMARTAPI_API_KEY"), _env("SMARTAPI_CLIENT_CODE"),
                                  api.getfeedToken(), max_retry_attempt=3, retry_strategy=1, retry_delay=5)
            holder["ws"] = ws
            ws.on_data = on_data
            ws.on_open = lambda _ws, ws=ws, toks=toks: (
                health.update(state="live"),
                ws.subscribe("trading01", 2, [{"exchangeType": 1, "tokens": list(toks.values())}]))
            ws.on_error = lambda _ws, err: log.error("websocket error: %s", str(err)[:200])
            # connect() blocks until the socket closes. On 2026-12-09 its close callback raised at 15:31 and
            # connect() never returned, so the day's close/EOD never ran: run it in a thread and stop waiting
            # once the session is over (the thread is a daemon thread; the process can exit).
            conn = threading.Thread(target=ws.connect, daemon=True)
            conn.start()
            while conn.is_alive() and not done.is_set():
                conn.join(1.0)
            if done.is_set() and conn.is_alive():
                close_ws()
                conn.join(10.0)
        except Exception as exc:
            log.error("stream connection failed: %s", str(exc)[:200])
        if done.is_set():
            break
        attempt += 1
        health.update(state="reconnecting", reconnects=attempt)
        wait = min(5 * 2 ** min(attempt, 5), 120)
        log.warning("websocket closed before the session end; reconnecting in %ds (%d/%d)", wait, attempt, max_reconnects)
        done.wait(wait)
    done.set()
    log.info("stream stopped (%s)", health["state"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--interval", default="5m", choices=list(INTERVALS))
    b.add_argument("--days", type=int, default=1100)
    b.add_argument("--symbols", nargs="+", help="default: Nifty 50 stocks + 13 indices")
    b.add_argument("--since", help="also extend history backwards to this date, e.g. 2016-01-01")
    b.add_argument("--probe", action="store_true", help="only print how far back history exists; writes nothing")
    sub.add_parser("stream")
    a = ap.parse_args()
    if a.cmd == "backfill":
        if a.probe:
            probe(a.interval, a.symbols or ["NIFTY50", "BANKNIFTY", "INDIAVIX"])
        else:
            backfill(a.interval, a.days, a.symbols, a.since)
    else:
        from .engine import LiveEngine
        from .premarket import prepare_session
        engine = LiveEngine(prepare_session(write=True))

        day_dir = PATHS.live / str(engine.ctx.session_date.date())
        day_dir.mkdir(parents=True, exist_ok=True)

        def keep(df: pd.DataFrame, name: str) -> None:
            """Today's self-built bars (raw prices). Tonight's backfill replaces them with the
            broker's official candles in data/raw/smartapi/, which training uses."""
            if df is not None and len(df):
                f = day_dir / name
                df.to_csv(f, mode="a", header=not f.exists(), index=False)

        scorer = None
        try:                                   # meta-model bundle from `python -m src.model.train`
            from ..model.inference import LiveScorer, ModelBundle
            scorer = LiveScorer(ModelBundle.load())
            log.info("signals on: model %s", scorer.bundle.run_id)
        except FileNotFoundError:
            log.warning("no trained model in models/ - streaming features only")

        def on_bars(intraday: pd.DataFrame, hourly: pd.DataFrame) -> None:
            keep(intraday, "bars_intraday.csv")
            keep(hourly, "bars_1h.csv")
            engine.on_bars(hourly, kind="hourly")
            rows = engine.on_bars(intraday)
            if len(rows):
                out = day_dir / "features_stream.csv"
                rows.to_csv(out, mode="a", header=not Path(out).exists(), index=False)
                log.info("features for %d symbols at %s", len(rows), rows["bar_end"].max())
            if scorer is not None and len(rows):
                sig = engine.signals(scorer)
                if len(sig):
                    keep(sig, "signals_stream.csv")   # for the trader's manual review - no orders are sent
                    for r in sig[sig["take"]].itertuples():
                        log.info("SIGNAL %s %s %s p=%.2f qty=%d stop=%.2f target=%.2f | %s", r.strategy_id, r.symbol,
                                 "LONG" if r.side > 0 else "SHORT", r.p, r.qty, r.stop_raw, r.target_raw, r.reasons)
        stream(on_bars)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
