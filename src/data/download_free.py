"""Download all free datasets for the Nifty 50 universe.

Sources (all free, no login):
  - NSE archives: Nifty 50 constituents, daily security bhavcopy (with delivery %),
    F&O bhavcopy (UDiFF format, futures rows + per-underlying option OI totals).
  - Yahoo Finance via yfinance: daily (max history), 1h (~730d), 15m/5m (60d), 1m (~29d)
    for the 50 stocks, Indian indices, and global context series.

Resumable: files that already exist are skipped. Run:
    .venv/Scripts/python src/data/download_free.py [--years 3] [--only yahoo|bhav|fo|meta]
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):                 # run as a script path: make `src` importable
    sys.path.insert(0, str(ROOT))
from src.common.config import pipeline_cfg   # noqa: E402
from src.common.market import IST, at_time   # noqa: E402
DATA = ROOT / "data"
META = DATA / "meta"
YAHOO = DATA / "raw" / "yahoo"
BHAV = DATA / "raw" / "nse_bhavcopy"
FO = DATA / "raw" / "nse_fo"
LOG = DATA / "download.log"

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36", "Accept": "*/*"}

INDICES = {
    "^NSEI": "NIFTY50", "^NSEBANK": "BANKNIFTY", "^INDIAVIX": "INDIAVIX",
    "^CNXIT": "NIFTYIT", "^CNXAUTO": "NIFTYAUTO", "^CNXFMCG": "NIFTYFMCG",
    "^CNXPHARMA": "NIFTYPHARMA", "^CNXMETAL": "NIFTYMETAL", "^CNXENERGY": "NIFTYENERGY",
    "^CNXREALTY": "NIFTYREALTY", "^CNXINFRA": "NIFTYINFRA", "^CNXPSUBANK": "NIFTYPSUBANK",
    "NIFTY_FIN_SERVICE.NS": "NIFTYFIN",
}
GLOBAL = {
    "^GSPC": "SP500", "^IXIC": "NASDAQ", "^DJI": "DOW", "^N225": "NIKKEI", "^HSI": "HANGSENG",
    "USDINR=X": "USDINR", "CL=F": "WTI_CRUDE", "BZ=F": "BRENT", "GC=F": "GOLD", "^TNX": "US10Y", "DX-Y.NYB": "DXY",
}

log = logging.getLogger("dl")


def setup_logging() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG, encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])


def get(session: requests.Session, url: str, tries: int = 3) -> requests.Response | None:
    for i in range(tries):
        try:
            r = session.get(url, headers=UA, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r
            log.warning("HTTP %s %s", r.status_code, url)
        except requests.RequestException as e:
            log.warning("error %s %s", e, url)
        time.sleep(2 * (i + 1))
    return None


# ---------------------------------------------------------------- meta
def download_meta(s: requests.Session) -> list[str]:
    META.mkdir(parents=True, exist_ok=True)
    out = META / "nifty50_list.csv"
    r = get(s, "https://archives.nseindia.com/content/indices/ind_nifty50list.csv")
    if r is None:
        raise SystemExit("Could not fetch Nifty 50 list")
    out.write_bytes(r.content)
    df = pd.read_csv(out)
    log.info("Nifty 50 list: %d symbols", len(df))
    return df["Symbol"].str.strip().tolist()


# ---------------------------------------------------------------- yahoo
def _save(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "datetime"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)  # keep datetime index


def complete_only(df: pd.DataFrame, name: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop daily bars that are still forming. Yahoo returns today's bar while the market is open
    (oil, gold, dollar and US-bond futures trade almost round the clock), and once saved it looked
    like a final close: on 9 Dec 2026 the evening download stored Brent at -1.7% for the day; it
    closed +0.95%. A bar dated D is kept only after D <close> in its exchange's time zone
    (configs/pipeline.yaml global_series; Indian series: the 15:30 IST close)."""
    if df is None or df.empty:
        return df
    cfg = pipeline_cfg()
    g = cfg["global_series"].get(name)
    hm, tz = (g["close"], g["tz"]) if g else (cfg["session"]["close"], IST)
    day = pd.Series(pd.to_datetime(pd.Index(df.index).astype(str).str[:10]), index=range(len(df)))
    closes = at_time(day, hm, tz=tz)
    now = pd.Timestamp.now(tz=IST) if now is None else pd.Timestamp(now).tz_convert(IST)
    keep = (closes <= now).to_numpy()
    if not keep.all():
        log.info("yahoo 1d  %-14s dropped %d bar(s) still trading", name, int((~keep).sum()))
    return df[keep]


def _refresh_daily(tk: str, name: str, path: Path, days: int) -> None:
    """Append the last `days` of daily bars to an existing file (the nightly run used to skip
    existing files, so daily/global series never advanced). Rows are keyed by their date string."""
    new = yf.Ticker(tk).history(period=f"{days}d", interval="1d", auto_adjust=False, actions=True)
    if new is None or new.empty:
        return
    if isinstance(new.columns, pd.MultiIndex):
        new.columns = new.columns.get_level_values(0)
    new.index = new.index.astype(str)
    new.index.name = "datetime"
    new = complete_only(new, name)
    old = pd.read_csv(path, index_col=0, dtype={0: str})
    old = complete_only(old, name)            # a partial bar saved by an older run is dropped too
    df = pd.concat([old, new[[c for c in new.columns if c in old.columns]]])
    df = df[~df.index.str[:10].duplicated(keep="last")].sort_index()
    df.to_csv(path)
    log.info("yahoo 1d  %-14s refreshed, last=%s", name, df.index[-1][:10])


def refresh_globals(days: int = 7) -> int:
    """Morning refresh (08:15 IST): the last `days` daily bars of the global series and India VIX,
    so the day's context uses last night's FINAL US / oil / dollar closes and yesterday's Asian
    closes. Returns how many series failed."""
    failed = 0
    for tk, name in (GLOBAL | {"^INDIAVIX": "INDIAVIX"}).items():
        path = YAHOO / "1d" / f"{name}.csv.gz"
        try:
            if path.exists():
                _refresh_daily(tk, name, path, days)
            else:
                _save(complete_only(yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=False,
                                                          actions=True), name), path)
        except Exception as e:  # noqa: BLE001
            failed += 1
            log.warning("yahoo refresh %s failed: %s", name, e)
        time.sleep(0.3)
    return failed


def download_yahoo(symbols: list[str], refresh_days: int = 0) -> None:
    tickers = {f"{s}.NS": s for s in symbols} | INDICES | GLOBAL
    plans = [("1d", dict(period="max")), ("1h", dict(period="730d")),
             ("15m", dict(period="60d")), ("5m", dict(period="60d"))]
    for interval, kw in plans:
        for tk, name in tickers.items():
            if interval != "1d" and tk in GLOBAL:
                continue  # global series only needed daily
            path = YAHOO / interval / f"{name}.csv.gz"
            if path.exists():
                if interval == "1d" and refresh_days > 0:
                    try:
                        _refresh_daily(tk, name, path, refresh_days)
                    except Exception as e:  # noqa: BLE001
                        log.warning("yahoo refresh %s failed: %s", name, e)
                    time.sleep(0.3)
                continue
            try:
                df = yf.Ticker(tk).history(interval=interval, auto_adjust=False, actions=True, **kw)
                if interval == "1d":
                    df = complete_only(df, name)
                _save(df, path)
                log.info("yahoo %s %-14s rows=%d", interval, name, len(df))
            except Exception as e:  # noqa: BLE001
                log.warning("yahoo %s %s failed: %s", interval, name, e)
            time.sleep(0.4)
    # 1m: Yahoo allows 7-day windows inside the last 30 days -> 4 chunks
    end = datetime.now()
    for tk, name in tickers.items():
        if tk in GLOBAL:
            continue
        path = YAHOO / "1m" / f"{name}.csv.gz"
        if path.exists():
            continue
        parts = []
        for k in range(4):
            e = end - timedelta(days=7 * k)
            st = e - timedelta(days=7)
            try:
                parts.append(yf.Ticker(tk).history(interval="1m", start=st, end=e, auto_adjust=False))
            except Exception as ex:  # noqa: BLE001
                log.warning("yahoo 1m %s chunk %d failed: %s", name, k, ex)
            time.sleep(0.4)
        parts = [p for p in parts if p is not None and not p.empty]
        if parts:
            df = pd.concat(parts).sort_index()
            df = df[~df.index.duplicated()]
            _save(df, path)
            log.info("yahoo 1m  %-14s rows=%d", name, len(df))


# ---------------------------------------------------------------- bhavcopy
def trading_days(years: float) -> list[date]:
    d, today = date.today() - timedelta(days=int(365 * years)), date.today()
    out = []
    while d <= today:
        out.append(d)  # weekends included: NSE holds rare special/Budget/DR sessions
        d += timedelta(days=1)
    return out


def download_bhavcopy(s: requests.Session, years: float) -> None:
    """sec_bhavdata_full: OHLC, volume, turnover, trades, delivery qty & % for every NSE symbol."""
    BHAV.mkdir(parents=True, exist_ok=True)
    for d in trading_days(years):
        out = BHAV / f"{d:%Y}" / f"{d:%Y%m%d}.csv.gz"
        if out.exists():
            continue
        r = get(s, f"https://archives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
        if r is None:
            continue  # holiday / not published
        df = pd.read_csv(io.BytesIO(r.content))
        df.columns = [c.strip() for c in df.columns]
        for c in df.select_dtypes("object"):
            df[c] = df[c].str.strip()
        for c in ["DELIV_QTY", "DELIV_PER"]:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        log.info("bhav %s rows=%d", d, len(df))
        time.sleep(0.35)


def download_fo(s: requests.Session, years: float) -> None:
    """UDiFF F&O bhavcopy (format since Jul 2024). Keeps all futures rows and
    per-underlying/expiry call & put OI totals (enough for PCR / OI-change features)."""
    FO.mkdir(parents=True, exist_ok=True)
    start = max(date(2024, 7, 8), date.today() - timedelta(days=int(365 * years)))
    for d in [x for x in trading_days(years) if x >= start]:
        fut_out = FO / "futures" / f"{d:%Y%m%d}.csv.gz"
        opt_out = FO / "options_oi" / f"{d:%Y%m%d}.csv.gz"
        stk_out = FO / "options_strikes" / f"{d:%Y%m%d}.csv.gz"
        if fut_out.exists() and opt_out.exists() and stk_out.exists():
            continue
        r = get(s, f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
        if r is None:
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        fut = df[df["FinInstrmTp"].isin(["STF", "IDF"])]
        opt = df[df["FinInstrmTp"].isin(["STO", "IDO"])]
        agg = (opt.groupby(["TckrSymb", "XpryDt", "OptnTp"], as_index=False)
                  .agg(OpnIntrst=("OpnIntrst", "sum"), ChngInOpnIntrst=("ChngInOpnIntrst", "sum"),
                       TtlTradgVol=("TtlTradgVol", "sum")))
        agg.insert(0, "TradDt", d.isoformat())
        # strike-level OI for OI walls: drop dead strikes and far-OTM strikes (>25% from spot)
        stk = opt[(opt["OpnIntrst"] > 0)
                  & ((opt["StrkPric"] / opt["UndrlygPric"] - 1).abs() <= 0.25)][
            ["TradDt", "TckrSymb", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp", "ClsPric",
             "SttlmPric", "UndrlygPric", "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol"]]
        for frame, path in [(fut, fut_out), (agg, opt_out), (stk, stk_out)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
        log.info("fo   %s futures=%d option_groups=%d strikes=%d", d, len(fut), len(agg), len(stk))
        time.sleep(0.35)


def download_fo_ohlc(s: requests.Session, years: float) -> None:
    """Nifty index options' daily open / high / low / close / last-trade prices from the same UDiFF
    F&O bhavcopy (strikes within 5% of the index, expiries up to 45 days). Used only to measure how
    much value premiums lose during market hours (src/labels/option_pricing.py --clock)."""
    out_dir = FO / "nifty_options_ohlc"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = max(date(2024, 7, 8), date.today() - timedelta(days=int(365 * years)))
    for d in [x for x in trading_days(years) if x >= start]:
        out = out_dir / f"{d:%Y%m%d}.csv.gz"
        if out.exists():
            continue
        r = get(s, f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
        if r is None:
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        o = df[(df["TckrSymb"] == "NIFTY") & (df["FinInstrmTp"] == "IDO")]
        dte = (pd.to_datetime(o["XpryDt"]) - pd.Timestamp(d)).dt.days
        o = o[((o["StrkPric"] / o["UndrlygPric"] - 1).abs() <= 0.05) & (dte <= 45)][
            ["TradDt", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "HghPric", "LwPric", "ClsPric", "LastPric",
             "UndrlygPric", "TtlTradgVol", "TtlNbOfTxsExctd"]]
        o.to_csv(out, index=False)
        log.info("fo-ohlc %s nifty option rows=%d", d, len(o))
        time.sleep(0.35)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=3.0, help="history for NSE archives")
    ap.add_argument("--only", choices=["meta", "yahoo", "bhav", "fo", "fo-ohlc", "globals"],
                    help="fo-ohlc: Nifty option open/close prices only (not part of the default run); "
                         "globals: morning refresh of the global daily series + India VIX")
    ap.add_argument("--refresh-recent", type=int, default=0, metavar="DAYS",
                    help="also append the last DAYS of Yahoo daily/global bars to existing files (nightly)")
    a = ap.parse_args()
    setup_logging()
    s = requests.Session()
    if a.only == "fo-ohlc":
        download_fo_ohlc(s, a.years)
        log.info("done")
        return
    if a.only == "globals":
        bad = refresh_globals(max(a.refresh_recent, 7))
        log.info("globals refreshed (%d failed)", bad)
        if bad > len(GLOBAL) // 2:
            raise SystemExit(f"global refresh failed for {bad} series")
        return
    symbols = download_meta(s)
    if a.only in (None, "yahoo"):
        download_yahoo(symbols, a.refresh_recent)
    if a.only in (None, "bhav"):
        download_bhavcopy(s, a.years)
    if a.only in (None, "fo"):
        download_fo(s, a.years)
    log.info("done")


if __name__ == "__main__":
    main()
