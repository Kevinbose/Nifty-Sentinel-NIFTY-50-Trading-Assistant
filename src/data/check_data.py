"""Summarise and sanity-check the downloaded free datasets."""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def yahoo_summary() -> None:
    print("\n== Yahoo Finance ==")
    for interval in ["1d", "1h", "15m", "5m", "1m"]:
        files = sorted(glob.glob(str(DATA / "raw" / "yahoo" / interval / "*.csv.gz")))
        if not files:
            print(f"{interval:>4}: none")
            continue
        rows, starts, ends, bad = 0, [], [], []
        for f in files:
            d = pd.read_csv(f, usecols=["datetime", "Open", "High", "Low", "Close", "Volume"])
            rows += len(d)
            starts.append(str(d["datetime"].iloc[0])[:10])
            ends.append(str(d["datetime"].iloc[-1])[:10])
            if ((d["High"] < d["Low"]) | d["Close"].isna()).mean() > 0.01:
                bad.append(Path(f).name)
        print(f"{interval:>4}: {len(files):3d} files, {rows:>9,d} rows, "
              f"earliest {min(starts)}, median start {sorted(starts)[len(starts)//2]}, latest {max(ends)}"
              + (f", suspicious: {bad}" if bad else ""))


def nse_summary() -> None:
    syms = set(pd.read_csv(DATA / "meta" / "nifty50_list.csv")["Symbol"].str.strip())
    print("\n== NSE security bhavcopy (delivery %) ==")
    files = sorted(glob.glob(str(DATA / "raw" / "nse_bhavcopy" / "*" / "*.csv.gz")))
    if files:
        last = pd.read_csv(files[-1])
        missing = syms - set(last.loc[last.SERIES == "EQ", "SYMBOL"])
        print(f"{len(files)} trading days, {Path(files[0]).stem[:8]} -> {Path(files[-1]).stem[:8]}; "
              f"Nifty 50 symbols missing on last day: {sorted(missing) or 'none'}")
    print("\n== NSE F&O bhavcopy ==")
    for sub in ["futures", "options_oi"]:
        files = sorted(glob.glob(str(DATA / "raw" / "nse_fo" / sub / "*.csv.gz")))
        if files:
            print(f"{sub:>10}: {len(files)} days, {Path(files[0]).stem[:8]} -> {Path(files[-1]).stem[:8]}")


def size() -> None:
    total = sum(p.stat().st_size for p in (DATA / "raw").rglob("*") if p.is_file())
    print(f"\nTotal on disk: {total/1e6:,.1f} MB")


if __name__ == "__main__":
    yahoo_summary()
    nse_summary()
    size()
