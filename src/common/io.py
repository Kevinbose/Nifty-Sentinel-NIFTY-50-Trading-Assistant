"""Storage helpers: Snappy Parquet with schema validation.

Windows Smart App Control occasionally blocks pyarrow's Parquet DLL on first load; if that
happens we fall back to gzip CSV next to the requested path and log it, so the pipeline never
silently loses data. Readers accept either.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

log = logging.getLogger(__name__)


def write_table(df: pd.DataFrame, path: Path, partition_cols: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if partition_cols:
            if path.exists():
                import shutil
                shutil.rmtree(path)
            df.to_parquet(path, compression="snappy", index=False, partition_cols=partition_cols)
        else:
            df.to_parquet(path, compression="snappy", index=False)
        return path
    except ImportError as e:  # pragma: no cover - environment specific
        alt = path.with_suffix(".csv.gz")
        log.warning("parquet unavailable (%s); writing %s", e, alt)
        df.to_csv(alt, index=False)
        return alt


def read_table(path: Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path, columns=list(columns) if columns else None)
    alt = path.with_suffix(".csv.gz")
    if alt.exists():
        return pd.read_csv(alt, usecols=list(columns) if columns else None)
    raise FileNotFoundError(path)


class SchemaError(ValueError):
    pass


def validate(df: pd.DataFrame, name: str, required: dict[str, str], key: list[str] | None = None) -> None:
    """Assert columns + dtype kinds ('f' float, 'i' int, 'M' datetime, 'O' object, 'b' bool)
    and unique keys. Raises SchemaError with a precise message."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")
    for col, kind in required.items():
        k = df[col].dtype.kind
        ok = k == kind or (kind == "f" and k in "fi") or (kind == "O" and k in "OU") or (
            kind == "M" and isinstance(df[col].dtype, pd.DatetimeTZDtype))
        if not ok:
            raise SchemaError(f"{name}: column {col} dtype {df[col].dtype} != kind {kind}")
    if key and df.duplicated(key).any():
        n = int(df.duplicated(key).sum())
        raise SchemaError(f"{name}: {n} duplicate rows on key {key}")
    log.info("schema ok: %s rows=%d cols=%d", name, len(df), df.shape[1])
