"""Date helpers: dates are int32 'days since 1970-01-01'; quarters are int ids (year*4 + q-1)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NO_DELETION = 10**6  # far-future day number used for "no deletion date"


def to_days(values) -> np.ndarray:
    """Convert dates (datetime64, 'YYYY-MM-DD', 'YYYYMMDD' strings/ints) to int32 day numbers."""
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        d = s.values.astype("datetime64[D]")
    else:
        txt = s.astype(object).astype(str).str.strip()
        fmt = "%Y%m%d" if txt.str.fullmatch(r"\d{8}").all() else None
        d = pd.to_datetime(txt, format=fmt).values.astype("datetime64[D]")
    return d.astype(np.int64).astype(np.int32)


def date_str_to_day(s: str | None) -> int:
    """'20250215' / '2025-02-15' -> day number. '*', '' or None -> NO_DELETION."""
    if s is None:
        return NO_DELETION
    s = str(s).strip()
    if s in ("", "*", "nan", "None"):
        return NO_DELETION
    s = s.replace("-", "")
    return int(np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}", "D").astype(np.int64))


def day_to_str(day: int) -> str:
    if day >= NO_DELETION:
        return "*"
    return str(np.datetime64(int(day), "D"))


def qid_from_days(days: np.ndarray) -> np.ndarray:
    d = np.asarray(days).astype("datetime64[D]")
    year = d.astype("datetime64[Y]").astype(np.int64) + 1970
    month = d.astype("datetime64[M]").astype(np.int64) % 12
    return (year * 4 + month // 3).astype(np.int32)


def qlabel(qid: int) -> str:
    return f"{qid // 4}Q{qid % 4 + 1}"


def parse_qlabel(label: str) -> int:
    m = re.fullmatch(r"(\d{4})Q([1-4])", label.strip().upper())
    if not m:
        raise ValueError(f"bad quarter label {label!r}, expected e.g. 2025Q1")
    return int(m.group(1)) * 4 + int(m.group(2)) - 1


def quarter_start_day(qid: int) -> int:
    y, q = qid // 4, qid % 4
    return int(np.datetime64(f"{y}-{q * 3 + 1:02d}-01", "D").astype(np.int64))


def quarter_end_day(qid: int) -> int:
    return quarter_start_day(qid + 1) - 1
