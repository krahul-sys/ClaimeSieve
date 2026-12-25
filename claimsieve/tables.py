"""NCCI table structures and loaders.

Loaders read the CMS quarterly file layouts directly:
  * PTP (.txt tab-delimited or .csv): Column 1 | Column 2 | *prior to 1996 | Effective Date |
    Deletion Date | Modifier Indicator (0/1/9) | PTP Edit Rationale
  * MUE (.csv): HCPCS/CPT Code | MUE Value | MUE Adjudication Indicator ("2 Date of Service Edit: Policy") | Rationale
CMS files open with several copyright/header lines; we skip everything before the first row
that looks like data, so the same loader works on real CMS files and on our synthetic ones.
Only code numbers are stored - no AMA CPT descriptors are read or kept.
"""
from __future__ import annotations

import csv
import io
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .quarters import NO_DELETION, date_str_to_day

KEY_BITS = 21
KEY_MULT = np.int64(1 << KEY_BITS)  # supports 2M distinct codes

# NCCI-associated modifiers that may bypass a PTP edit whose modifier indicator is 1
NCCI_MODIFIERS = frozenset(
    ["24", "25", "27", "57", "58", "59", "78", "79", "91", "XE", "XS", "XP", "XU",
     "E1", "E2", "E3", "E4", "FA", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9",
     "LC", "LD", "LM", "RC", "RI", "LT", "RT", "TA", "T1", "T2", "T3", "T4", "T5", "T6",
     "T7", "T8", "T9"]
)

_CODE = r"[A-Za-z0-9]{5}"
_PTP_DATA = re.compile(rf"^\s*\"?{_CODE}\"?\s*[\t,]\s*\"?{_CODE}\"?\s*[\t,]")
_MUE_DATA = re.compile(rf"^\s*\"?{_CODE}\"?\s*,\s*\"?\d+")


class CodeVocab:
    """Append-only HCPCS/CPT code -> int mapping shared by all table versions.

    Append-only means integer keys of already-loaded versions never change, so a hot reload
    can add codes without invalidating tables that claims are being checked against."""

    def __init__(self):
        self._lock = threading.Lock()
        self._index: dict[str, int] = {}
        self._codes: list[str] = []

    def add_many(self, codes) -> np.ndarray:
        uniq = pd.unique(pd.Series(codes, dtype=object))
        with self._lock:
            for c in uniq:
                if c not in self._index:
                    self._index[c] = len(self._codes)
                    self._codes.append(c)
            idx = self._index
            return np.fromiter((idx[c] for c in codes), dtype=np.int64, count=len(codes)) \
                if len(codes) < 50_000 else pd.Series(codes).map(idx).to_numpy(np.int64)

    def encode(self, codes: pd.Series) -> np.ndarray:
        """Vectorised lookup; unknown codes -> -1 (they cannot match any edit)."""
        return pd.Index(self.snapshot()).get_indexer(pd.Series(codes, dtype=object)).astype(np.int64)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._codes)

    def decode(self, ids: np.ndarray) -> np.ndarray:
        arr = np.asarray(self.snapshot(), dtype=object)
        return arr[ids]

    def __len__(self):
        return len(self._codes)


@dataclass(frozen=True)
class PTPTable:
    version: str        # e.g. PTP-P-2025Q1
    setting: str        # P = practitioner, O = hospital outpatient
    keys: np.ndarray    # int64 sorted: col1_id * KEY_MULT + col2_id
    mod_ind: np.ndarray  # int8: 0 not allowed, 1 allowed, 9 not applicable
    eff: np.ndarray     # int32 day numbers
    dele: np.ndarray    # int32 day numbers (NO_DELETION if open)
    max_dup: int        # longest run of identical keys (same pair, several date spans)

    def __len__(self):
        return len(self.keys)


@dataclass(frozen=True)
class MUETable:
    version: str
    setting: str
    codes: np.ndarray   # int64 sorted, unique
    value: np.ndarray   # int32 max units
    mai: np.ndarray     # int8 adjudication indicator: 1 line, 2 DOS policy, 3 DOS clinical

    def __len__(self):
        return len(self.codes)


def build_ptp(version, setting, vocab: CodeVocab, col1, col2, eff, dele, mod) -> PTPTable:
    c1 = vocab.add_many(list(col1))
    c2 = vocab.add_many(list(col2))
    keys = c1 * KEY_MULT + c2
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    max_dup = 1
    if len(keys):
        _, counts = np.unique(keys, return_counts=True)
        max_dup = int(counts.max())
    return PTPTable(version, setting, keys,
                    np.asarray(mod, dtype=np.int8)[order],
                    np.asarray(eff, dtype=np.int32)[order],
                    np.asarray(dele, dtype=np.int32)[order], max_dup)


def build_mue(version, setting, vocab: CodeVocab, codes, values, mai) -> MUETable:
    ids = vocab.add_many(list(codes))
    df = pd.DataFrame({"c": ids, "v": np.asarray(values, np.int32), "m": np.asarray(mai, np.int8)})
    df = df.drop_duplicates("c", keep="last").sort_values("c")
    return MUETable(version, setting, df.c.to_numpy(np.int64), df.v.to_numpy(np.int32), df.m.to_numpy(np.int8))


def _data_block(path: Path, pattern: re.Pattern, max_scan: int = 200) -> tuple[str, str]:
    """Return the file's text from its first data row on, and the delimiter.

    Header lines are skipped by *physical* line, not by parsed CSV row: real CMS MUE files
    open with a quoted copyright block that spans several lines, so a row-based skip
    (pandas skiprows) miscounts and silently drops the first data rows."""
    text = Path(path).read_text(encoding="latin-1")
    pos = 0
    for _ in range(max_scan + 1):
        end = text.find("\n", pos)
        line = text[pos:end if end >= 0 else len(text)]
        if pattern.match(line):
            return text[pos:], ("\t" if "\t" in line else ",")
        if end < 0:
            break
        pos = end + 1
    raise ValueError(f"{path}: no data rows found in first {max_scan} lines")


def _days_vec(series: pd.Series) -> np.ndarray:
    s = series.fillna("").astype(str).str.strip().str.replace("-", "", regex=False)
    out = np.full(len(s), NO_DELETION, dtype=np.int32)
    ok = s.str.fullmatch(r"\d{8}")
    if ok.any():
        d = pd.to_datetime(s[ok], format="%Y%m%d").values.astype("datetime64[D]").astype(np.int64)
        out[ok.to_numpy()] = d
    return out


def _read_ptp_part(path) -> pd.DataFrame:
    block, sep = _data_block(Path(path), _PTP_DATA)
    df = pd.read_csv(io.StringIO(block), sep=sep, header=None, dtype=str,
                     usecols=range(6), quoting=csv.QUOTE_MINIMAL)
    df.columns = ["col1", "col2", "prior1996", "eff", "dele", "mod"]
    return df


def read_cms_ptp(paths, version: str, setting: str, vocab: CodeVocab) -> PTPTable:
    """Read one PTP file or the several part files (f1..f4) CMS splits a quarter into."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    df = pd.concat([_read_ptp_part(p) for p in paths], ignore_index=True)
    df = df.dropna(subset=["col1", "col2"])
    df["col1"] = df.col1.str.strip().str.upper()
    df["col2"] = df.col2.str.strip().str.upper()
    eff = _days_vec(df.eff)
    eff[eff == NO_DELETION] = 0  # missing effective date -> treat as always effective
    mod = pd.to_numeric(df["mod"].str.strip().str[:1], errors="coerce").fillna(0).astype(np.int8)
    return build_ptp(version, setting, vocab, df.col1, df.col2, eff, _days_vec(df.dele), mod)


def read_cms_mue(path, version: str, setting: str, vocab: CodeVocab) -> MUETable:
    block, sep = _data_block(Path(path), _MUE_DATA)
    df = pd.read_csv(io.StringIO(block), sep=sep, header=None, dtype=str, usecols=range(3))
    df.columns = ["code", "value", "mai"]
    df = df.dropna(subset=["code", "value"])
    mai = pd.to_numeric(df.mai.fillna("1").str.strip().str[:1], errors="coerce").fillna(1)
    return build_mue(version, setting, vocab, df.code.str.strip().str.upper(),
                     pd.to_numeric(df.value, errors="coerce").fillna(0), mai)


# ----- writers (synthetic tables are written in the CMS layout so they go through the same loader)
PTP_HEADER = ("SYNTHETIC NCCI-format PTP table generated for testing - NOT CMS data\n"
              "Column 1\tColumn 2\t*=in existence prior to 1996\tEffective Date\tDeletion Date *=no data"
              "\tModifier 0=not allowed 1=allowed 9=not applicable\tPTP Edit Rationale\n")
MUE_HEADER = ("SYNTHETIC NCCI-format MUE table generated for testing - NOT CMS data\n"
              "HCPCS/CPT Code,MUE Values,MUE Adjudication Indicator,MUE Rationale\n")
MAI_TEXT = {1: "1 Line Edit", 2: "2 Date of Service Edit: Policy", 3: "3 Date of Service Edit: Clinical"}


def write_ptp(path, col1, col2, eff_yyyymmdd, del_yyyymmdd, mod):
    df = pd.DataFrame({"a": col1, "b": col2, "p": "", "e": eff_yyyymmdd, "d": del_yyyymmdd,
                       "m": mod, "r": "Synthetic"})
    buf = io.StringIO()
    df.to_csv(buf, sep="\t", header=False, index=False)
    Path(path).write_text(PTP_HEADER + buf.getvalue())


def write_mue(path, codes, values, mai):
    df = pd.DataFrame({"c": codes, "v": values, "m": [MAI_TEXT[int(x)] for x in mai], "r": "Synthetic"})
    buf = io.StringIO()
    df.to_csv(buf, header=False, index=False)
    Path(path).write_text(MUE_HEADER + buf.getvalue())


FILE_NAMES = {
    ("PTP", "P"): "ptp_practitioner", ("PTP", "O"): "ptp_outpatient",
    ("MUE", "P"): "mue_practitioner", ("MUE", "O"): "mue_outpatient",
}


def load_quarter_dir(qdir, vocab: CodeVocab) -> tuple[dict, dict]:
    """Load data/tables/<2025Q1>/{ptp_practitioner*.txt, ptp_outpatient*.txt, mue_*.csv}.

    A PTP table may be one file or CMS's part files (ptp_practitioner_f1.txt .. _f4.txt)."""
    qdir = Path(qdir)
    q = qdir.name.upper()
    ptp, mue = {}, {}
    for (kind, setting), stem in FILE_NAMES.items():
        hits = sorted(p for p in qdir.iterdir() if p.is_file() and p.name.lower().startswith(stem)
                      and p.suffix.lower() in (".txt", ".csv"))
        if not hits:
            continue
        version = f"{kind}-{setting}-{q}"
        if kind == "PTP":
            ptp[setting] = read_cms_ptp(hits, version, setting, vocab)
        else:
            mue[setting] = read_cms_mue(hits[0], version, setting, vocab)
    if not ptp and not mue:
        raise FileNotFoundError(f"no NCCI table files in {qdir}")
    return ptp, mue
