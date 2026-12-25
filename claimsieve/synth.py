"""Synthetic data: NCCI-format quarterly tables and a claim-line stream.

Why synthetic: the CMS NCCI files sit behind a license click-through and DE-SynPUF lacks
modifiers and units, so (a) tables are generated in the exact CMS file layout and loaded by
the same parser that reads the real files, and (b) claim lines follow the DE-SynPUF carrier
layout after flattening, with synthetic modifiers/units added. Everything is seeded and
re-runnable. See DATA.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .quarters import parse_qlabel, quarter_end_day, quarter_start_day
from .tables import write_mue, write_ptp

MOD_CHOICES = ["", "59", "XU", "XS", "25", "LT", "RT", "XS|LT", "GA", "76", "91", "26"]
MOD_PROBS = [0.82, 0.04, 0.02, 0.01, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005]


def code_universe(n_numeric=5000, n_hcpcs=1000, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nums = rng.choice(np.arange(10000, 99999), n_numeric, replace=False).astype(str)
    letters = np.array(list("ABCEGJKLQ"))
    hc = np.char.add(rng.choice(letters, n_hcpcs * 2), rng.integers(1000, 9999, n_hcpcs * 2).astype(str))
    hc = pd.unique(hc)[:n_hcpcs]
    return np.concatenate([nums, hc]).astype(object)


def _ymd(day: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(day, dtype="datetime64[D]")).dt.strftime("%Y%m%d").to_numpy()


def generate_tables(out_root, quarters=("2025Q1", "2025Q2", "2025Q3", "2025Q4"),
                    ptp_rows={"P": 1_000_000, "O": 300_000}, seed=11) -> dict:
    """Write data/tables/<Q>/ptp_*.txt, mue_*.csv with realistic quarter-to-quarter churn:
    each quarter ~2% of edits deleted, ~3% added, ~1% switch modifier indicator, ~2% MUE changes."""
    rng = np.random.default_rng(seed)
    codes = code_universe()
    nc = len(codes)
    out_root = Path(out_root)
    summary = {}
    for setting, nrows in ptp_rows.items():
        c1 = rng.integers(0, nc, int(nrows * 1.1))
        c2 = rng.integers(0, nc, int(nrows * 1.1))
        key = np.unique(c1.astype(np.int64) * nc + c2)
        key = key[(key // nc) != (key % nc)][:nrows]
        rng.shuffle(key)
        cur = pd.DataFrame({"c1": key // nc, "c2": key % nc,
                            "eff": rng.integers(9496, 20089, len(key)),  # 1996-01-01 .. 2024-12-31
                            "dele": np.full(len(key), -1),
                            "mod": rng.choice([0, 1, 9], len(key), p=[0.12, 0.86, 0.02])})
        mue_codes = rng.choice(nc, int(nc * 0.7), replace=False)
        mue = pd.DataFrame({"c": mue_codes, "v": rng.choice([1, 1, 1, 2, 2, 3, 4, 6, 10, 20], len(mue_codes)),
                            "m": rng.choice([1, 2, 3], len(mue_codes), p=[0.3, 0.45, 0.25])})
        for qi, q in enumerate(quarters):
            qid = parse_qlabel(q)
            qs = quarter_start_day(qid)
            if qi > 0:
                active = np.flatnonzero(cur.dele.to_numpy() < 0)
                # deletions effective on a random day inside the quarter
                gone = rng.choice(active, int(len(active) * 0.02), replace=False)
                cur.loc[gone, "dele"] = rng.integers(qs, quarter_end_day(qid), len(gone))
                # modifier-indicator flips: close old row, open new row at quarter start
                flip = rng.choice(np.setdiff1d(active, gone), int(len(active) * 0.01), replace=False)
                newrows = cur.loc[flip].copy()
                cur.loc[flip, "dele"] = qs - 1          # deletion date = last day the old row applies
                newrows["eff"] = qs
                newrows["mod"] = 1 - newrows["mod"].clip(0, 1)
                # brand-new edits
                k = int(len(active) * 0.03)
                add = pd.DataFrame({"c1": rng.integers(0, nc, k), "c2": rng.integers(0, nc, k),
                                    "eff": rng.integers(qs, quarter_end_day(qid), k), "dele": -1,
                                    "mod": rng.choice([0, 1], k, p=[0.15, 0.85])})
                add = add[add.c1 != add.c2]
                cur = pd.concat([cur, newrows, add], ignore_index=True)
                ch = rng.choice(len(mue), int(len(mue) * 0.02), replace=False)
                mue.loc[ch, "v"] = mue.loc[ch, "v"] + rng.choice([-1, 1, 2], len(ch))
                mue["v"] = mue["v"].clip(lower=1)
            qdir = out_root / q
            qdir.mkdir(parents=True, exist_ok=True)
            name = "practitioner" if setting == "P" else "outpatient"
            dele = np.where(cur.dele.to_numpy() < 0, "*", "")
            has = cur.dele.to_numpy() >= 0
            dele = dele.astype(object)
            dele[has] = _ymd(cur.dele.to_numpy()[has])
            write_ptp(qdir / f"ptp_{name}.txt", codes[cur.c1.to_numpy()], codes[cur.c2.to_numpy()],
                      _ymd(cur.eff.to_numpy()), dele, cur["mod"].to_numpy())
            write_mue(qdir / f"mue_{name}.csv", codes[mue.c.to_numpy()], mue.v.to_numpy(), mue.m.to_numpy())
            summary[f"{q}/{setting}"] = {"ptp_rows": len(cur), "mue_rows": len(mue)}
    return summary


def generate_claims(n_lines: int, quarters=("2025Q1", "2025Q2", "2025Q3", "2025Q4"), seed=5,
                    pair_pool: tuple[np.ndarray, np.ndarray] | None = None, pair_rate=0.25) -> pd.DataFrame:
    """Claim lines in the flattened DE-SynPUF carrier layout plus synthetic modifiers/units.

    pair_pool: optional (col1_codes, col2_codes) of real table pairs; `pair_rate` of claims get one
    injected so edits actually fire at a realistic-but-visible rate."""
    rng = np.random.default_rng(seed)
    codes = code_universe()
    weights = 1.0 / np.arange(1, len(codes) + 1) ** 0.6   # Zipf-ish: common codes dominate
    weights /= weights.sum()
    n_claims = int(n_lines / 3.5) + 10
    size = np.clip(1 + rng.poisson(2.5, n_claims), 1, 13)
    size = size[np.cumsum(size) <= n_lines]
    if size.sum() < n_lines:
        size = np.r_[size, n_lines - size.sum()]
    nc = len(size)
    claim_id = np.arange(1, nc + 1, dtype=np.int64) + 1_000_000_000
    qids = np.array([parse_qlabel(q) for q in quarters])
    q_of_claim = rng.choice(qids, nc)
    start = np.array([quarter_start_day(q) for q in q_of_claim])
    span = np.array([quarter_end_day(q) for q in q_of_claim]) - start
    claim_day = start + (rng.random(nc) * span).astype(np.int64)
    rep = np.repeat(np.arange(nc), size)
    line_no = (np.arange(len(rep)) - np.repeat(np.cumsum(size) - size, size) + 1).astype(np.int16)
    day = claim_day[rep] + (rng.random(len(rep)) < 0.08)          # 8% of lines spill to next day
    hcpcs = rng.choice(codes, len(rep), p=weights)
    if pair_pool is not None and len(pair_pool[0]):
        inj = np.flatnonzero((rng.random(nc) < pair_rate) & (size >= 2))
        first = np.cumsum(size)[inj] - size[inj]
        pick = rng.integers(0, len(pair_pool[0]), len(inj))
        hcpcs[first] = pair_pool[0][pick]
        hcpcs[first + 1] = pair_pool[1][pick]
        day[first + 1] = day[first]
    units = np.where(rng.random(len(rep)) < 0.85, 1, rng.choice([2, 3, 4, 5, 8, 12], len(rep)))
    return pd.DataFrame({
        "claim_id": claim_id[rep],
        "line_no": line_no,
        "bene_id": (rng.integers(1, 200_000, nc)[rep]).astype(np.int64),
        "dos": np.asarray(day, dtype="datetime64[D]"),
        "hcpcs": hcpcs,
        "modifiers": rng.choice(MOD_CHOICES, len(rep), p=MOD_PROBS),
        "units": units.astype(np.int64),
        "setting": np.where(rng.random(nc) < 0.8, "P", "O")[rep],
        "allowed_amt": np.round(rng.lognormal(4.2, 0.9, len(rep)), 2),
        "synthetic_fields": "modifiers,units,setting",
    })


def load_synpuf_carrier(path, year_shift: int = 17, seed: int = 3, date_from: str | None = None,
                        date_to: str | None = None, max_lines: int | None = None,
                        chunksize: int = 200_000) -> pd.DataFrame:
    """Flatten a DE-SynPUF Carrier Claims file (HCPCS_CD_1..13 per claim) to claim lines.

    `path` may be the CSV or the CMS zip that contains it. The file is streamed in chunks.
    date_from / date_to (YYYY-MM-DD, inclusive) filter on the *original* 2008-2010 claim date,
    before shifting. DE-SynPUF dates are shifted by `year_shift` years (default +17, so
    2009Q4 -> 2026Q4) to land in quarters whose NCCI tables are loaded; quarter-of-year is
    preserved. Each line takes its claim's CLM_FROM_DT as date of service. Modifiers, units
    and setting are absent from SynPUF and are synthesised (seeded) and labelled."""
    rng = np.random.default_rng(seed)
    hc_cols = [f"HCPCS_CD_{i}" for i in range(1, 14)]
    amt_cols = [f"LINE_NCH_PMT_AMT_{i}" for i in range(1, 14)]
    head = pd.read_csv(path, nrows=0).columns
    use = ["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT"] + [c for c in hc_cols + amt_cols if c in head]
    lo = int(date_from.replace("-", "")) if date_from else None
    hi = int(date_to.replace("-", "")) if date_to else None
    pieces, n_lines = [], 0
    for raw in pd.read_csv(path, usecols=use, dtype=str, chunksize=chunksize):
        d = pd.to_numeric(raw.CLM_FROM_DT, errors="coerce")
        keep = d.notna()
        if lo is not None:
            keep &= d >= lo
        if hi is not None:
            keep &= d <= hi
        raw = raw[keep.to_numpy()]
        if raw.empty:
            continue
        long = raw.melt(id_vars=["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT"],
                        value_vars=[c for c in hc_cols if c in raw], var_name="slot", value_name="hcpcs")
        long = long.dropna(subset=["hcpcs"])
        long = long[long.hcpcs.str.strip() != ""]
        long["line_no"] = long.slot.str.extract(r"(\d+)$")[0].astype(np.int16)
        amt = raw.melt(id_vars=["CLM_ID"], value_vars=[c for c in amt_cols if c in raw],
                       var_name="slot", value_name="amt")
        amt["line_no"] = amt.slot.str.extract(r"(\d+)$")[0].astype(np.int16)
        long = long.merge(amt[["CLM_ID", "line_no", "amt"]], on=["CLM_ID", "line_no"], how="left")
        pieces.append(long.drop(columns="slot"))
        n_lines += len(long)
        if max_lines and n_lines >= max_lines:
            break
    if not pieces:
        raise ValueError("no DE-SynPUF carrier lines in the requested date window")
    long = pd.concat(pieces, ignore_index=True)
    long = long.sort_values(["CLM_ID", "line_no"], kind="stable")
    if max_lines and len(long) > max_lines:
        # cut on a claim boundary so no claim is split
        cut_claim = long.CLM_ID.iloc[max_lines - 1]
        long = long[(long.CLM_ID.to_numpy() < cut_claim) | (long.CLM_ID.to_numpy() == cut_claim)]
    dos = pd.to_datetime(long.CLM_FROM_DT, format="%Y%m%d") + pd.DateOffset(years=year_shift)
    n = len(long)
    return pd.DataFrame({
        "claim_id": pd.to_numeric(long.CLM_ID).astype(np.int64).to_numpy(),
        "line_no": long.line_no.to_numpy(),
        "bene_id": pd.factorize(long.DESYNPUF_ID)[0].astype(np.int64),
        "dos": dos.values.astype("datetime64[D]"),
        "hcpcs": long.hcpcs.str.strip().str.upper().to_numpy(),
        "modifiers": rng.choice(MOD_CHOICES, n, p=MOD_PROBS),
        "units": np.where(rng.random(n) < 0.85, 1, rng.choice([2, 3, 4], n)).astype(np.int64),
        "setting": "P",
        "allowed_amt": pd.to_numeric(long.amt, errors="coerce").fillna(0).to_numpy(),
        "synthetic_fields": "modifiers,units,setting,dos_shift+%dy" % year_shift,
    }).reset_index(drop=True)
