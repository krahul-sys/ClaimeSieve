"""Build an expected-edit test set from REAL CMS NCCI rows (data/golden_real/).

Cases are chosen from the downloaded CMS practitioner PTP and MUE files for two quarters
(2026Q4 and 2027Q1), including edits that changed between them. Expected edits are
derived by applying the published NCCI rules to each case's own source rows, with a
small parser and rule check written here on purpose: this file shares no code with
tables.py, engine.py or reference.py, so the engine is not graded by its own logic.

Rules applied (CMS NCCI):
  * PTP: both codes on the same claim and date of service; the edit applies when
    effective date <= DOS <= deletion date (deletion date = last day it applies);
    modifier indicator 9 never applies; indicator 1 is bypassed by an NCCI-associated
    modifier on either line; indicator 0 is never bypassed. The column-2 line is denied.
  * MUE: MAI 1 compares each line's units; MAI 2 and 3 sum the code's units on the claim
    for that date of service. Units above the MUE value deny every such line.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

QUARTERS = {"2026Q4": (dt.date(2026, 10, 1), dt.date(2026, 12, 31)),
            "2027Q1": (dt.date(2027, 1, 1), dt.date(2027, 3, 31))}
BYPASS = {"24", "25", "27", "57", "58", "59", "78", "79", "91", "XE", "XS", "XP", "XU",
          "E1", "E2", "E3", "E4", "FA", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9",
          "LC", "LD", "LM", "RC", "RI", "LT", "RT", "TA", "T1", "T2", "T3", "T4", "T5", "T6",
          "T7", "T8", "T9"}


# ---------------------------------------------------------------- raw file parsing
def _raw_lines(path: Path, first_row: re.Pattern) -> list[str]:
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if first_row.match(l))
    return lines[start:]


def raw_ptp(qdir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(p for p in qdir.iterdir() if p.name.lower().startswith("ptp_practitioner")):
        for line in _raw_lines(f, re.compile(r"^[A-Z0-9]{5}\t[A-Z0-9]{5}\t")):
            c = line.split("\t")
            rows.append((c[0], c[1], c[3], c[4], c[5]))
    return pd.DataFrame(rows, columns=["c1", "c2", "eff", "dele", "mod"])


def raw_mue(qdir: Path) -> pd.DataFrame:
    lines = _raw_lines(qdir / "mue_practitioner.csv", re.compile(r"^[A-Z0-9]{5},\d"))
    rows = [(r[0], int(r[1]), int(r[2].strip()[0])) for r in csv.reader(io.StringIO("\n".join(lines)))]
    return pd.DataFrame(rows, columns=["code", "value", "mai"])


def _d(s: str) -> dt.date | None:
    return None if s.strip() in ("", "*") else dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def _quarter(day: dt.date) -> str:
    return next(q for q, (a, b) in QUARTERS.items() if a <= day <= b)


# ---------------------------------------------------------------- rule check (independent)
def expected_for_claim(lines: list[dict], ptp_idx: dict, mue_idx: dict) -> list[tuple]:
    out = set()
    for b in lines:                       # b = candidate column-2 line
        q = _quarter(b["dos"])
        for a in lines:                   # a = candidate column-1 line
            if a is b or a["dos"] != b["dos"] or a["hcpcs"] == b["hcpcs"]:
                continue
            for eff, dele, mod in ptp_idx[q].get((a["hcpcs"], b["hcpcs"]), []):
                if not (eff <= b["dos"] and (dele is None or b["dos"] <= dele)):
                    continue
                mods = set(a["modifiers"].split("|")) | set(b["modifiers"].split("|"))
                if mod == "9" or (mod == "1" and mods & BYPASS):
                    break
                out.add((b["claim_id"], b["line_no"], "PTP", f"PTP:{a['hcpcs']}-{b['hcpcs']}", f"PTP-P-{q}"))
                break
        lim = mue_idx[q].get(b["hcpcs"])
        if lim:
            value, mai = lim
            units = b["units"] if mai == 1 else sum(
                x["units"] for x in lines if x["hcpcs"] == b["hcpcs"] and x["dos"] == b["dos"])
            if units > value:
                out.add((b["claim_id"], b["line_no"], "MUE", f"MUE:{b['hcpcs']}", f"MUE-P-{q}"))
    return sorted(out)


# ---------------------------------------------------------------- case selection
def build(tables_root, out_dir, per_case: int = 2, code_freq: dict | None = None) -> dict:
    """code_freq: how often each code is billed in a real claim stream; cases prefer common codes."""
    tables_root, out_dir = Path(tables_root), Path(out_dir)
    ptp = {q: raw_ptp(tables_root / q) for q in QUARTERS}
    mue = {q: raw_mue(tables_root / q) for q in QUARTERS}
    mue_idx = {q: {r.code: (r.value, r.mai) for r in df.itertuples(index=False)} for q, df in mue.items()}

    p26, p27 = ptp["2026Q4"], ptp["2027Q1"]
    single26 = p26[~p26.duplicated(["c1", "c2"], keep=False)]
    single27 = p27[~p27.duplicated(["c1", "c2"], keep=False)]
    both = single26.merge(single27, on=["c1", "c2", "eff"], suffixes=("_26", "_27"))
    # no edit in the opposite direction, so each case tests exactly one edit
    rev26 = set(zip(p26.c2, p26.c1)) | set(zip(p27.c2, p27.c1))
    both = both[[(a, b) not in rev26 for a, b in zip(both.c1, both.c2)]]
    all_mue = set(mue["2026Q4"].code) | set(mue["2027Q1"].code)
    # prefer codes whose MUE allows at least 1 unit, so PTP cases carry no incidental MUE edit
    ok_units = {c for q in QUARTERS for c, (v, _) in mue_idx[q].items() if v >= 1}
    clean = both[both.c1.isin(ok_units) & both.c2.isin(ok_units)]

    freq = code_freq or {}

    def pick(df, n=per_case):
        df = df.assign(_score=[-(freq.get(a, 0) + freq.get(b, 0)) for a, b in zip(df.c1, df.c2)])
        return df.sort_values(["_score", "c1", "c2"]).drop(columns="_score").head(n).itertuples(index=False)

    def top_codes(df_index):
        return sorted(df_index, key=lambda c: (-freq.get(c, 0), c))

    stable = clean[(clean.dele_26 == "*") & (clean.dele_27 == "*") & (clean.mod_26 == clean.mod_27)]
    mod1 = stable[stable.mod_26 == "1"]
    mod0 = stable[stable.mod_26 == "0"]
    ended = clean[(clean.dele_26 == "*") & (clean.dele_27 == "20261231") & (clean.mod_26 != "9")]
    flipped = clean[(clean.dele_26 == "*") & (clean.dele_27 == "*") & (clean.mod_26 != clean.mod_27)
                    & clean.mod_26.isin(["0", "1"]) & clean.mod_27.isin(["0", "1"])]
    added = single27[(single27.eff == "20270101") & (single27.dele == "*") & (single27["mod"] != "9")]
    pairs26 = set(zip(p26.c1, p26.c2))
    added = added[added.c1.isin(ok_units) & added.c2.isin(ok_units)
                  & np.array([(a, b) not in pairs26 and (a, b) not in rev26
                            for a, b in zip(added.c1, added.c2)], dtype=bool)]
    nine = clean[(clean.mod_26 == "9") & (clean.mod_27 == "9")]
    old = clean[(clean.dele_26 == clean.dele_27) & (clean.dele_26 != "*") & (clean.dele_26 < "20260101")
                & (clean.mod_26 != "9")]

    cases, cid = [], [900000]

    def claim(note, specs):
        cid[0] += 1
        lines = [{"claim_id": cid[0], "line_no": i + 1, "bene_id": cid[0], "dos": dos, "hcpcs": code,
                  "modifiers": mods, "units": units, "setting": "P", "case_note": note if i == 0 else ""}
                 for i, (code, dos, mods, units) in enumerate(specs)]
        cases.append(lines)

    Q4, Q4_LAST, Q1, Q1B = dt.date(2026, 11, 10), dt.date(2026, 12, 31), dt.date(2027, 1, 4), dt.date(2027, 2, 15)
    for r in pick(mod1):
        src = f"PTP {r.c1}/{r.c2} eff {r.eff} mod 1"
        claim(f"indicator 1, no modifier: fires ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4, "", 1)])
        claim(f"indicator 1, 59 on column-2 line: bypassed ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4, "59", 1)])
        claim(f"indicator 1, XU on column-1 line: bypassed ({src})", [(r.c1, Q1, "XU", 1), (r.c2, Q1, "", 1)])
        claim(f"indicator 1, anatomic LT: bypassed ({src})", [(r.c1, Q1, "", 1), (r.c2, Q1, "LT", 1)])
        claim(f"indicator 1, GA is not NCCI-associated: fires ({src})", [(r.c1, Q1, "", 1), (r.c2, Q1, "GA", 1)])
        claim(f"reversed line order: fires on line 1 ({src})", [(r.c2, Q4, "", 1), (r.c1, Q4, "", 1)])
        claim(f"different dates of service: no edit ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4 + dt.timedelta(1), "", 1)])
    for r in pick(mod0):
        src = f"PTP {r.c1}/{r.c2} eff {r.eff} mod 0"
        claim(f"indicator 0, 59 on column-2 line: still fires ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4, "59", 1)])
        claim(f"indicator 0, XS on column-1 line: still fires ({src})", [(r.c1, Q1, "XS", 1), (r.c2, Q1, "", 1)])
    for r in pick(nine, 1):
        claim(f"indicator 9: never applies (PTP {r.c1}/{r.c2})", [(r.c1, Q4, "", 1), (r.c2, Q4, "", 1)])
    for r in pick(ended):
        src = f"PTP {r.c1}/{r.c2} mod {r.mod_26}; 2027Q1 file sets deletion 20261231"
        claim(f"last day before deletion (2026-12-31): fires with 2026Q4 table ({src})",
              [(r.c1, Q4_LAST, "", 1), (r.c2, Q4_LAST, "", 1)])
        claim(f"after deletion (2027-01-04): no edit ({src})", [(r.c1, Q1, "", 1), (r.c2, Q1, "", 1)])
    for r in pick(added):
        src = f"PTP {r.c1}/{r.c2} new in 2027Q1, eff 20270101, mod {r.mod}"
        claim(f"new edit applies to a 2027Q1 claim ({src})", [(r.c1, Q1, "", 1), (r.c2, Q1, "", 1)])
        claim(f"new edit must not apply to a 2026Q4 claim ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4, "", 1)])
    for r in pick(flipped):
        src = f"PTP {r.c1}/{r.c2}: indicator {r.mod_26} in 2026Q4, {r.mod_27} in 2027Q1"
        claim(f"2026Q4 claim with 59 uses the 2026Q4 indicator ({src})", [(r.c1, Q4, "", 1), (r.c2, Q4, "59", 1)])
        claim(f"2027Q1 claim with 59 uses the 2027Q1 indicator ({src})", [(r.c1, Q1, "", 1), (r.c2, Q1, "59", 1)])
    for r in pick(old, 1):
        claim(f"edit deleted {r.dele_26}: no edit on a 2026Q4 claim (PTP {r.c1}/{r.c2})",
              [(r.c1, Q4, "", 1), (r.c2, Q4, "", 1)])

    m26, m27 = mue["2026Q4"].set_index("code"), mue["2027Q1"].set_index("code")
    same = m26.join(m27, lsuffix="_26", rsuffix="_27", how="inner")
    same = same[(same.value_26 == same.value_27) & (same.mai_26 == same.mai_27)
                & same.value_26.between(1, 4)].sort_index()
    for mai in (1, 2, 3):
        cand = same[same.mai_26 == mai]
        for code in top_codes(cand.index)[:1]:
            r = cand.loc[code]
            v = int(r.value_26)
            src = f"MUE {code} = {v}, MAI {mai}"
            if mai == 1:
                claim(f"MAI 1: {v + 1} units on one line > {v}: fires ({src})", [(code, Q4, "", v + 1)])
                claim(f"MAI 1: {v} units on one line: no edit ({src})", [(code, Q4, "", v)])
                claim(f"MAI 1 is per line: {v} + {v} units on two lines: no edit ({src})",
                      [(code, Q1, "", v), (code, Q1, "", v)])
            else:
                a = (v + 1) // 2
                claim(f"MAI {mai}: {a} + {v + 1 - a} units on the same day > {v}: both lines denied ({src})",
                      [(code, Q4, "", a), (code, Q4, "", v + 1 - a)])
                claim(f"MAI {mai}: the same units on two different days: no edit ({src})",
                      [(code, Q1, "", a), (code, Q1 + dt.timedelta(1), "", v + 1 - a)])
    changed = m26.join(m27, lsuffix="_26", rsuffix="_27", how="inner")
    changed = changed[(changed.value_26 != changed.value_27) & (changed.mai_26 == changed.mai_27)].sort_index()
    for code in top_codes(changed.index)[:per_case]:
        r = changed.loc[code]
        u = int(max(r.value_26, r.value_27))
        src = f"MUE {code}: {int(r.value_26)} in 2026Q4, {int(r.value_27)} in 2027Q1, MAI {int(r.mai_26)}"
        claim(f"MUE value changed between quarters, 2026Q4 claim with {u} units ({src})", [(code, Q4, "", u)])
        claim(f"MUE value changed between quarters, 2027Q1 claim with {u} units ({src})", [(code, Q1B, "", u)])
    no_mue = top_codes(set(p26.c1) - all_mue)[:1]
    for code in no_mue:
        claim(f"code with no MUE: units never checked ({code})", [(code, Q4, "", 25)])

    used = {l["hcpcs"] for lines in cases for l in lines}
    ptp_idx = {q: {} for q in QUARTERS}
    for q, df in ptp.items():
        sub_df = df[df.c1.isin(used) & df.c2.isin(used)]
        for c1, c2, eff, dele, mod in sub_df.itertuples(index=False):
            ptp_idx[q].setdefault((c1, c2), []).append((_d(eff), _d(dele), mod))
    expected = [e for lines in cases for e in expected_for_claim(lines, ptp_idx, mue_idx)]
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = pd.DataFrame([l for lines in cases for l in lines])
    flat["dos"] = flat.dos.astype(str)
    flat.to_csv(out_dir / "claims.csv", index=False)
    pd.DataFrame(expected, columns=["claim_id", "line_no", "edit_type", "rule_id", "table_version"]) \
        .to_csv(out_dir / "expected_edits.csv", index=False)
    return {"claims": len(cases), "lines": len(flat), "expected_edits": len(expected),
            "categories": {"indicator_1": len(list(pick(mod1))), "indicator_0": len(list(pick(mod0))),
                           "ended_20261231": len(list(pick(ended))), "added_20270101": len(list(pick(added))),
                           "indicator_changed": len(list(pick(flipped))), "mue_value_changed": len(changed.head(per_case))}}
