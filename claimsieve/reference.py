"""Slow, obviously-correct reference implementation (plain Python loops over claims).

Written independently of engine.py and used as a test oracle: the vectorised engine must
produce exactly the same set of edits on any input."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .quarters import qid_from_days, to_days
from .store import Snapshot
from .tables import KEY_MULT, NCCI_MODIFIERS


def _ptp_dict(table, vocab_arr):
    d = defaultdict(list)
    for k, m, e, x in zip(table.keys.tolist(), table.mod_ind.tolist(), table.eff.tolist(), table.dele.tolist()):
        d[(vocab_arr[k // int(KEY_MULT)], vocab_arr[k % int(KEY_MULT)])].append((e, x, m))
    return d


def _mue_dict(table, vocab_arr):
    return {vocab_arr[c]: (v, m) for c, v, m in zip(table.codes.tolist(), table.value.tolist(), table.mai.tolist())}


def reference_edits(lines: pd.DataFrame, snap: Snapshot, vocab) -> set[tuple]:
    """Returns {(claim_id, line_no, edit_type, rule_id, table_version)} for NCCI PTP + MUE."""
    vocab_arr = vocab.snapshot()
    ptp = {k: (t.version, _ptp_dict(t, vocab_arr)) for k, t in snap.ptp.items()}
    mue = {k: (t.version, _mue_dict(t, vocab_arr)) for k, t in snap.mue.items()}
    df = lines.copy()
    df["day"] = to_days(df["dos"]) if "dos_day" not in df else df["dos_day"]
    df["qid"] = qid_from_days(df["day"].to_numpy())
    result = set()
    for claim_id, cl in df.groupby("claim_id", sort=False):
        rows = cl.to_dict("records")
        if not all(((r["qid"], r["setting"]) in ptp) or ((r["qid"], r["setting"]) in mue) for r in rows):
            continue  # parked
        for r2 in rows:  # r2 = the line that would be denied (column 2)
            key = (int(r2["qid"]), r2["setting"])
            if key in ptp:
                version, edits = ptp[key]
                for r1 in rows:
                    if r1 is r2 or r1["day"] != r2["day"] or r1["hcpcs"] == r2["hcpcs"]:
                        continue
                    for eff, dele, mod in edits.get((r1["hcpcs"], r2["hcpcs"]), []):
                        if not (eff <= r2["day"] <= dele):
                            continue
                        if mod == 9:
                            break
                        mods = set(str(r1["modifiers"] or "").split("|")) | set(str(r2["modifiers"] or "").split("|"))
                        if mod == 1 and mods & NCCI_MODIFIERS:
                            break
                        result.add((claim_id, r2["line_no"], "PTP", f"PTP:{r1['hcpcs']}-{r2['hcpcs']}", version))
                        break
            if key in mue:
                version, limits = mue[key]
                if r2["hcpcs"] in limits:
                    limit, mai = limits[r2["hcpcs"]]
                    if mai == 1:
                        units = r2["units"]
                    else:
                        units = sum(r["units"] for r in rows if r["hcpcs"] == r2["hcpcs"] and r["day"] == r2["day"])
                    if units > limit:
                        result.add((claim_id, r2["line_no"], "MUE", f"MUE:{r2['hcpcs']}", version))
    return result


def edits_to_set(edits: pd.DataFrame, types=("PTP", "MUE")) -> set[tuple]:
    e = edits[edits.edit_type.isin(types)]
    return set(zip(e.claim_id.tolist(), e.line_no.tolist(), e.edit_type.tolist(),
                   e.rule_id.tolist(), e.table_version.tolist()))


def precision_recall(predicted: set, expected: set) -> dict:
    tp = len(predicted & expected)
    p = tp / len(predicted) if predicted else 1.0
    r = tp / len(expected) if expected else 1.0
    return {"true_positives": tp, "false_positives": len(predicted - expected),
            "false_negatives": len(expected - predicted), "precision": round(p, 4), "recall": round(r, 4)}
