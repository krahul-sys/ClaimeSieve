"""Vectorised NCCI edit engine (PTP + MUE + custom rules), time-aware per claim line.

Pipeline per batch (all numpy, no per-line Python):
  1. encode HCPCS -> int ids, DOS -> day numbers -> quarter id, modifiers -> "has NCCI modifier"
  2. sort by (claim, DOS); generate every ordered same-claim same-DOS line pair with shifted
     array comparisons (no self-join)
  3. route each pair/line to the table version of its own DOS quarter + setting
  4. PTP: binary search packed (col1,col2) keys, check effective <= DOS <= deletion date, apply
     modifier-indicator bypass; MUE: binary search code, apply MAI 1 (per line) or
     MAI 2/3 (units summed per claim+DOS+code)
  5. claims whose quarter is not loaded are *parked* (returned, never dropped)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .quarters import qid_from_days, to_days
from .store import Snapshot, TableStore
from .tables import KEY_MULT, NCCI_MODIFIERS, MUETable, PTPTable

SETTINGS = ("P", "O")
EDIT_COLS = ["claim_id", "line_no", "hcpcs", "edit_type", "rule_id", "table_version",
             "partner_line", "detail"]
MAI_NAME = {1: "MAI 1 line edit", 2: "MAI 2 date-of-service policy edit",
            3: "MAI 3 date-of-service clinical edit"}


@dataclass
class CustomRules:
    """Compiled user-authored rules (see rules.py). Apply to every quarter and setting,
    limited by each rule's own effective / end dates."""
    version: str
    ptp: PTPTable | None = None
    ptp_rule_ids: np.ndarray | None = None      # aligned with ptp rows
    ptp_bypass: list = field(default_factory=list)  # frozenset of modifiers per ptp row
    mue: MUETable | None = None
    mue_rule_ids: np.ndarray | None = None      # aligned with mue rows
    mue_eff: np.ndarray | None = None           # int32 day numbers aligned with mue rows
    mue_end: np.ndarray | None = None


@dataclass
class EngineResult:
    edits: pd.DataFrame
    parked: pd.DataFrame
    stats: dict


def _split_mods(s: str) -> frozenset:
    if not s:
        return frozenset()
    return frozenset(x.strip().upper() for x in s.replace(",", "|").split("|") if x.strip())


def _ptp_match(table: PTPTable, keys: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Row index of the edit active on `days` for each packed key, -1 if none."""
    res = np.full(len(keys), -1, dtype=np.int64)
    if len(table.keys) == 0 or len(keys) == 0:
        return res
    pos = np.searchsorted(table.keys, keys)
    n = len(table.keys)
    for j in range(table.max_dup):
        p = pos + j
        inb = p < n
        pc = np.where(inb, p, 0)
        ok = inb & (res < 0) & (table.keys[pc] == keys) & (table.eff[pc] <= days) & (days <= table.dele[pc])
        res[ok] = pc[ok]
    return res


def _mue_lookup(table: MUETable, codes: np.ndarray):
    pos = np.searchsorted(table.codes, codes)
    pc = np.minimum(pos, max(len(table.codes) - 1, 0))
    found = (pos < len(table.codes)) & (len(table.codes) > 0)
    if len(table.codes):
        found &= table.codes[pc] == codes
    return found, pc


class Engine:
    def __init__(self, store: TableStore, custom: CustomRules | None = None, explain: bool = True):
        self.store = store
        self.custom = custom
        self.explain = explain

    # ------------------------------------------------------------------ public
    def process(self, lines: pd.DataFrame, snap: Snapshot | None = None) -> EngineResult:
        snap = snap or self.store.snapshot()
        P = self._prepare(lines)
        n = P["n"]
        out = {k: [] for k in ("idx", "etype", "partner", "rule", "ver", "detail")}
        if n == 0:
            return EngineResult(pd.DataFrame(columns=EDIT_COLS), lines.iloc[0:0], {"lines": 0})

        # ---- quarter routing / parking
        grp = P["qid"].astype(np.int64) * 2 + P["setting"]
        line_ok = np.zeros(n, dtype=bool)
        for g in np.unique(grp):
            if snap.has(int(g // 2), SETTINGS[int(g % 2)]):
                line_ok[grp == g] = True
        starts = np.r_[0, np.flatnonzero(np.diff(P["claim"])) + 1]
        claim_ok = np.logical_and.reduceat(line_ok, starts)
        ok = np.repeat(claim_ok, np.diff(np.r_[starts, n]))

        # ---- same-claim, same-DOS ordered pairs (A = column 1 candidate, B = column 2 candidate)
        A, B = self._pairs(P["claim"], P["days"])
        keep = ok[B] & (P["code"][A] >= 0) & (P["code"][B] >= 0) & (P["code"][A] != P["code"][B])
        A, B = A[keep], B[keep]

        self._run_ptp(P, snap, A, B, grp, out)
        self._run_mue(P, snap, grp, ok, out)
        if self.custom is not None:
            self._run_custom(P, A, B, ok, out)

        edits = self._assemble(P, out)
        parked = lines.iloc[P["order"][~ok]] if (~ok).any() else lines.iloc[0:0]
        stats = {"lines": int(n), "processed_lines": int(ok.sum()), "parked_lines": int((~ok).sum()),
                 "pairs_checked": int(len(A)), "edits": int(len(edits)),
                 "snapshot_generation": snap.generation}
        return EngineResult(edits, parked, stats)

    # ------------------------------------------------------------------ prep
    def _prepare(self, lines: pd.DataFrame) -> dict:
        claim = lines["claim_id"].to_numpy(np.int64)
        days = lines["dos_day"].to_numpy(np.int32) if "dos_day" in lines else to_days(lines["dos"])
        order = np.lexsort((days, claim))
        claim, days = claim[order], days[order]
        code = self.store.vocab.encode(lines["hcpcs"])[order]
        mods = lines["modifiers"].fillna("").astype(str) if "modifiers" in lines else pd.Series([""] * len(lines))
        mcat = pd.Categorical(mods)
        cat_sets = [_split_mods(c) for c in mcat.categories]
        cat_ncci = np.array([bool(s & NCCI_MODIFIERS) for s in cat_sets] + [False], dtype=bool)
        modcat = mcat.codes.astype(np.int64)[order]
        setting = (lines["setting"].astype(str).str.upper().to_numpy() == "O").astype(np.int64)[order] \
            if "setting" in lines else np.zeros(len(lines), np.int64)
        units = lines["units"].to_numpy(np.int64)[order] if "units" in lines else np.ones(len(lines), np.int64)
        return {"n": len(lines), "order": order, "claim": claim, "days": days, "qid": qid_from_days(days),
                "code": code, "modcat": modcat, "cat_sets": cat_sets, "has_ncci": cat_ncci[modcat],
                "setting": setting, "units": units,
                "line_no": lines["line_no"].to_numpy(np.int64)[order],
                "hcpcs": lines["hcpcs"].to_numpy(dtype=object)[order],
                "claim_id": claim}

    @staticmethod
    def _pairs(claim: np.ndarray, days: np.ndarray):
        As, Bs = [], []
        n = len(claim)
        k = 1
        while k < n:
            same = (claim[:-k] == claim[k:]) & (days[:-k] == days[k:])
            if not same.any():
                break  # sorted by (claim, DOS): no match at k => none at k+1
            i = np.flatnonzero(same)
            j = i + k
            As += [i, j]
            Bs += [j, i]
            k += 1
        if not As:
            e = np.empty(0, np.int64)
            return e, e
        return np.concatenate(As), np.concatenate(Bs)

    # ------------------------------------------------------------------ PTP
    def _run_ptp(self, P, snap, A, B, grp, out):
        pgrp = grp[B]
        for g in np.unique(pgrp):
            table = snap.ptp.get((int(g // 2), SETTINGS[int(g % 2)]))
            if table is None:
                continue
            m = np.flatnonzero(pgrp == g)
            a, b = A[m], B[m]
            keys = P["code"][a] * KEY_MULT + P["code"][b]
            row = _ptp_match(table, keys, P["days"][b])
            hit = row >= 0
            a, b, row = a[hit], b[hit], row[hit]
            mod = table.mod_ind[row]
            has_mod = P["has_ncci"][a] | P["has_ncci"][b]
            fire = (mod != 9) & ~((mod == 1) & has_mod)
            a, b, mod, hm = a[fire], b[fire], mod[fire], has_mod[fire]
            if not len(b):
                continue
            out["idx"].append(b)
            out["etype"].append(np.full(len(b), "PTP", dtype=object))
            out["partner"].append(a)
            c1, c2 = P["hcpcs"][a], P["hcpcs"][b]
            out["rule"].append(("PTP:" + pd.Series(c1, dtype=object) + "-" + pd.Series(c2, dtype=object)).to_numpy())
            out["ver"].append(np.full(len(b), table.version, dtype=object))
            if self.explain:
                why = np.where(mod == 0,
                               np.where(hm, "; modifier indicator 0: NCCI modifier present but bypass not allowed",
                                        "; modifier indicator 0: no bypass allowed"),
                               "; modifier indicator 1: no NCCI-associated modifier on either line")
                det = ("column-2 code " + pd.Series(c2, dtype=object) + " is bundled into column-1 code "
                       + pd.Series(c1, dtype=object) + " (line " + pd.Series(P["line_no"][a]).astype(str)
                       + ") on the same date of service" + pd.Series(why, dtype=object))
                out["detail"].append(det.to_numpy())
            else:
                out["detail"].append(np.full(len(b), "", dtype=object))

    # ------------------------------------------------------------------ MUE
    def _run_mue(self, P, snap, grp, ok, out):
        n = P["n"]
        val = np.full(n, -1, np.int64)
        mai = np.zeros(n, np.int8)
        ver = np.full(n, "", dtype=object)
        for g in np.unique(grp):
            table = snap.mue.get((int(g // 2), SETTINGS[int(g % 2)]))
            if table is None:
                continue
            m = np.flatnonzero((grp == g) & ok)
            found, pc = _mue_lookup(table, P["code"][m])
            mf = m[found]
            val[mf] = table.value[pc[found]]
            mai[mf] = table.mai[pc[found]]
            ver[mf] = table.version
        self._emit_mue(P, val, mai, ver, None, "MUE", out)

    def _emit_mue(self, P, val, mai, ver, rule_ids, etype, out):
        units = P["units"]
        fire_line = (mai == 1) & (units > val)
        total = units.copy()
        dmask = (mai == 2) | (mai == 3)
        if dmask.any():
            idx = np.flatnonzero(dmask)
            df = pd.DataFrame({"c": P["claim"][idx], "d": P["days"][idx], "k": P["code"][idx], "u": units[idx]})
            total[idx] = df.groupby(["c", "d", "k"], sort=False)["u"].transform("sum").to_numpy()
        fire_day = dmask & (total > val)
        fire = np.flatnonzero(fire_line | fire_day)
        if not len(fire):
            return
        out["idx"].append(fire)
        out["etype"].append(np.full(len(fire), etype, dtype=object))
        out["partner"].append(np.full(len(fire), -1, dtype=np.int64))
        codes = pd.Series(P["hcpcs"][fire], dtype=object)
        if rule_ids is None:
            out["rule"].append(("MUE:" + codes).to_numpy())
        else:
            out["rule"].append(rule_ids[fire])
        out["ver"].append(ver[fire])
        if self.explain:
            f_mai = mai[fire]
            u = np.where(f_mai == 1, units[fire], total[fire])
            scope = np.where(f_mai == 1, " units on this line", " units on this claim for this code and date of service")
            det = (pd.Series(u).astype(str) + pd.Series(scope, dtype=object) + " exceed the limit of "
                   + pd.Series(val[fire]).astype(str) + " (" + pd.Series(f_mai).map(MAI_NAME) + ")")
            out["detail"].append(det.to_numpy())
        else:
            out["detail"].append(np.full(len(fire), "", dtype=object))

    # ------------------------------------------------------------------ custom rules
    def _run_custom(self, P, A, B, ok, out):
        cr = self.custom
        if cr.ptp is not None and len(cr.ptp) and len(A):
            keys = P["code"][A] * KEY_MULT + P["code"][B]
            row = _ptp_match(cr.ptp, keys, P["days"][B])
            hit = np.flatnonzero(row >= 0)
            if len(hit):
                a, b, r = A[hit], B[hit], row[hit]
                bypass = np.zeros(len(hit), dtype=bool)
                for ur in np.unique(r):
                    mods = cr.ptp_bypass[ur]
                    if not mods:
                        continue
                    cat_ok = np.array([bool(s & mods) for s in P["cat_sets"]] + [False])
                    sel = r == ur
                    bypass[sel] = cat_ok[P["modcat"][a[sel]]] | cat_ok[P["modcat"][b[sel]]]
                a, b, r = a[~bypass], b[~bypass], r[~bypass]
                if len(b):
                    out["idx"].append(b)
                    out["etype"].append(np.full(len(b), "CUSTOM_PTP", dtype=object))
                    out["partner"].append(a)
                    out["rule"].append(cr.ptp_rule_ids[r])
                    out["ver"].append(np.full(len(b), cr.version, dtype=object))
                    det = ("custom rule: " + pd.Series(P["hcpcs"][b], dtype=object) + " not payable with "
                           + pd.Series(P["hcpcs"][a], dtype=object) + " (line "
                           + pd.Series(P["line_no"][a]).astype(str) + ") on the same date of service")
                    out["detail"].append(det.to_numpy())
        if cr.mue is not None and len(cr.mue):
            n = P["n"]
            val = np.full(n, -1, np.int64)
            mai = np.zeros(n, np.int8)
            rid = np.full(n, "", dtype=object)
            m = np.flatnonzero(ok)
            found, pc = _mue_lookup(cr.mue, P["code"][m])
            if cr.mue_eff is not None:
                d = P["days"][m]
                found &= (cr.mue_eff[pc] <= d) & (d <= cr.mue_end[pc])
            mf = m[found]
            val[mf] = cr.mue.value[pc[found]]
            mai[mf] = cr.mue.mai[pc[found]]
            rid[mf] = cr.mue_rule_ids[pc[found]]
            ver = np.full(n, cr.version, dtype=object)
            self._emit_mue(P, val, mai, ver, rid, "CUSTOM_MUE", out)

    # ------------------------------------------------------------------ output
    def _assemble(self, P, out) -> pd.DataFrame:
        if not out["idx"]:
            return pd.DataFrame(columns=EDIT_COLS)
        idx = np.concatenate(out["idx"])
        partner = np.concatenate(out["partner"])
        df = pd.DataFrame({
            "claim_id": P["claim"][idx],
            "line_no": P["line_no"][idx],
            "hcpcs": P["hcpcs"][idx],
            "edit_type": np.concatenate(out["etype"]),
            "rule_id": np.concatenate(out["rule"]),
            "table_version": np.concatenate(out["ver"]),
            "partner_line": np.where(partner >= 0, P["line_no"][np.maximum(partner, 0)], -1),
            "detail": np.concatenate(out["detail"]),
        })
        return df.sort_values(["claim_id", "line_no", "edit_type", "rule_id"], kind="stable").reset_index(drop=True)
