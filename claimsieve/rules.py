"""Smart rule editor: plain-language authoring, versioning, conflict detection, impact simulation.

Authoring is a deterministic controlled-English grammar (no LLM in the loop), so every rule
that goes live is exactly what its sentence says and can be traced back to it. Examples:

  Do not allow 97140 with 97530 on the same day unless modifier 59 or XU
  Deny G0283 when billed with 97014
  Limit 97110 to 4 units per day effective 2025-07-01
  Cap J1100 at 10 units per line from 2025-01-01 to 2025-12-31
"""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import CustomRules, Engine
from .quarters import date_str_to_day, day_to_str
from .tables import NCCI_MODIFIERS, build_mue, build_ptp

CODE = r"[A-Z0-9]{5}"
MOD = r"[A-Z0-9]{2}"
_PAIR = re.compile(
    rf"^(?:do not allow|don't allow|dont allow|deny|disallow|never pay|reject)\s+(?P<b>{CODE})\s+"
    rf"(?:with|when billed with|alongside|together with|if billed with)\s+(?P<a>{CODE})"
    rf"(?:\s+on the same (?:day|date of service|date))?"
    rf"(?:\s*,?\s*unless\s+(?:modifier|modifiers|mod)\s+(?P<mods>{MOD}(?:\s*(?:,|or|and|/)\s*{MOD})*)"
    rf"(?:\s+(?:is|are)\s+(?:present|used|appended|billed))?)?(?P<rest>.*)$", re.I)
_LIMIT = re.compile(
    rf"^(?:limit|cap|restrict)\s+(?P<code>{CODE})\s+(?:to|at)\s+(?P<n>\d+)\s+units?\s+per\s+"
    rf"(?P<per>line|claim line|day|date of service|dos)(?P<rest>.*)$", re.I)
_LIMIT2 = re.compile(
    rf"^(?:allow\s+)?(?:at most|no more than|max(?:imum)?(?: of)?)\s+(?P<n>\d+)\s+units?\s+of\s+(?P<code>{CODE})"
    rf"\s+per\s+(?P<per>line|claim line|day|date of service|dos)(?P<rest>.*)$", re.I)
_DATE = r"(\d{4}-\d{2}-\d{2}|\d{8})"
_EFF = re.compile(rf"(?:effective|from|starting)\s+{_DATE}", re.I)
_END = re.compile(rf"(?:until|to|through|ending)\s+{_DATE}", re.I)

TEMPLATES = [
    "Do not allow <CODE2> with <CODE1> on the same day [unless modifier 59 or XU] [effective YYYY-MM-DD]",
    "Limit <CODE> to <N> units per day|line [effective YYYY-MM-DD] [until YYYY-MM-DD]",
]


class RuleParseError(ValueError):
    pass


@dataclass
class Rule:
    id: str
    kind: str                 # PAIR | LIMIT
    text: str
    col1: str = ""
    col2: str = ""
    bypass_mods: list = field(default_factory=list)
    code: str = ""
    limit: int = 0
    per: str = ""             # line | day
    effective: str = "1900-01-01"
    end: str = ""             # "" = open-ended
    status: str = "active"

    def signature(self) -> tuple:
        if self.kind == "PAIR":
            return ("PAIR", self.col1, self.col2, tuple(sorted(self.bypass_mods)), self.effective, self.end)
        return ("LIMIT", self.code, self.limit, self.per, self.effective, self.end)

    def describe(self) -> str:
        span = f"{self.effective} .. {self.end or 'open'}"
        if self.kind == "PAIR":
            byp = f", bypass with {'/'.join(self.bypass_mods)}" if self.bypass_mods else ", no bypass"
            return f"[{self.id}] deny {self.col2} when billed with {self.col1} same DOS{byp} ({span})"
        return f"[{self.id}] max {self.limit} units of {self.code} per {self.per} ({span})"


def parse_rule(text: str, rule_id: str = "DRAFT") -> Rule:
    t = " ".join(text.strip().rstrip(".").split())
    m = _PAIR.match(t)
    if m:
        raw = (m.group("mods") or "").upper()
        mods = [x for x in re.split(r"\s*(?:,|\bOR\b|\bAND\b|/)\s*", raw) if x]
        rule = Rule(rule_id, "PAIR", text.strip(), col1=m.group("a").upper(), col2=m.group("b").upper(),
                    bypass_mods=sorted(set(mods)))
        if rule.col1 == rule.col2:
            raise RuleParseError("a code cannot be bundled with itself; use a unit limit instead")
    else:
        m = _LIMIT.match(t) or _LIMIT2.match(t)
        if not m:
            raise RuleParseError(f"could not understand: {text!r}. Try one of:\n  " + "\n  ".join(TEMPLATES))
        per = "line" if "line" in m.group("per").lower() else "day"
        rule = Rule(rule_id, "LIMIT", text.strip(), code=m.group("code").upper(), limit=int(m.group("n")), per=per)
        if rule.limit < 0:
            raise RuleParseError("limit must be >= 0")
    rest = m.group("rest") or ""
    e = _EFF.search(rest)
    x = _END.search(rest)
    if e:
        rule.effective = day_to_str(date_str_to_day(e.group(1)))
    if x:
        rule.end = day_to_str(date_str_to_day(x.group(1)))
    leftover = _END.sub("", _EFF.sub("", rest)).strip(" ,.;")
    if leftover:
        raise RuleParseError(f"unrecognised trailing text {leftover!r}")
    return rule


@dataclass
class Finding:
    severity: str   # ERROR | WARN | INFO
    code: str
    rules: list
    message: str


class RuleBook:
    """Versioned rule set persisted as JSON. Every save appends an immutable version."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.versions: list[dict] = []
        if self.path and self.path.exists():
            self.versions = json.loads(self.path.read_text())["versions"]

    # --- state
    @property
    def version_no(self) -> int:
        return len(self.versions)

    def rules(self, version: int | None = None) -> list[Rule]:
        if not self.versions:
            return []
        v = self.versions[(version or self.version_no) - 1]
        return [Rule(**r) for r in v["rules"]]

    def _next_id(self) -> str:
        ids = [int(r["id"].split("-")[1]) for v in self.versions for r in v["rules"] if r["id"].startswith("R-")]
        return f"R-{(max(ids) + 1) if ids else 1:04d}"

    def _commit(self, rules: list[Rule], note: str, author: str) -> int:
        self.versions.append({"version": self.version_no + 1, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "author": author, "note": note, "rules": [asdict(r) for r in rules]})
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"versions": self.versions}, indent=2))
        return self.version_no

    # --- edits
    def add(self, text: str, author: str = "analyst") -> Rule:
        rule = parse_rule(text, self._next_id())
        self._commit(self.rules() + [rule], f"add {rule.id}", author)
        return rule

    def retire(self, rule_id: str, author: str = "analyst") -> None:
        rules = self.rules()
        if rule_id not in {r.id for r in rules}:
            raise KeyError(rule_id)
        for r in rules:
            if r.id == rule_id:
                r.status = "retired"
        self._commit(rules, f"retire {rule_id}", author)

    def rollback(self, version: int, author: str = "analyst") -> None:
        self._commit(self.rules(version), f"rollback to v{version}", author)

    def diff(self, v1: int, v2: int) -> dict:
        a = {r.id: r for r in self.rules(v1)}
        b = {r.id: r for r in self.rules(v2)}
        return {"added": [b[i].describe() for i in b.keys() - a.keys()],
                "removed": [a[i].describe() for i in a.keys() - b.keys()],
                "changed": [f"{i}: {a[i].describe()} -> {b[i].describe()}" for i in a.keys() & b.keys()
                            if asdict(a[i]) != asdict(b[i])]}


def _overlap(r1: Rule, r2: Rule) -> bool:
    e1, x1 = date_str_to_day(r1.effective), date_str_to_day(r1.end or None)
    e2, x2 = date_str_to_day(r2.effective), date_str_to_day(r2.end or None)
    return e1 <= x2 and e2 <= x1   # end dates are inclusive


def check_rules(rules: list[Rule], snap=None, vocab=None) -> list[Finding]:
    """Duplicate / conflict / redundancy analysis, including against loaded NCCI tables."""
    act = [r for r in rules if r.status == "active"]
    out: list[Finding] = []
    for r in act:
        if r.end and date_str_to_day(r.end) < date_str_to_day(r.effective):
            out.append(Finding("ERROR", "EMPTY_DATE_RANGE", [r.id], f"{r.id} ends before it starts"))
        if r.kind == "PAIR":
            bad = [m for m in r.bypass_mods if m not in NCCI_MODIFIERS]
            if bad:
                out.append(Finding("WARN", "NON_NCCI_MODIFIER", [r.id],
                                   f"{r.id} bypass modifier(s) {bad} are not NCCI-associated modifiers"))
    for i, a in enumerate(act):
        for b in act[i + 1:]:
            if a.signature() == b.signature():
                out.append(Finding("WARN", "DUPLICATE", [a.id, b.id], f"{a.id} and {b.id} are identical"))
                continue
            if not _overlap(a, b):
                continue
            if a.kind == b.kind == "PAIR":
                if (a.col1, a.col2) == (b.col1, b.col2) and a.bypass_mods != b.bypass_mods:
                    out.append(Finding("ERROR", "CONFLICTING_BYPASS", [a.id, b.id],
                                       f"{a.id}/{b.id}: same pair {a.col1}->{a.col2} with different bypass "
                                       f"modifiers {a.bypass_mods} vs {b.bypass_mods}"))
                elif (a.col1, a.col2) == (b.col2, b.col1):
                    out.append(Finding("WARN", "MUTUAL_EXCLUSION", [a.id, b.id],
                                       f"{a.id}/{b.id}: {a.col1} and {a.col2} deny each other - both lines would be "
                                       f"denied; NCCI keeps only one direction"))
            if a.kind == b.kind == "LIMIT" and a.code == b.code and a.per == b.per and a.limit != b.limit:
                out.append(Finding("ERROR", "CONFLICTING_LIMIT", [a.id, b.id],
                                   f"{a.id}/{b.id}: {a.code} limited to {a.limit} and {b.limit} units per {a.per}"))
    if snap is not None and vocab is not None:
        idx = {c: i for i, c in enumerate(vocab.snapshot())}
        for r in act:
            if r.kind == "PAIR" and r.col1 in idx and r.col2 in idx:
                key = idx[r.col1] * (1 << 21) + idx[r.col2]
                hits = [t.version for t in snap.ptp.values()
                        if (p := np.searchsorted(t.keys, key)) < len(t.keys) and t.keys[p] == key]
                if hits:
                    out.append(Finding("INFO", "REDUNDANT_WITH_NCCI", [r.id],
                                       f"{r.id}: pair already an NCCI PTP edit in {sorted(hits)[:4]}"))
            if r.kind == "LIMIT" and r.code in idx:
                for t in snap.mue.values():
                    p = np.searchsorted(t.codes, idx[r.code])
                    if p < len(t.codes) and t.codes[p] == idx[r.code] and t.value[p] <= r.limit:
                        out.append(Finding("INFO", "SHADOWED_BY_MUE", [r.id],
                                           f"{r.id}: NCCI MUE in {t.version} is already {t.value[p]} "
                                           f"(<= {r.limit}); custom limit can never fire first"))
                        break
    return out


def compile_rules(rules: list[Rule], vocab, version: str) -> CustomRules:
    act = [r for r in rules if r.status == "active"]
    pairs = [r for r in act if r.kind == "PAIR"]
    limits = [r for r in act if r.kind == "LIMIT"]
    cr = CustomRules(version)
    if pairs:
        t = build_ptp(version, "*", vocab, [r.col1 for r in pairs], [r.col2 for r in pairs],
                      [date_str_to_day(r.effective) for r in pairs],
                      [date_str_to_day(r.end or None) for r in pairs],
                      [1 if r.bypass_mods else 0 for r in pairs])
        # build_ptp sorts by key with a stable sort; recover the same order for metadata
        c1 = vocab.add_many([r.col1 for r in pairs])
        c2 = vocab.add_many([r.col2 for r in pairs])
        order = np.argsort(c1 * (1 << 21) + c2, kind="stable")
        cr.ptp = t
        cr.ptp_rule_ids = np.array([pairs[i].id for i in order], dtype=object)
        cr.ptp_bypass = [frozenset(pairs[i].bypass_mods) for i in order]
    if limits:
        # one limit per code (latest rule wins); conflicts are reported by check_rules
        latest = {}
        for r in limits:
            latest[r.code] = r
        ls = list(latest.values())
        t = build_mue(version, "*", vocab, [r.code for r in ls], [r.limit for r in ls],
                      [1 if r.per == "line" else 2 for r in ls])
        ids = vocab.add_many([r.code for r in ls])
        by_id = dict(zip(ids.tolist(), [r.id for r in ls]))
        cr.mue = t
        cr.mue_rule_ids = np.array([by_id[c] for c in t.codes.tolist()], dtype=object)
        rmap = {r.id: r for r in ls}
        cr.mue_eff = np.array([date_str_to_day(rmap[i].effective) for i in cr.mue_rule_ids], dtype=np.int32)
        cr.mue_end = np.array([date_str_to_day(rmap[i].end or None) for i in cr.mue_rule_ids], dtype=np.int64)
    return cr


def simulate(book: RuleBook, draft_text: str, store, claims: pd.DataFrame) -> dict:
    """Impact of adding `draft_text` to the current rule set, before it goes live."""
    draft = parse_rule(draft_text, "DRAFT")
    current = book.rules()
    findings = check_rules(current + [draft], store.snapshot(), store.vocab)
    t0 = time.perf_counter()
    eng = Engine(store, compile_rules(current + [draft], store.vocab, f"CUSTOM-v{book.version_no}+draft"))
    res = eng.process(claims)
    elapsed = time.perf_counter() - t0
    e = res.edits
    new = e[e.rule_id == "DRAFT"]
    ncci_lines = set(zip(*[e[e.edit_type.isin(["PTP", "MUE"])][c] for c in ("claim_id", "line_no")]))
    new_keys = list(zip(new.claim_id, new.line_no))
    incremental = [k for k in new_keys if k not in ncci_lines]
    amt = 0.0
    if "allowed_amt" in claims and len(new):
        amt_map = claims.set_index(["claim_id", "line_no"])["allowed_amt"]
        amt = float(amt_map.reindex(pd.MultiIndex.from_tuples(incremental, names=["claim_id", "line_no"])).fillna(0).sum()) \
            if incremental else 0.0
    return {
        "rule": draft.describe(),
        "lines_scanned": int(len(claims)),
        "lines_flagged": int(len(new)),
        "claims_affected": int(new.claim_id.nunique()),
        "lines_already_flagged_by_ncci": int(len(new_keys) - len(incremental)),
        "incremental_lines": int(len(incremental)),
        "incremental_allowed_amount": round(amt, 2),
        "flag_rate_per_10k_lines": round(10_000 * len(new) / max(len(claims), 1), 2),
        "simulation_seconds": round(elapsed, 3),
        "findings": [asdict(f) for f in findings if "DRAFT" in f.rules],
        "sample": new.head(5)[["claim_id", "line_no", "hcpcs", "detail"]].to_dict("records"),
    }
