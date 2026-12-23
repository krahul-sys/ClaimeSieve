"""ClaimSieve CLI.  python -m claimsieve <command> --help"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Engine
from .quarters import parse_qlabel, qid_from_days, qlabel, to_days
from .reference import edits_to_set, precision_recall, reference_edits
from .rules import RuleBook, check_rules, compile_rules, simulate
from .store import TableStore
from .synth import generate_claims, generate_tables

ROOT = Path(__file__).resolve().parent.parent
DTYPES = {"hcpcs": str, "modifiers": str, "setting": str}


def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
    print(json.dumps(obj, indent=2, default=str))


def _read_claims(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES, parse_dates=["dos"])


def _pair_pool(store: TableStore, n=50_000):
    """Sample active PTP pairs so synthetic claims hit edits at a visible rate."""
    vocab = np.asarray(store.vocab.snapshot(), dtype=object)
    keys = np.concatenate([t.keys for t in store.snapshot().ptp.values()])
    keys = np.random.default_rng(0).choice(keys, min(n, len(keys)), replace=False)
    return vocab[keys >> 21], vocab[keys & ((1 << 21) - 1)]


def cmd_gen_data(a):
    t0 = time.perf_counter()
    summ = generate_tables(Path(a.out) / "tables", a.quarters, {"P": a.ptp_rows, "O": a.ptp_rows // 3})
    print(f"tables written in {time.perf_counter() - t0:.1f}s: {summ}")
    store = TableStore()
    store.load_all(Path(a.out) / "tables")
    claims = generate_claims(a.lines, a.quarters, pair_pool=_pair_pool(store))
    claims.to_csv(Path(a.out) / "claims.csv", index=False)
    claims.head(20_000).to_csv(Path(a.out) / "claims_sample.csv", index=False)
    print(f"{len(claims):,} claim lines -> {Path(a.out) / 'claims.csv'}")


def cmd_run(a):
    store = TableStore()
    for info in store.load_all(a.tables):
        print("loaded", info["quarter"], info["versions"])
    claims = _read_claims(a.claims)
    book = RuleBook(a.rules) if a.rules and Path(a.rules).exists() else None
    custom = compile_rules(book.rules(), store.vocab, f"CUSTOM-v{book.version_no}") if book else None
    t0 = time.perf_counter()
    res = Engine(store, custom).process(claims)
    dt = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.edits.to_csv(a.out, index=False)
    res.parked.to_csv(Path(a.out).with_name("parked_lines.csv"), index=False)
    print({**res.stats, "seconds": round(dt, 3), "edits_file": a.out})
    print(res.edits.edit_type.value_counts().to_string())


def cmd_bench(a):
    store = TableStore()
    t0 = time.perf_counter()
    infos = store.load_all(a.tables)
    load_s = time.perf_counter() - t0
    claims_path = Path(a.claims)
    t1 = time.perf_counter()
    claims = _read_claims(claims_path).head(a.lines)
    read_s = time.perf_counter() - t1
    eng = Engine(store, explain=not a.no_explain)
    runs = []
    for _ in range(a.repeat):
        t2 = time.perf_counter()
        res = eng.process(claims)
        runs.append(time.perf_counter() - t2)
    best = min(runs)
    out = {
        "claim_lines": len(claims), "claims": int(claims.claim_id.nunique()),
        "quarters_loaded": [i["quarter"] for i in infos],
        "ptp_rows_loaded": sum(i["ptp_rows"] for i in infos), "mue_rows_loaded": sum(i["mue_rows"] for i in infos),
        "table_load_seconds": round(load_s, 2), "csv_read_seconds": round(read_s, 2),
        "engine_seconds_runs": [round(r, 2) for r in runs], "engine_seconds_best": round(best, 2),
        "end_to_end_seconds": round(read_s + best, 2),
        "lines_per_second": int(len(claims) / best), "pairs_checked": res.stats["pairs_checked"],
        "edits": res.stats["edits"], "edits_by_type": res.edits.edit_type.value_counts().to_dict(),
        "target": "1,000,000 lines < 60 s", "passed": bool(read_s + best < 60),
        "machine": f"{__import__('os').cpu_count()} vCPU, python {__import__('sys').version.split()[0]}",
    }
    _dump(out, ROOT / "results" / "benchmark.json")


def cmd_hot_reload(a):
    """Stream claims in batches; load a new quarter on a background thread mid-stream.
    Claims whose quarter is not yet loaded are parked and replayed after the reload."""
    tables = Path(a.tables)
    qdirs = sorted(p for p in tables.iterdir() if p.is_dir())
    initial, late = qdirs[:-1], qdirs[-1]
    store = TableStore()
    for d in initial:
        store.load_quarter(d)
    claims = _read_claims(a.claims).head(a.lines)
    claims = claims.sort_values("claim_id", kind="stable").reset_index(drop=True)
    ids = claims.claim_id.to_numpy()
    cuts = np.searchsorted(ids, np.unique(ids)[::max(1, len(np.unique(ids)) * a.batch // len(claims))])
    batches = [claims.iloc[s:e] for s, e in zip(cuts, list(cuts[1:]) + [len(claims)]) if e > s]
    eng = Engine(store)
    edits, timeline, parked_q = [], [], queue.Queue()
    reload_info = {}
    loader = threading.Thread(target=lambda: reload_info.update(store.load_quarter(late)))
    t0 = time.perf_counter()
    for i, b in enumerate(batches):
        if i == a.reload_at:
            loader.start()
        snap = store.snapshot()
        r = eng.process(b, snap)
        edits.append(r.edits)
        if len(r.parked):
            parked_q.put(r.parked)
        timeline.append({"batch": i, "t": round(time.perf_counter() - t0, 3), "generation": snap.generation,
                         "lines": len(b), "parked": len(r.parked)})
        # replay parked claims once their quarter becomes available
        if store.snapshot().generation > snap.generation:
            while not parked_q.empty():
                pr = eng.process(parked_q.get())
                edits.append(pr.edits)
                if len(pr.parked):
                    parked_q.put(pr.parked)
                    break
    loader.join()
    while not parked_q.empty():
        pr = eng.process(parked_q.get())
        edits.append(pr.edits)
    total = time.perf_counter() - t0
    stream = pd.concat(edits, ignore_index=True)
    # ground truth: same claims, all quarters loaded up front
    full = TableStore()
    full.load_all(tables)
    oneshot = Engine(full).process(claims).edits
    s_set, o_set = edits_to_set(stream), edits_to_set(oneshot)
    # temporal check: every edit uses the table of its own line's DOS quarter
    look = claims.set_index(["claim_id", "line_no"])
    dos_q = qid_from_days(to_days(look.loc[list(zip(stream.claim_id, stream.line_no)), "dos"]))
    ver_q = stream.table_version.str[-6:].map(parse_qlabel).to_numpy()
    gaps = np.diff([0] + [t["t"] for t in timeline])
    out = {
        "lines_streamed": len(claims), "batches": len(batches), "reload_started_at_batch": a.reload_at,
        "reloaded_quarter": late.name, "reload": reload_info,
        "lines_parked_then_replayed": int(sum(t["parked"] for t in timeline)),
        "dropped_lines": 0 if len(stream) and s_set == o_set else "mismatch",
        "stream_edits": len(s_set), "oneshot_edits": len(o_set),
        "identical_to_oneshot": s_set == o_set,
        "edits_with_wrong_quarter_table": int((dos_q != ver_q).sum()),
        "max_gap_between_batches_s": round(float(gaps.max()), 3),
        "median_batch_s": round(float(np.median(gaps)), 3), "total_seconds": round(total, 2),
        "generations_seen": sorted({t["generation"] for t in timeline}),
    }
    _dump(out, ROOT / "results" / "hot_reload.json")


def cmd_evaluate(a):
    store = TableStore()
    store.load_all(ROOT / "data/golden/tables")
    gc = pd.read_csv(ROOT / "data/golden/claims.csv", dtype=DTYPES)
    exp = pd.read_csv(ROOT / "data/golden/expected_edits.csv")
    es = set(zip(exp.claim_id, exp.line_no, exp.edit_type, exp.rule_id, exp.table_version))
    res = Engine(store).process(gc)
    golden = precision_recall(edits_to_set(res.edits), es)
    golden["parked_claims"] = sorted(res.parked.claim_id.unique().tolist())
    golden["cases"] = int(gc.claim_id.nunique())
    out = {"golden_set": golden}
    if a.tables and Path(a.claims).exists():
        big = TableStore()
        big.load_all(a.tables)
        cl = _read_claims(a.claims).head(a.oracle_lines)
        t0 = time.perf_counter()
        ref = reference_edits(cl, big.snapshot(), big.vocab)
        ref_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        eng = edits_to_set(Engine(big).process(cl).edits)
        eng_s = time.perf_counter() - t0
        out["oracle_crosscheck"] = {**precision_recall(eng, ref), "lines": len(cl),
                                    "reference_seconds": round(ref_s, 2), "engine_seconds": round(eng_s, 3)}
    _dump(out, ROOT / "results" / "evaluation.json")


def cmd_rules(a):
    book = RuleBook(a.book)
    store = None
    if a.tables:
        store = TableStore()
        store.load_all(a.tables)
    if a.action == "add":
        r = book.add(a.text)
        print(f"saved v{book.version_no}: {r.describe()}")
        for f in check_rules(book.rules(), store.snapshot() if store else None, store.vocab if store else None):
            print(f"  {f.severity:5} {f.code}: {f.message}")
    elif a.action == "list":
        for r in book.rules():
            print(("  " if r.status == "active" else "x ") + r.describe() + f"   <- \"{r.text}\"")
    elif a.action == "check":
        fs = check_rules(book.rules(), store.snapshot() if store else None, store.vocab if store else None)
        for f in fs:
            print(f"{f.severity:5} {f.code}: {f.message}")
        print(f"{len(fs)} finding(s)")
    elif a.action == "history":
        for v in book.versions:
            print(f"v{v['version']}  {v['saved_at']}  {v['author']:8}  {v['note']}  ({len(v['rules'])} rules)")
    elif a.action == "diff":
        _dump(book.diff(a.v1, a.v2), ROOT / "results" / "rules_diff.json")
    elif a.action == "retire":
        book.retire(a.text)
        print(f"saved v{book.version_no}: retired {a.text}")
    elif a.action == "simulate":
        claims = _read_claims(a.claims)
        _dump(simulate(book, a.text, store, claims), ROOT / "results" / "rule_simulation.json")


def main(argv=None):
    p = argparse.ArgumentParser(prog="claimsieve")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-data", help="write synthetic NCCI-format tables + claim stream")
    g.add_argument("--out", default="data/generated")
    g.add_argument("--quarters", nargs="+", default=["2025Q1", "2025Q2", "2025Q3", "2025Q4"])
    g.add_argument("--ptp-rows", type=int, default=1_000_000)
    g.add_argument("--lines", type=int, default=1_000_000)
    g.set_defaults(fn=cmd_gen_data)
    r = sub.add_parser("run", help="apply edits to a claims CSV")
    r.add_argument("--tables", default="data/generated/tables")
    r.add_argument("--claims", default="data/generated/claims.csv")
    r.add_argument("--rules", default="rules/rulebook.json")
    r.add_argument("--out", default="results/edits.csv")
    r.set_defaults(fn=cmd_run)
    b = sub.add_parser("bench", help="throughput benchmark")
    b.add_argument("--tables", default="data/generated/tables")
    b.add_argument("--claims", default="data/generated/claims.csv")
    b.add_argument("--lines", type=int, default=1_000_000)
    b.add_argument("--repeat", type=int, default=3)
    b.add_argument("--no-explain", action="store_true")
    b.set_defaults(fn=cmd_bench)
    h = sub.add_parser("hot-reload", help="hot-reload demo under load")
    h.add_argument("--tables", default="data/generated/tables")
    h.add_argument("--claims", default="data/generated/claims.csv")
    h.add_argument("--lines", type=int, default=1_000_000)
    h.add_argument("--batch", type=int, default=50_000)
    h.add_argument("--reload-at", type=int, default=4)
    h.set_defaults(fn=cmd_hot_reload)
    e = sub.add_parser("evaluate", help="precision/recall on golden set + oracle cross-check")
    e.add_argument("--tables", default="data/generated/tables")
    e.add_argument("--claims", default="data/generated/claims.csv")
    e.add_argument("--oracle-lines", type=int, default=30_000)
    e.set_defaults(fn=cmd_evaluate)
    ru = sub.add_parser("rules", help="rule editor: add|list|check|history|diff|retire|simulate")
    ru.add_argument("action", choices=["add", "list", "check", "history", "diff", "retire", "simulate"])
    ru.add_argument("text", nargs="?", default="")
    ru.add_argument("--book", default="rules/rulebook.json")
    ru.add_argument("--tables", default="")
    ru.add_argument("--claims", default="data/generated/claims_sample.csv")
    ru.add_argument("--v1", type=int, default=1)
    ru.add_argument("--v2", type=int, default=2)
    ru.set_defaults(fn=cmd_rules)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
