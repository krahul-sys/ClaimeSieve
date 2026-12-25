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
from .synth import generate_claims, generate_tables, load_synpuf_carrier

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
    _dump(out, a.out or ROOT / "results" / "benchmark.json")


def cmd_hot_reload(a):
    """Stream claims in batches; load a new quarter on a background thread mid-stream.

    With --rate, batches arrive at that many lines per second, like a live feed, so the
    reload finishes while claims are still arriving. Claims whose quarter is not loaded
    yet are parked and replayed as soon as it is. Every line is counted in and out."""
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
    gen0 = store.snapshot().generation       # generation before the reload
    edits, timeline, replays, parked_q = [], [], [], queue.Queue()
    processed = 0
    reload_info, swap_at = {}, {}

    def load():
        reload_info.update(store.load_quarter(late))
        swap_at["t"] = time.perf_counter() - t0

    loader = threading.Thread(target=load)
    t0 = time.perf_counter()
    due = 0.0
    for i, b in enumerate(batches):
        if a.rate > 0:                       # wait for this batch to "arrive"
            wait = due - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        if i == a.reload_at:
            loader.start()
        start = time.perf_counter() - t0
        snap = store.snapshot()
        r = eng.process(b, snap)
        dur = time.perf_counter() - t0 - start
        processed += r.stats["processed_lines"]
        edits.append(r.edits)
        if len(r.parked):
            parked_q.put(r.parked)
        timeline.append({"batch": i, "due": round(due, 3), "start": round(start, 3), "seconds": round(dur, 3),
                         "generation": snap.generation, "lines": len(b), "parked": len(r.parked)})
        # replay parked claims as soon as their quarter is available
        if store.snapshot().generation > snap.generation or (not loader.is_alive() and loader.ident):
            while not parked_q.empty():
                pk = parked_q.get()
                pr = eng.process(pk)
                processed += pr.stats["processed_lines"]
                edits.append(pr.edits)
                replays.append({"at_s": round(time.perf_counter() - t0, 3), "lines": len(pk)})
                if len(pr.parked):
                    parked_q.put(pr.parked)
                    break
        due += len(b) / a.rate if a.rate > 0 else 0
    loader.join()
    while not parked_q.empty():
        pk = parked_q.get()
        pr = eng.process(pk)
        processed += pr.stats["processed_lines"]
        edits.append(pr.edits)
        replays.append({"at_s": round(time.perf_counter() - t0, 3), "lines": len(pk)})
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
    secs = np.array([t["seconds"] for t in timeline])
    late_by = np.array([t["start"] - t["due"] for t in timeline]) if a.rate > 0 else np.zeros(1)
    during = [t for t in timeline if a.reload_at <= t["batch"] and t["start"] < swap_at.get("t", 0)]
    out = {
        "lines_streamed": len(claims), "batches": len(batches),
        "arrival_rate_lines_per_s": a.rate or "unpaced (as fast as possible)",
        "reload_started_at_batch": a.reload_at, "reloaded_quarter": late.name, "reload": reload_info,
        "reload_finished_at_s": round(swap_at.get("t", float("nan")), 2),
        "batches_processed_while_loading": len(during),
        "batches_after_swap": sum(t["generation"] > gen0 for t in timeline),
        "lines_parked_then_replayed": int(sum(t["parked"] for t in timeline)),
        "first_replay_at_s": replays[0]["at_s"] if replays else None,
        "lines_processed": int(processed), "dropped_lines": int(len(claims) - processed),
        "stream_edits": len(s_set), "oneshot_edits": len(o_set),
        "identical_to_oneshot": s_set == o_set,
        "edits_with_wrong_quarter_table": int((dos_q != ver_q).sum()),
        "max_batch_seconds": round(float(secs.max()), 3),
        "median_batch_seconds": round(float(np.median(secs)), 3),
        "max_batch_seconds_while_loading": round(max([t["seconds"] for t in during] or [0]), 3),
        "max_start_delay_vs_arrival_s": round(float(late_by.max()), 3),
        "total_seconds": round(total, 2),
        "generations_seen": sorted({t["generation"] for t in timeline}),
    }
    _dump(out, a.out or ROOT / "results" / "hot_reload.json")


def cmd_evaluate(a):
    store = TableStore()
    gdir = Path(a.golden)
    store.load_all(Path(a.golden_tables) if a.golden_tables else gdir / "tables")
    gc = pd.read_csv(gdir / "claims.csv", dtype=DTYPES)
    exp = pd.read_csv(gdir / "expected_edits.csv", dtype={"rule_id": str})
    es = set(zip(exp.claim_id, exp.line_no, exp.edit_type, exp.rule_id, exp.table_version))
    res = Engine(store).process(gc)
    golden = precision_recall(edits_to_set(res.edits), es)
    golden["parked_claims"] = sorted(res.parked.claim_id.unique().tolist())
    golden["cases"] = int(gc.claim_id.nunique())
    golden["expected_edits"] = len(es)
    golden["set"] = str(gdir.name)
    by_type = {}
    pred = edits_to_set(res.edits)
    for t in ("PTP", "MUE"):
        by_type[t] = precision_recall({x for x in pred if x[2] == t}, {x for x in es if x[2] == t})
    golden["by_edit_type"] = by_type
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
    _dump(out, a.out or ROOT / "results" / "evaluation.json")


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


def cmd_synpuf(a):
    t0 = time.perf_counter()
    parts, have = [], 0
    for src in a.source:                     # e.g. Carrier Claims 1 and 2 of one sample
        if have >= a.lines:
            break
        part = load_synpuf_carrier(src, year_shift=a.shift_years, date_from=a.date_from,
                                   date_to=a.date_to, max_lines=a.lines - have)
        if parts:                            # keep beneficiary ids distinct across files
            part["bene_id"] += parts[-1].bene_id.max() + 1
        parts.append(part)
        have += len(part)
    lines = pd.concat(parts, ignore_index=True)
    assert not lines.duplicated(["claim_id", "line_no"]).any(), "claim lines repeat across files"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    lines.to_csv(a.out, index=False)
    per_q = pd.Series(qid_from_days(to_days(lines.dos))).map(qlabel).value_counts().sort_index()
    _dump({"source": [Path(x).name for x in a.source], "window_original_dates": [a.date_from, a.date_to],
           "year_shift": a.shift_years, "claim_lines": len(lines), "claims": int(lines.claim_id.nunique()),
           "beneficiaries": int(lines.bene_id.nunique()), "distinct_hcpcs": int(lines.hcpcs.nunique()),
           "lines_by_quarter_after_shift": per_q.to_dict(),
           "lines_per_claim_mean": round(len(lines) / max(lines.claim_id.nunique(), 1), 2),
           "synthetic_fields": "modifiers, units, setting (DE-SynPUF has none of these)",
           "seconds": round(time.perf_counter() - t0, 1), "output": str(a.out)},
          a.info or ROOT / "results" / "synpuf_extract.json")


def cmd_real_golden(a):
    from .real_golden import build
    freq = None
    if a.claims:
        freq = pd.read_csv(a.claims, usecols=["hcpcs"], dtype=str).hcpcs.value_counts().to_dict()
    info = build(a.tables, a.out, per_case=a.per_case, code_freq=freq)
    print(json.dumps(info, indent=2))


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
    b.add_argument("--out", default="")
    b.set_defaults(fn=cmd_bench)
    h = sub.add_parser("hot-reload", help="hot-reload demo under load")
    h.add_argument("--tables", default="data/generated/tables")
    h.add_argument("--claims", default="data/generated/claims.csv")
    h.add_argument("--lines", type=int, default=1_000_000)
    h.add_argument("--batch", type=int, default=50_000)
    h.add_argument("--reload-at", type=int, default=4)
    h.add_argument("--rate", type=float, default=0, help="arrival rate in lines/s (0 = as fast as possible)")
    h.add_argument("--out", default="")
    h.set_defaults(fn=cmd_hot_reload)
    e = sub.add_parser("evaluate", help="precision/recall on golden set + oracle cross-check")
    e.add_argument("--tables", default="data/generated/tables")
    e.add_argument("--claims", default="data/generated/claims.csv")
    e.add_argument("--oracle-lines", type=int, default=30_000)
    e.add_argument("--golden", default=str(ROOT / "data/golden"), help="expected-edit set directory")
    e.add_argument("--golden-tables", default="", help="tables for the set (default: <golden>/tables)")
    e.add_argument("--out", default="")
    e.set_defaults(fn=cmd_evaluate)
    sp = sub.add_parser("synpuf", help="flatten a DE-SynPUF carrier claims file (CSV or CMS zip) to claim lines")
    sp.add_argument("source", nargs="+", help="one or more carrier claims files, e.g. Sample 1A and 1B")
    sp.add_argument("--out", default="data/real/claims_synpuf.csv")
    sp.add_argument("--date-from", default="2009-10-01", help="original DE-SynPUF date, inclusive")
    sp.add_argument("--date-to", default="2010-03-31", help="original DE-SynPUF date, inclusive")
    sp.add_argument("--shift-years", type=int, default=17)
    sp.add_argument("--lines", type=int, default=1_000_000)
    sp.add_argument("--info", default="")
    sp.set_defaults(fn=cmd_synpuf)
    rg = sub.add_parser("real-golden", help="build an expected-edit set from real CMS PTP/MUE rows")
    rg.add_argument("--tables", required=True, help="folder with 2026Q4/ and 2027Q1/ CMS files")
    rg.add_argument("--out", default="data/golden_real")
    rg.add_argument("--per-case", type=int, default=2)
    rg.add_argument("--claims", default="", help="real claim lines; cases prefer the most-billed codes")
    rg.set_defaults(fn=cmd_real_golden)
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
