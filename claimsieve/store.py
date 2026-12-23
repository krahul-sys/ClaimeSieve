"""Quarter-aware table store with lock-free reads and atomic hot reload.

Readers call `snapshot()` once per batch and use that immutable view for the whole batch.
Writers build the new quarter's tables *outside* any lock (the slow part), then swap a single
reference. A batch in flight keeps its old snapshot, the next batch sees the new one, so no
claim is ever checked against a half-loaded quarter and processing never pauses.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .quarters import parse_qlabel, qlabel
from .tables import CodeVocab, load_quarter_dir


@dataclass(frozen=True)
class Snapshot:
    generation: int
    ptp: dict = field(default_factory=dict)   # (qid, setting) -> PTPTable
    mue: dict = field(default_factory=dict)   # (qid, setting) -> MUETable
    loaded_at: dict = field(default_factory=dict)  # qid -> unix time

    def quarters(self) -> list[str]:
        return sorted({qlabel(q) for q, _ in self.ptp} | {qlabel(q) for q, _ in self.mue})

    def has(self, qid: int, setting: str) -> bool:
        return (qid, setting) in self.ptp or (qid, setting) in self.mue


class TableStore:
    def __init__(self, vocab: CodeVocab | None = None):
        self.vocab = vocab or CodeVocab()
        self._write_lock = threading.Lock()
        self._snap = Snapshot(0)
        self.reload_log: list[dict] = []

    def snapshot(self) -> Snapshot:
        return self._snap  # single attribute read: atomic

    def install(self, qid: int, ptp: dict, mue: dict):
        with self._write_lock:
            old = self._snap
            new_ptp = {k: v for k, v in old.ptp.items() if k[0] != qid}
            new_mue = {k: v for k, v in old.mue.items() if k[0] != qid}
            for s, t in ptp.items():
                new_ptp[(qid, s)] = t
            for s, t in mue.items():
                new_mue[(qid, s)] = t
            self._snap = Snapshot(old.generation + 1, new_ptp, new_mue,
                                  {**old.loaded_at, qid: time.time()})
            return self._snap.generation

    def load_quarter(self, qdir) -> dict:
        qdir = Path(qdir)
        qid = parse_qlabel(qdir.name)
        t0 = time.perf_counter()
        ptp, mue = load_quarter_dir(qdir, self.vocab)    # slow: done with no lock held
        t1 = time.perf_counter()
        gen = self.install(qid, ptp, mue)                 # fast: pointer swap
        t2 = time.perf_counter()
        info = {"quarter": qlabel(qid), "generation": gen, "parse_s": round(t1 - t0, 3),
                "swap_ms": round((t2 - t1) * 1000, 3),
                "versions": sorted([t.version for t in ptp.values()] + [t.version for t in mue.values()]),
                "ptp_rows": sum(len(t) for t in ptp.values()), "mue_rows": sum(len(t) for t in mue.values())}
        self.reload_log.append(info)
        return info

    def load_all(self, tables_root) -> list[dict]:
        dirs = sorted(p for p in Path(tables_root).iterdir() if p.is_dir())
        return [self.load_quarter(d) for d in dirs]

    def unload(self, qlabel_: str):
        qid = parse_qlabel(qlabel_)
        self.install(qid, {}, {})
