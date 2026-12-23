# ClaimSieve: a time-aware, high-throughput NCCI rules engine

Payment Integrity Hackathon 2026, **Problem Statement 3: High-Throughput Rules Engine**.

**Repository:** https://github.com/krahul-sys/ClaimeSieve
**Round 1 deck:** [`docs/ClaimSieve_Round1.pptx`](docs/ClaimSieve_Round1.pptx)

ClaimSieve applies CMS NCCI Procedure-to-Procedure (PTP) and Medically Unlikely Edit (MUE)
tables to a stream of claim lines, picks the right quarterly table version for every line by
**date of service**, hot-reloads a new quarter while claims keep flowing, and explains every
edit it fires. A rule editor lets analysts write custom rules in plain English, version them,
detect conflicts and simulate their impact before go-live.

## Headline results (2 vCPU cloud sandbox, Python 3.13, see `results/`)

| Requirement | Result |
|---|---|
| 1M claim lines < 60 s | **1.55 s engine / 2.6 s incl. CSV read** (~640k lines/s), 4 quarters + 5.6M PTP rows loaded |
| Edit accuracy (hand-built golden set, 32 cases) | **precision 1.00, recall 1.00** (17/17 expected edits, 0 false positives) |
| Oracle cross-check (30k synthetic lines vs. independent slow implementation) | **4,407 / 4,407 edits identical** |
| Temporal correctness | Q1 claims keep using Q1 tables after Q3 is loaded (tests + hot-reload run) |
| Hot reload under load | new quarter loaded mid-stream, 0 dropped lines, results identical to a one-shot run (`results/hot_reload.json`) |
| Tests | 25 automated tests (`pytest`) |

## Quick start

```bash
git clone https://github.com/krahul-sys/ClaimeSieve.git
cd ClaimeSieve
pip install -r requirements.txt
python -m pytest -q tests                      # 25 tests, ~5 s
python -m claimsieve evaluate --tables ""      # golden-set precision/recall only (no generated data needed)

python -m claimsieve gen-data                  # synthetic NCCI-format tables (4 quarters) + 1M claim lines (~1 min)
python -m claimsieve bench                     # 1M-line throughput benchmark -> results/benchmark.json
python -m claimsieve hot-reload                # reload a quarter mid-stream  -> results/hot_reload.json
python -m claimsieve evaluate                  # golden set + oracle cross-check -> results/evaluation.json
python -m claimsieve run                       # write results/edits.csv (one row per fired edit, with explanation)
```

Rule editor:

```bash
python -m claimsieve rules add "Do not allow 97140 with 97530 on the same day unless modifier 59 or XU"
python -m claimsieve rules add "Limit 97110 to 4 units per day effective 2025-07-01"
python -m claimsieve rules list
python -m claimsieve rules check --tables data/generated/tables        # duplicates, conflicts, redundancy vs NCCI
python -m claimsieve rules simulate "Deny 99213 when billed with 99214" --tables data/generated/tables
python -m claimsieve rules history
python -m claimsieve rules diff --v1 1 --v2 2
python -m claimsieve rules retire R-0001
```

To use the **real CMS files**, download the quarterly NCCI PTP (practitioner / hospital
outpatient) and MUE files from cms.gov (license click-through), and place them as
`data/tables/2025Q3/ptp_practitioner.txt`, `ptp_outpatient.txt`, `mue_practitioner.csv`,
`mue_outpatient.csv`. The loader skips the CMS copyright header lines and reads the standard
column layout. Then run `python -m claimsieve run --tables data/tables --claims <your claims.csv>`.
DE-SynPUF carrier claims are flattened with `claimsieve.synth.load_synpuf_carrier()`.

## Architecture

```
claims (CSV / DataFrame batches)
  -> prepare: HCPCS -> int id, DOS -> day -> quarter id, modifiers -> NCCI-bypass flag
  -> sort by (claim, DOS); same-claim same-DOS line pairs via shifted-array compare
  -> route each pair / line to table version (DOS quarter, setting) from an immutable snapshot
  -> PTP: binary search on packed (col1,col2) int64 keys + effective/deletion dates + modifier indicator
  -> MUE: binary search on code; MAI 1 per line, MAI 2/3 units summed per claim + DOS + code
  -> custom rules (compiled from the rule book) through the same matchers
  -> edits: claim, line, rule_id, table_version, partner line, plain-English explanation
  -> claims whose quarter is not loaded are parked and replayed (never dropped)
```

| Module | Purpose |
|---|---|
| `claimsieve/tables.py` | CMS-format PTP/MUE loaders, append-only code vocabulary, packed-key tables |
| `claimsieve/store.py` | Quarter-aware `TableStore`: immutable snapshots, lock-free reads, atomic hot swap |
| `claimsieve/engine.py` | Vectorised engine (numpy), explanations, parking |
| `claimsieve/reference.py` | Independent slow oracle + precision/recall |
| `claimsieve/rules.py` | Plain-language rule grammar, versioned rule book, conflict checks, impact simulation |
| `claimsieve/synth.py` | Synthetic NCCI-format tables with quarterly churn, claim stream, DE-SynPUF adapter |
| `data/golden/` | Hand-built expected-edit test set: tables, 32 claims with case notes, expected edits |

## Edit logic implemented

* **PTP**: same claim, same date of service, both codes present; edit active when
  `effective <= DOS < deletion`. Edit fires on the column-2 line.
  Modifier indicator **0**: never bypassed. **1**: bypassed when either line carries an
  NCCI-associated modifier (59, XE/XS/XP/XU, 25, 24, 57, 58, 78, 79, 27, 91, anatomic
  E1-E4, FA-F9, LT/RT, LC/LD/LM/RC/RI, TA-T9). **9**: not applicable, never fires.
* **MUE**: MAI **1** compares units on each line; MAI **2** and **3** sum units of the same
  code on the same date of service within the claim. Practitioner vs outpatient tables are
  chosen by the line's setting.
* **Temporal**: every line uses the table version of its own DOS quarter, independent of
  which quarters were loaded later. Rule IDs and table versions are on every output row.

Assumptions are listed in `DATA.md`.

## AI use disclosure

Code, tests and documentation were drafted with Anthropic Claude (AI coding assistant) and
reviewed by the team. The engine itself uses **no AI/LLM at runtime**: edits are deterministic
and every output row carries the NCCI rule ID and table version it came from. The rule editor
uses a deterministic controlled-English grammar, not an LLM, so a rule does exactly what its
sentence says.
