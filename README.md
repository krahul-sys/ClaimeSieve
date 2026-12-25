# ClaimSieve: a time-aware, high-throughput NCCI rules engine

Payment Integrity Hackathon 2026, **Problem Statement 3: High-Throughput Rules Engine**.

**Repository:** https://github.com/krahul-sys/ClaimeSieve
**Round 1 deck:** [`docs/ClaimSieve_Round1.pptx`](docs/ClaimSieve_Round1.pptx)

ClaimSieve applies CMS NCCI Procedure-to-Procedure (PTP) and Medically Unlikely Edit (MUE)
tables to a stream of claim lines, picks the right quarterly table version for every line by
**date of service**, hot-reloads a new quarter while claims keep flowing, and explains every
edit it fires. A rule editor lets analysts write custom rules in plain English, version them,
detect conflicts and simulate their impact before go-live.

### For reviewers: check it in a few minutes

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # 30 tests in ~5 s (the real-data test skips without the CMS files)
python -m claimsieve evaluate --tables "" # hand-built answer key: precision / recall -> results/evaluation.json
python -m claimsieve gen-data             # synthetic NCCI-format tables + 1M claim lines (~1-2 min)
python -m claimsieve bench                # 1M-line benchmark -> results/benchmark.json
```

Real-data results are already in `results/real_*.json`. "Running on the real CMS files"
below shows how to reproduce them.

## Results on real CMS data (see `results/real_*.json`)

Real Medicare NCCI practitioner tables for **2026 Q4 (v323r0) and 2027 Q1 (v330r0)**,
5,279,501 PTP rows and 30,487 MUE rows, and **1,000,000 real DE-SynPUF carrier claim lines**
(Sample 1, files 1A + 1B). Measured on a 2 vCPU cloud sandbox, Python 3.13.

| Requirement | Result |
|---|---|
| 1M claim lines < 60 s | **1.47 s engine / 2.41 s incl. CSV read** (~680k lines/s); 1,693,606 line pairs checked |
| Edit accuracy: expected-edit set built from real CMS rows (40 cases) | **precision 1.00, recall 1.00**: 21/21 expected edits (PTP 14/14, MUE 7/7), 0 false positives |
| Cross-check vs. independent slow implementation (30k real lines) | **6,422 / 6,422 edits identical** |
| Hot reload under load | 2027Q1 (2.64M rows) loaded while claims arrived at 50k lines/s: parsed in 8.7 s off the hot path, swapped in **0.02 ms**; 9 batches processed during the load, 8 after it; **0 dropped lines** (1,000,000 in, 1,000,000 processed); result identical to a one-shot run |
| Temporal correctness | **0 edits** used another quarter's table; 309,440 lines dated 2027Q1 that arrived before the reload were parked and replayed 0.4 s after the swap |

Edits fired on the real stream: 68,474 PTP and 156,233 MUE. The PTP count comes from real
code combinations on DE-SynPUF claims. The MUE count is driven by **synthetic units**
(DE-SynPUF has none; 15% of lines get 2-4 units), so it says nothing about real billing.

### What the real files caught

Running on real files found two bugs that synthetic data in our own format could not:

1. **Deletion dates are inclusive.** In the real files, almost all deletion dates fall on
   quarter ends (774k on 31 December alone), and where an edit is replaced, the new row
   starts the day after the old row's deletion date. The deletion date is the *last day an edit applies*.
   ClaimSieve now uses `effective <= DOS <= deletion` (it used `< deletion`).
2. **MUE header parsing.** Real MUE CSVs open with a quoted copyright block spanning several
   lines. Skipping header rows by parsed CSV row dropped the first 7 of 15,275 MUE rows
   (including `0001U`). The loader now skips by physical line, and PTP tables split into
   part files (`f1`-`f4`) load as one table. Row counts now match the CMS page exactly.

## Results on synthetic data (see `results/benchmark.json`, `hot_reload.json`, `evaluation.json`)

| Requirement | Result |
|---|---|
| 1M claim lines < 60 s | **1.65 s engine / 2.53 s incl. CSV read**, 4 quarters + 5.66M PTP rows loaded |
| Edit accuracy (hand-built golden set, 35 cases) | **precision 1.00, recall 1.00** (19/19 expected edits) |
| Cross-check vs. independent slow implementation (30k lines) | **4,407 / 4,407 edits identical** |
| Hot reload under load | 0 dropped lines, identical to a one-shot run, 0 wrong-quarter edits |
| Tests | 30 automated tests (`pytest`; the real-data test runs when the CMS files are present); **95% line coverage on the core modules** (engine 97%, loaders 97%, rule editor 91%), 63% overall including the CLI wrapper and the answer-key builder |

## Quick start

```bash
git clone https://github.com/krahul-sys/ClaimeSieve.git
cd ClaimeSieve
pip install -r requirements.txt
python -m pytest -q tests                      # 30 tests, ~5 s
python -m claimsieve evaluate --tables ""      # golden-set precision/recall only (no generated data needed)

python -m claimsieve gen-data                  # synthetic NCCI-format tables (4 quarters) + 1M claim lines (~1 min)
python -m claimsieve bench                     # 1M-line throughput benchmark -> results/benchmark.json
python -m claimsieve hot-reload --rate 50000   # reload a quarter mid-stream  -> results/hot_reload.json
python -m claimsieve evaluate                  # golden set + oracle cross-check -> results/evaluation.json
python -m claimsieve run                       # write results/edits.csv (one row per fired edit, with explanation)
```

## Running on the real CMS files

The CMS files are not redistributed here: the NCCI PTP files sit behind the AMA CPT license
page on cms.gov. Download them yourself, then:

1. From the Medicare NCCI PTP page, the four **Practitioner PTP Edits** zips for each
   quarter (`...-ccipra-v323r0-f1..f4.zip` for 2026 Q4, `...-ccipra-v330r0-f1..f4.zip` for
   2027 Q1). From the MUE page and MUE archive, the **Practitioner Services MUE Table** for
   each quarter. From the DE-SynPUF Sample 1 page, **Carrier Claims 1 and 2**.
2. Put each quarter's files in one folder, named `ptp_practitioner_f1.txt` ...
   `ptp_practitioner_f4.txt` (the `.txt` inside each PTP zip) and `mue_practitioner.csv`:

```
cms_tables/2026Q4/ptp_practitioner_f1.txt ... _f4.txt, mue_practitioner.csv
cms_tables/2027Q1/ptp_practitioner_f1.txt ... _f4.txt, mue_practitioner.csv
```

3. Run:

```bash
python -m claimsieve synpuf DE1_0_2008_to_2010_Carrier_Claims_Sample_1A.zip \
       DE1_0_2008_to_2010_Carrier_Claims_Sample_1B.zip --out data/real/claims_synpuf.csv
python -m claimsieve bench --tables cms_tables --claims data/real/claims_synpuf.csv --out results/real_benchmark.json
python -m claimsieve hot-reload --tables cms_tables --claims data/real/claims_synpuf.csv --rate 50000 \
       --out results/real_hot_reload.json
python -m claimsieve evaluate --golden data/golden_real --golden-tables cms_tables \
       --tables cms_tables --claims data/real/claims_synpuf.csv --out results/real_evaluation.json
CLAIMSIEVE_REAL_TABLES=cms_tables python -m pytest -q tests
```

`synpuf` keeps claims dated 2009-10-01 to 2010-03-31 and shifts them +17 years onto
2026 Q4 / 2027 Q1. `real-golden --tables cms_tables --claims data/real/claims_synpuf.csv`
rebuilds the real expected-edit set (see `data/golden_real/README.md`).

## Rule editor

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
| `claimsieve/tables.py` | CMS PTP/MUE loaders (real file layouts, part files), append-only code vocabulary, packed-key tables |
| `claimsieve/store.py` | Quarter-aware `TableStore`: immutable snapshots, lock-free reads, atomic hot swap |
| `claimsieve/engine.py` | Vectorised engine (numpy), explanations, parking |
| `claimsieve/reference.py` | Independent slow oracle + precision/recall |
| `claimsieve/real_golden.py` | Builds the expected-edit set from real CMS rows with its own parser and rule check |
| `claimsieve/rules.py` | Plain-language rule grammar, versioned rule book, conflict checks, impact simulation |
| `claimsieve/synth.py` | Synthetic NCCI-format tables with quarterly churn, claim stream, streaming DE-SynPUF adapter |
| `data/golden/` | Hand-built expected-edit set: fixture tables, 35 claims with case notes, 19 expected edits |
| `data/golden_real/` | Expected-edit set from real CMS rows: 40 claims with case notes, 21 expected edits |

## Edit logic implemented

* **PTP**: same claim, same date of service, both codes present; edit active when
  `effective <= DOS <= deletion` (the deletion date is the last day it applies). Edit fires
  on the column-2 line. Modifier indicator **0**: never bypassed. **1**: bypassed when
  either line carries an NCCI-associated modifier (59, XE/XS/XP/XU, 25, 24, 57, 58, 78, 79,
  27, 91, anatomic E1-E4, FA-F9, LT/RT, LC/LD/LM/RC/RI, TA-T9). **9**: not applicable,
  never fires.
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
