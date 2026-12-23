# Data sourcing, synthetic fields and assumptions

No organiser data is provided, so the team owns every dataset below. All of it is public or
synthetic; there is no PHI.

## 1. NCCI tables

| Source | Use | Status in this repo |
|---|---|---|
| CMS NCCI PTP quarterly files (practitioner, hospital outpatient) | PTP edits with effective date, deletion date, modifier indicator | Loader supports the CMS layout directly (`tables.read_cms_ptp`). Files sit behind a CMS/AMA license click-through, so they are **not redistributed**; drop them into `data/tables/<YYYYQn>/`. |
| CMS MUE quarterly files (practitioner, outpatient, DME) | MUE value + adjudication indicator | `tables.read_cms_mue`, same layout as CMS (MAI parsed from text such as "2 Date of Service Edit: Policy"). |
| **Synthetic NCCI-format tables** (`python -m claimsieve gen-data`) | Benchmark + hot-reload + oracle tests at realistic scale | 4 quarters (2025Q1-Q4), ~1.0-1.1M practitioner + ~0.33-0.37M outpatient PTP rows per quarter, 4,200 MUE codes. Quarter-to-quarter churn: ~2% edits deleted mid-quarter, ~1% modifier-indicator flips (old row closed, new row opened), ~3% new edits, ~2% MUE value changes. Header line says "SYNTHETIC ... NOT CMS data". |

Only code numbers are used. No AMA CPT descriptors and no proprietary criteria are read,
stored or reproduced.

## 2. Claim stream

* **DE-SynPUF carrier claims** (2008-2010): `synth.load_synpuf_carrier()` flattens
  `HCPCS_CD_1..13` into one row per line and carries `LINE_NCH_PMT_AMT_n` as `allowed_amt`.
* **Date mapping**: SynPUF dates are shifted by a fixed **+17 years** (2008Q1 -> 2025Q1),
  which preserves the quarter-of-year and the relative spacing of claims, so every line lands
  in a quarter that has NCCI tables loaded.
* **Synthetic fields** (SynPUF has none of these): `modifiers` (82% none; 59, XU, XS, 25,
  LT/RT, XS|LT, GA, 76, 91, 26 at small seeded rates), `units` (85% = 1, otherwise 2-12),
  `setting` (P practitioner / O outpatient). Each output row carries a `synthetic_fields`
  column naming what was synthesised.
* **Synthetic 1M-line stream** (`synth.generate_claims`) uses the same post-flattening schema,
  1-13 lines per claim (Poisson), Zipf-like code popularity, 8% of lines on the next day, and
  25% of multi-line claims receive one real table pair so PTP edits fire at a visible rate.
  All generators are seeded and re-runnable.

## 3. Expected-edit test set (`data/golden/`)

Hand-built, independent of the engine: two quarters of NCCI-format tables (2025Q1, 2025Q3,
practitioner + outpatient) and 32 claims, each with a `case_note` explaining the scenario:
basic fire, bypass by 59 / XU / LT on either line, indicator 0 not bypassable, indicator 9,
pre-effective and post-deletion dates, indicator change between quarters, Q3-only edit vs Q1
claim, reversed line order, different DOS, outpatient vs practitioner tables, MAI 1 / 2 / 3,
MUE change between quarters, unknown codes, multi-edit claim, non-NCCI modifier (GA), and a
claim in an unloaded quarter (must be parked). `expected_edits.csv` lists the 17 edits that
must fire, with rule ID and table version.

A second check runs the vectorised engine against `reference.py`, a deliberately simple
loop-per-claim implementation written separately, on 30k synthetic lines.

## 4. Assumptions (configurable, stated for the judges)

1. PTP edit active when `effective_date <= DOS < deletion_date`.
2. Modifier indicator 1 is bypassed when an NCCI-associated modifier is on either line of the pair.
3. PTP and MUE DOS edits are evaluated within a claim (same claim, same DOS), as in claims
   processing; cross-claim same-day checks are a planned extension.
4. Practitioner vs outpatient table chosen by the line's `setting`.
5. A claim with any line in a quarter whose tables are not loaded is parked as a unit and
   replayed after the reload, so partial adjudication never happens.
