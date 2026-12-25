# Data sourcing, synthetic fields and assumptions

No organiser data is provided, so the team owns every dataset below. All of it is public or
synthetic; there is no PHI.

## 1. NCCI tables

| Source | Use | Status in this repo |
|---|---|---|
| **CMS Medicare NCCI PTP files, practitioner**: 2026 Q4 (v323r0, 2,637,645 rows) and 2027 Q1 (v330r0, 2,641,856 rows), each split by CMS into 4 part files | PTP edits with effective date, deletion date, modifier indicator | Used for the real-data run. Loaded directly by `tables.read_cms_ptp` (part files f1-f4 combine into one table; row counts match the CMS page exactly). The files sit behind the AMA CPT license page on cms.gov, so they are **not redistributed**: see README, "Running on the real CMS files". |
| **CMS Medicare NCCI MUE tables, practitioner**: 2026 Q4 (15,212 codes) and 2027 Q1 (15,275 codes) | MUE value + adjudication indicator | Used for the real-data run, loaded by `tables.read_cms_mue` (MAI parsed from text such as "2 Date of Service Edit: Policy"). |
| Hospital outpatient PTP and MUE files | Same layout | Supported by the loader (`ptp_outpatient*`, `mue_outpatient.csv`), not used in the real-data run, because DE-SynPUF carrier claims are practitioner claims. |
| **Synthetic NCCI-format tables** (`python -m claimsieve gen-data`) | Benchmark, hot-reload and oracle tests without the licensed files | 4 quarters (2025Q1-Q4), ~1.0-1.1M practitioner + ~0.33-0.37M outpatient PTP rows per quarter, 4,200 MUE codes. Quarter-to-quarter churn: ~2% edits deleted mid-quarter, ~1% modifier-indicator flips (old row ends the day before the new row starts), ~3% new edits, ~2% MUE value changes. Header line says "SYNTHETIC ... NOT CMS data". |

What changed between the two real quarters (rows matched on code pair and effective date,
excluding 522 ambiguous historical rows): 4,211 edits are new in 2027 Q1 (all effective
2027-01-01), 9,085 edits that were active in 2026 Q4 end on 2026-12-31, 9 practitioner MUE values changed (all MAI 2 or 3), and no active
edit changed its modifier indicator.

Only code numbers are used. No AMA CPT descriptors and no proprietary criteria are read,
stored or reproduced.

## 2. Claim stream

* **DE-SynPUF carrier claims, Sample 1, files 1A and 1B** (2008-2010), flattened by
  `python -m claimsieve synpuf` (`synth.load_synpuf_carrier()`, streamed in chunks):
  `HCPCS_CD_1..13` become one row per line, `LINE_NCH_PMT_AMT_n` becomes `allowed_amt`, and
  each line takes its claim's `CLM_FROM_DT` as date of service.
* **Date mapping**: claims dated **2009-10-01 to 2010-03-31** are kept and shifted by a fixed
  **+17 years**, onto **2026 Q4 and 2027 Q1**, the two quarters whose real tables are loaded.
  The shift preserves quarter-of-year and the spacing between claims.
* **Real run**: 1,000,000 lines, 528,109 claims, 53,858 beneficiaries, 5,415 distinct HCPCS
  codes; 522,919 lines in 2026 Q4 and 477,081 in 2027 Q1 (`results/real_synpuf_extract.json`).
  DE-SynPUF codes come from 2008-2010 coding, so some no longer exist in current tables.
* **Synthetic fields** (DE-SynPUF has none of these): `modifiers` (82% none; 59, XU, XS, 25,
  LT/RT, XS|LT, GA, 76, 91, 26 at small seeded rates), `units` (85% = 1, otherwise 2-4 for
  DE-SynPUF lines, 2-12 for the synthetic stream), `setting` (P for all DE-SynPUF carrier
  lines). Every row carries a `synthetic_fields` column naming what was synthesised. MUE edit
  counts on DE-SynPUF reflect these synthetic units, not real billing.
* **Synthetic 1M-line stream** (`synth.generate_claims`) uses the same post-flattening schema,
  1-13 lines per claim (Poisson), Zipf-like code popularity, 8% of lines on the next day, and
  25% of multi-line claims receive one real table pair so PTP edits fire at a visible rate.
  All generators are seeded and re-runnable.

## 3. Expected-edit test sets

**`data/golden/` (hand-built, fixture tables).** Two quarters of NCCI-format tables (2025Q1,
2025Q3, practitioner + outpatient) and 35 claims, each with a `case_note`:
- **Modifiers:** basic fire; bypass by 59 / XU / LT on either line; indicator 0 not bypassable; indicator 9; non-NCCI modifier (GA).
- **Dates:** pre-effective and post-deletion dates, plus the boundary days (DOS equal to the effective date and to the deletion date, and the day after); indicator change between quarters; Q3-only edit vs Q1 claim.
- **Claim shape:** reversed line order; different DOS; multi-edit claim; unknown codes.
- **Tables:** outpatient vs practitioner; MAI 1 / 2 / 3; MUE change between quarters; a claim in an unloaded quarter (must be parked).

`expected_edits.csv` lists the 19 edits that must fire, with rule ID and table version.

**`data/golden_real/` (built from real CMS rows).** 40 claims on the most-billed codes in
the real DE-SynPUF stream:
- **Stable edits:** indicator 1 with and without bypass modifiers, indicator 0, indicator 9, an old deleted edit, reversed lines, different DOS.
- **Changes between the quarters:** edits ending 2026-12-31 (tested on that day and after), edits new in 2027 Q1 (tested on both sides of the boundary), MUE values that changed between the quarters.
- **MUE:** MAI 1 / 2 / 3 at the real MUE values, and a code with no MUE.

The 21 expected edits are derived by `claimsieve/real_golden.py`, which applies the
published NCCI rules to each case's own source rows with its own parser and rule check
(no code shared with the engine). Every expected edit was also checked by hand against its
case note.

**Oracle cross-check.** The vectorised engine is also compared with `reference.py`, a
deliberately simple loop-per-claim implementation written separately, on 30k synthetic lines
and on 30k real DE-SynPUF lines with the real tables.

## 4. Assumptions (configurable, stated for the judges)

1. A PTP edit applies when `effective_date <= DOS <= deletion_date`: the deletion date is the
   **last day** the edit applies. Checked on the real files: almost all deletion dates fall on
   quarter ends (774k on 31 December alone), and where an edit is replaced the new row starts
   the day after the old row's deletion date.
2. Modifier indicator 1 is bypassed when an NCCI-associated modifier is on either line of the pair.
3. PTP and MUE DOS edits are evaluated within a claim (same claim, same DOS), as in claims
   processing; cross-claim same-day checks are a planned extension.
4. Practitioner vs outpatient table chosen by the line's `setting`.
5. A claim with any line in a quarter whose tables are not loaded is parked as a unit and
   replayed after the reload, so partial adjudication never happens.
6. Each claim line uses the table for its own date-of-service quarter, even when a later
   quarter's file changed that edit retroactively (as the problem statement requires).
