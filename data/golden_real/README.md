# Expected-edit set built from real CMS rows

40 claims (73 lines) and 21 expected edits (14 PTP, 7 MUE), built from the real Medicare NCCI
**practitioner** PTP and MUE files for **2026 Q4 (v323r0)** and **2027 Q1 (v330r0)**.

- `claims.csv`: one row per claim line; the first line of each claim has a `case_note` naming
  the scenario and the CMS source row it tests (code pair, effective date, modifier indicator,
  or MUE value and adjudication indicator).
- `expected_edits.csv`: every edit that must fire, with rule ID and the table version that
  must be used (`PTP-P-2026Q4`, `MUE-P-2027Q1`, ...).

Cases prefer the codes billed most often in the real DE-SynPUF stream (e.g. 99213, 97110,
98941). They cover:
- **Stable edits:** indicator 1 with no modifier, with 59 on the column-2 line, XU on the column-1 line, LT, and GA (not NCCI-associated); indicator 0 with 59 or XS; indicator 9; an edit deleted in 2004; reversed line order; different dates of service.
- **Changes between the quarters:** edits that end on 2026-12-31 (tested on that day and on 2027-01-04); edits new on 2027-01-01 (tested on a 2027 Q1 claim and a 2026 Q4 claim); MUE values that changed between the quarters.
- **MUE:** MAI 1 per line (over, at, and split across lines), MAI 2 and 3 summed per day (same day vs two days), and a code with no MUE.

Expected edits are derived by `claimsieve/real_golden.py`, which applies the published NCCI
rules to each case's own source rows with its own parser and rule check (no code shared with
the engine), and were checked by hand against the case notes.

The CMS files themselves are not in this repository (AMA CPT license); see the main README,
"Running on the real CMS files". Score the engine with:

```bash
python -m claimsieve evaluate --golden data/golden_real --golden-tables <cms_tables> --tables ""
CLAIMSIEVE_REAL_TABLES=<cms_tables> python -m pytest -q tests
```
