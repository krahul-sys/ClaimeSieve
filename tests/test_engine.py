import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from claimsieve.engine import Engine
from claimsieve.reference import edits_to_set, precision_recall, reference_edits
from claimsieve.rules import RuleBook, RuleParseError, check_rules, compile_rules, parse_rule, simulate
from claimsieve.store import TableStore
from claimsieve.synth import generate_claims, generate_tables, load_synpuf_carrier
from claimsieve.tables import read_cms_mue, read_cms_ptp, CodeVocab

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "golden"
DT = {"hcpcs": str, "modifiers": str, "setting": str}


@pytest.fixture(scope="module")
def golden():
    st = TableStore()
    st.load_all(GOLD / "tables")
    claims = pd.read_csv(GOLD / "claims.csv", dtype=DT)
    exp = pd.read_csv(GOLD / "expected_edits.csv")
    expected = set(zip(exp.claim_id, exp.line_no, exp.edit_type, exp.rule_id, exp.table_version))
    return st, claims, expected


def _run(st, claims, ids):
    return Engine(st).process(claims[claims.claim_id.isin(ids)])


def test_golden_precision_recall(golden):
    st, claims, expected = golden
    pr = precision_recall(edits_to_set(Engine(st).process(claims).edits), expected)
    assert pr["precision"] == 1.0 and pr["recall"] == 1.0


def test_reference_oracle_agrees_on_golden(golden):
    st, claims, expected = golden
    assert reference_edits(claims, st.snapshot(), st.vocab) == expected


@pytest.mark.parametrize("claim,expect_fire", [(1, True), (2, False), (3, False), (4, True), (30, False), (31, True)])
def test_modifier_indicator(golden, claim, expect_fire):
    st, claims, _ = golden
    assert (len(_run(st, claims, [claim]).edits) > 0) == expect_fire


@pytest.mark.parametrize("claim,expect_fire", [(5, True), (6, False), (7, False), (9, True), (33, True), (34, False), (35, True)])
def test_effective_and_deletion_dates(golden, claim, expect_fire):
    st, claims, _ = golden
    assert (len(_run(st, claims, [claim]).edits) > 0) == expect_fire


def test_temporal_q1_claim_uses_q1_table_after_q3_loaded(golden):
    st, claims, _ = golden
    e = _run(st, claims, [9, 12, 14]).edits
    assert set(e.table_version) == {"PTP-P-2025Q1", "PTP-P-2025Q3"}
    assert 14 not in set(e.claim_id)                         # Q3-only edit never applied to Q1 DOS
    assert e[e.claim_id == 9].table_version.item() == "PTP-P-2025Q1"
    assert e[e.claim_id == 12].table_version.item() == "PTP-P-2025Q3"


def test_mue_adjudication_indicators(golden):
    st, claims, _ = golden
    e = _run(st, claims, [20, 21, 22, 23, 24, 25, 26]).edits
    assert sorted(zip(e.claim_id, e.line_no)) == [(20, 1), (22, 1), (22, 2), (24, 1)]


def test_setting_specific_tables(golden):
    st, claims, _ = golden
    e = _run(st, claims, [17, 18, 19]).edits
    assert list(e.claim_id) == [19] and e.table_version.item() == "PTP-O-2025Q1"


def test_unloaded_quarter_is_parked_not_dropped(golden):
    st, claims, _ = golden
    r = _run(st, claims, [1, 32])
    assert set(r.parked.claim_id) == {32} and r.stats["processed_lines"] + r.stats["parked_lines"] == 4


def test_every_edit_is_explained(golden):
    st, claims, _ = golden
    e = Engine(st).process(claims).edits
    assert e.detail.str.len().min() > 20 and e.rule_id.notna().all() and e.table_version.str.len().min() > 0


def test_cms_loader_skips_header_lines():
    v = CodeVocab()
    t = read_cms_ptp(GOLD / "tables/2025Q3/ptp_practitioner.txt", "x", "P", v)
    assert len(t) == 7 and t.max_dup == 2
    m = read_cms_mue(GOLD / "tables/2025Q1/mue_practitioner.csv", "y", "P", v)
    assert sorted(m.mai.tolist()) == [1, 2, 3]


def test_hot_reload_swap_is_atomic(golden):
    st, claims, _ = golden
    snap_before = st.snapshot()
    gens = []

    def reader():
        for _ in range(200):
            s = st.snapshot()
            gens.append(s.generation)
            assert all(isinstance(k, tuple) for k in s.ptp)

    t = threading.Thread(target=reader)
    t.start()
    st.load_quarter(GOLD / "tables/2025Q3")      # reload while reading
    t.join()
    assert st.snapshot().generation == snap_before.generation + 1
    # old snapshot still usable and unchanged
    assert Engine(st).process(claims, snap_before).stats["edits"] == 19


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    generate_tables(root, ("2025Q1", "2025Q2"), {"P": 20_000, "O": 5_000})
    st = TableStore()
    st.load_all(root)
    vocab = np.asarray(st.vocab.snapshot(), dtype=object)
    keys = np.concatenate([t.keys for t in st.snapshot().ptp.values()])[:5000]
    claims = generate_claims(20_000, ("2025Q1", "2025Q2"), pair_pool=(vocab[keys >> 21], vocab[keys & ((1 << 21) - 1)]))
    return st, claims


def test_vectorised_engine_matches_oracle_on_synthetic(synthetic):
    st, claims = synthetic
    eng = edits_to_set(Engine(st).process(claims).edits)
    ref = reference_edits(claims, st.snapshot(), st.vocab)
    assert len(ref) > 100 and eng == ref


def test_rule_parser():
    r = parse_rule("Do not allow 97140 with 97530 on the same day unless modifier 59 or XU effective 2025-07-01")
    assert (r.kind, r.col1, r.col2, r.bypass_mods, r.effective) == ("PAIR", "97530", "97140", ["59", "XU"], "2025-07-01")
    r = parse_rule("Limit 97110 to 4 units per day")
    assert (r.kind, r.code, r.limit, r.per) == ("LIMIT", "97110", 4, "day")
    r = parse_rule("No more than 2 units of J1100 per line until 2025-12-31")
    assert (r.code, r.limit, r.per, r.end) == ("J1100", 2, "line", "2025-12-31")
    with pytest.raises(RuleParseError):
        parse_rule("please make 97110 cheaper")


def test_rule_conflicts_and_versioning(tmp_path):
    book = RuleBook(tmp_path / "rb.json")
    book.add("Deny 22222 with 11111 unless modifier 59")
    book.add("Deny 22222 with 11111 unless modifier XU")
    book.add("Deny 11111 with 22222")
    book.add("Limit M1111 to 2 units per day")
    book.add("Limit M1111 to 3 units per day")
    codes = {f.code for f in check_rules(book.rules())}
    assert {"CONFLICTING_BYPASS", "MUTUAL_EXCLUSION", "CONFLICTING_LIMIT"} <= codes
    assert book.version_no == 5 and len(RuleBook(tmp_path / "rb.json").rules()) == 5
    book.retire("R-0002")
    assert "CONFLICTING_BYPASS" not in {f.code for f in check_rules(book.rules())}
    assert book.diff(5, 6)["changed"]


def test_custom_rules_fire_and_bypass(golden, tmp_path):
    st, claims, _ = golden
    book = RuleBook(tmp_path / "rb.json")
    book.add("Deny 44444 with 11111 unless modifier 59")
    book.add("Limit 11111 to 0 units per line effective 2025-08-01")
    cr = compile_rules(book.rules(), st.vocab, "CUSTOM-v2")
    e = Engine(st, cr).process(claims[claims.claim_id.isin([29, 27, 1])]).edits
    custom = e[e.edit_type.str.startswith("CUSTOM")]
    assert set(zip(custom.claim_id, custom.rule_id)) == {(29, "R-0001"), (27, "R-0002")}


def test_simulation_reports_impact(golden, tmp_path):
    st, claims, _ = golden
    book = RuleBook(tmp_path / "rb.json")
    rep = simulate(book, "Deny 22222 with 11111", st, claims)
    assert rep["lines_flagged"] > 0 and rep["lines_already_flagged_by_ncci"] > 0
    assert any(f["code"] == "REDUNDANT_WITH_NCCI" for f in rep["findings"])


def test_synpuf_adapter(tmp_path):
    p = tmp_path / "carrier.csv"
    cols = ["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT"] + [f"HCPCS_CD_{i}" for i in range(1, 14)] \
        + [f"LINE_NCH_PMT_AMT_{i}" for i in range(1, 14)]
    row1 = ["00013D2EFD8E45D1", "887733065110120", "20080312", "20080312", "11111", "22222"] + [""] * 11 + ["50", "20"] + [""] * 11
    row2 = ["00016F745862898F", "887213386627213", "20090715", "20090715", "M1111"] + [""] * 12 + ["10"] + [""] * 12
    pd.DataFrame([row1, row2], columns=cols).to_csv(p, index=False)
    lines = load_synpuf_carrier(p)
    assert len(lines) == 3
    assert str(lines.dos.min())[:10] == "2025-03-12"   # 2008 shifted +17y, quarter preserved
    assert set(lines.hcpcs) == {"11111", "22222", "M1111"}


def test_loader_handles_real_cms_layouts(tmp_path):
    """Real CMS files: PTP split into part files with a multi-line column header, and an MUE
    CSV that opens with a quoted notice spanning several lines (a row-based skip drops data)."""
    q = tmp_path / "2026Q4"
    q.mkdir()
    hdr = ("Notice line.\t\t\t\t\t\t\nColumn1/Column2 Edits\t\t\t\t\t\t\n"
           "Column 1\tColumn 2\t*=in existence\tEffective\tDeletion\tModifier\tPTP Edit Rationale\n"
           "\t\tprior to 1996\tDate\tDate\t0=not allowed\t\n\t\t\t\t*=no data\t1=allowed\t\n"
           "\t\t\t\t\t9=not applicable\t\n")
    (q / "ptp_practitioner_f1.TXT").write_text(hdr + "11111\t22222\t\t20200101\t*\t1\tFixture\n")
    (q / "ptp_practitioner_f2.txt").write_text(hdr + "33333\t44444\t*\t19960101\t20261231\t0\tFixture\n")
    (q / "mue_practitioner.csv").write_text(
        '"Notice, first line.\n\nThird line of the same quoted cell.\n\nLast line."\n'
        '"HCPCS/\nCPT Code",Practitioner Services MUE Values,MUE Adjudication Indicator,MUE Rationale\n'
        "M1111,2,1 Line Edit,Fixture\nM2222,3,2 Date of Service Edit: Policy,Fixture\n")
    st = TableStore()
    st.load_quarter(q)
    snap = st.snapshot()
    ptp = snap.ptp[(snap_q := list(snap.ptp)[0][0], "P")]
    mue = snap.mue[(snap_q, "P")]
    assert len(ptp) == 2 and len(mue) == 2
    assert set(st.vocab.decode(mue.codes)) == {"M1111", "M2222"}
    claims = pd.DataFrame({"claim_id": [1, 1, 2, 2], "line_no": [1, 2, 1, 2], "bene_id": 1,
                           "dos": ["2026-12-31", "2026-12-31", "2026-11-02", "2026-11-02"],
                           "hcpcs": ["33333", "44444", "M1111", "M2222"], "modifiers": ["", "59", "", ""],
                           "units": [1, 1, 3, 2], "setting": "P"})
    e = Engine(st).process(claims).edits
    # deletion date 2026-12-31 is the last day the edit applies; indicator 0 ignores 59
    assert set(zip(e.claim_id, e.line_no, e.rule_id)) == {(1, 2, "PTP:33333-44444"), (2, 1, "MUE:M1111")}


REAL_TABLES = os.environ.get("CLAIMSIEVE_REAL_TABLES", "")


@pytest.mark.skipif(not (REAL_TABLES and Path(REAL_TABLES, "2027Q1").is_dir()),
                    reason="set CLAIMSIEVE_REAL_TABLES to a folder with the CMS 2026Q4 and 2027Q1 files")
def test_real_cms_expected_edit_set():
    """40 cases built from real CMS PTP/MUE rows (data/golden_real), scored on the real tables."""
    st = TableStore()
    st.load_all(REAL_TABLES)
    claims = pd.read_csv(ROOT / "data/golden_real/claims.csv", dtype=DT)
    exp = pd.read_csv(ROOT / "data/golden_real/expected_edits.csv", dtype=str)
    expected = set(zip(exp.claim_id.astype(int), exp.line_no.astype(int), exp.edit_type, exp.rule_id, exp.table_version))
    got = edits_to_set(Engine(st).process(claims).edits)
    assert got == expected
