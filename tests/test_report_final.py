"""The final matched benchmark's two table sets (``src/report_final.py``), and every older report
written exactly as before.

* one report command over a final-benchmark run writes ``three_class_version/`` and ``complete_version/``
  (T1-T11 each, except T6 and T8) and a top-level ``T9.md``; the three-class set holds only the three-class
  version's statements, the complete set every statement, CAP included;
* the complete set's T5 is a two by two and the abstention check per section, with no two by three;
  the three-class set's T5 keeps its 3x3;
* no score is named by a scope code, every breakdown carries each label's precision / recall / F1 with its
  count, the nine length groups are printed (the thin ones flagged), the domain gap is marked main or
  exploratory, and the mirrored pilot's run-to-run SD is shown once;
* a merge of a final-benchmark file with another item file is refused;
* an older report regenerates byte for byte (the committed plain-Sonnet-5.5 mirror report), and the new path
  never triggers on any older item file.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

from src import report as REP
from src import report_final as RF
from src.final_benchmark import is_final_benchmark_file
from src.paths import (BANDMATCHED_ARM_ITEMS, BANDMATCHED_EQUALBANDS_ARM_ITEMS, FINAL_BENCHMARK_ITEMS,
                       MATCHED_ARM_ITEMS)

REPO = Path(__file__).resolve().parents[1]
#: the plain detector's run: the lenient + list prompt (AN), not the original prompt (A)
RUN_IDS = {"scientific": "20991231T000000Z_condAN_effort_high", "general": "20991231T000001Z_condAN_effort_high"}


def _predictions(tmp_path: Path, seed: int = 7) -> list[tuple[Path, Path]]:
    rng = random.Random(seed)
    sources = []
    for arm, items in FINAL_BENCHMARK_ITEMS.items():
        path = tmp_path / "pred" / f"predictions_{RUN_IDS[arm]}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for line in items.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                pred = rng.choice(["supported", "supported", "contradicted", "not_mentioned"])
                fh.write(json.dumps({"item_id": item["item_id"], "pred_3class": pred, "parse_status": "tool_call"}) + "\n")
        sources.append((items, path))
    return sources


def _manifests(tmp_path: Path) -> Path:
    folder = tmp_path / "manifest"
    folder.mkdir(exist_ok=True)
    for arm, rid in RUN_IDS.items():
        (folder / f"{rid}.json").write_text(json.dumps({
            "run_id": rid, "model_key": "claude-sonnet-5-5-cc", "prompt_condition": "AN", "sub_condition": "effort_high",
            "detector": "direct", "items_path": str(FINAL_BENCHMARK_ITEMS[arm]), "provider_api": "claude_cli"}),
            encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final_report")
    return REP.build_all_tables(sources=_predictions(tmp), tables_dir=tmp / "tables",
                                manifest_dir=_manifests(tmp), resamples=30)


def _read(written: dict, key: str) -> str:
    return written[key].read_text(encoding="utf-8")


#: Every table a final report writes into each version folder: T1-T11 without T6 and T8, unrenumbered.
FINAL_SET: tuple[str, ...] = tuple(f"T{n}" for n in range(1, 12) if n not in (6, 8))


def test_both_sets_and_the_top_level_t9_are_written(written):
    for folder in RF.SET_DIRS.values():
        for name in FINAL_SET:
            assert written[f"{folder}/{name}"].is_file()
    assert written["T9"].name == "T9.md" and written["T9"].parent.name == "tables"
    assert RUN_IDS["scientific"] in _read(written, "T9")


def test_no_t6_or_t8_is_written_in_either_version_folder(written):
    """Prompt sensitivity (T6) and reasoning effort (T8) can never be computed on the final benchmark, so
    neither set carries their stubs, and the other tables keep their numbers."""
    tables = written["T9"].parent
    assert not any(key.endswith(("/T6", "/T8")) for key in written)
    for folder in RF.SET_DIRS.values():
        assert not (tables / folder / "T6.md").exists(), folder
        assert not (tables / folder / "T8.md").exists(), folder
        assert sorted(p.stem for p in (tables / folder).glob("T*.md")) == sorted(FINAL_SET), folder
    assert sorted(p.name for p in tables.glob("T*.md")) == ["T9.md"]


def test_each_set_holds_its_versions_statements(written):
    three = _read(written, "three_class_version/T1")
    complete = _read(written, "complete_version/T1")
    assert "1,832 scientific and 1,882 general" in three and "CAP English" not in three
    assert "1,956 scientific (CAP's 124 answers included) and 2,009 general" in complete
    assert "| CAP English |" in complete


def test_no_score_is_named_by_a_scope_code(written):
    for key, path in written.items():
        text = path.read_text(encoding="utf-8")
        body = text.split("## Parse failures")[0] if key.endswith("T9") else text
        assert not re.search(r"\bS[123]\b", body), key


def test_every_breakdown_carries_each_labels_scores(written):
    header = ("| group | label | statements | said | label rate [95% CI] | precision [95% CI] | recall [95% CI] | "
              "F1 [95% CI] | note |")
    assert "| " + " | ".join(RF.LABEL_ROWS_HEADERS) + " |" == header
    for key in ("three_class_version/T1", "complete_version/T1", "three_class_version/T10",
                "complete_version/T10", "three_class_version/T7", "complete_version/T7"):
        assert header in _read(written, key), key


_INTERVAL = r"-?\d\.\d{3} \[-?\d\.\d{3}, -?\d\.\d{3}\]"
_PCT_INTERVAL = r"\d+\.\d% \[\d+\.\d%, \d+\.\d%\]"


def test_every_score_has_its_interval(written):
    """Balanced accuracy, macro-F1 and accuracy per arm, each label's label rate / precision / recall / F1, the
    nine length groups, and T1's domain gap in macro-F1 and accuracy beside balanced accuracy's."""
    for key in ("three_class_version/T1", "complete_version/T1", "three_class_version/T7", "complete_version/T7"):
        text = _read(written, key)
        assert "| balanced accuracy [95% CI] | macro-F1 [95% CI] | accuracy [95% CI] |" in text, key
        arm_rows = [line for line in text.splitlines() if line.startswith(("| scientific |", "| general |"))
                    and "%" in line and "[" in line and "| supported |" not in line]
        assert arm_rows or key.endswith("T7"), key
        for line in arm_rows:
            assert len(re.findall(_INTERVAL, line)) >= 2 and re.search(_PCT_INTERVAL, line), (key, line)
        label_lines = [line for line in text.splitlines() if re.match(r"\| [^|]+ \| (supported|contradicted|not "
                                                                       r"mentioned|unsupported) \| \d+ \| \d+ \|", line)]
        assert label_lines, key
        assert any(len(re.findall(_INTERVAL.replace(r"\d{3}", r"\d{2,3}"), line)) == 4 for line in label_lines), key
    for key in ("three_class_version/T1", "complete_version/T1"):
        gap = _read(written, key).split("## The domain gap", 1)[1].split("## Base rates", 1)[0]
        assert re.search(r"macro-F1 [+-]\d\.\d{3} \[[+-]\d\.\d{3}, [+-]\d\.\d{3}\]", gap), key
        assert re.search(r"accuracy [+-]\d+\.\d points \[[+-]\d+\.\d, [+-]\d+\.\d\]", gap), key
    for key in ("three_class_version/T10", "complete_version/T10"):
        text = _read(written, key)
        assert "| balanced accuracy [95% CI] | macro-F1 [95% CI] | accuracy [95% CI] | missing | note |" in text, key
        assert re.search(r"\| `1K-2.5K` \| \d+ \|.*" + _INTERVAL, text), key


def test_cap_lengths_are_said_to_be_the_markdowns(written):
    """A CAP answer's length is its paper's markdown length, and T10 no longer calls it "an earlier
    plain-text extraction"."""
    text = _read(written, "complete_version/T10")
    assert "paper's markdown text, the text the detector reads" in text
    assert "plain-text extraction" not in text


def test_the_nine_length_groups_are_printed_and_the_thin_ones_flagged(written):
    for key in ("three_class_version/T10", "complete_version/T10"):
        text = _read(written, key)
        for step in RF.STEPS:
            assert f"| `{step}` |" in text, (key, step)
    complete = _read(written, "complete_version/T10")
    assert re.search(r"\| `>=80K` \| 1 \|.*few statements", complete)
    three = _read(written, "three_class_version/T10")
    assert re.search(r"\| `>=80K` \| 0 \|.*empty", three)   # its one scientific row was a CAP answer


def test_the_complete_set_shows_what_cap_was_called(written):
    t5 = _read(written, "complete_version/T5")
    cap = t5.split("## CAP English", 1)[1]
    assert "| gold unsupported |" in cap and "| unsupported |" in cap
    assert "in the **three-class version's** set only" in _read(written, "complete_version/T3")


def test_the_complete_t5_has_no_two_by_three_and_the_three_class_t5_keeps_its_3x3(written):
    """The complete set's T5 is the two by two plus the abstention check in every section (each arm and
    each source part, CAP included); the contradicted / not mentioned split is the three-class set's 3x3."""
    from src import final_benchmark as FB

    two_by_two = "|  | said supported | said unsupported | statements |"
    abstention = "|  | gold share | said share | said / gold |"
    complete = _read(written, "complete_version/T5")
    assert "said contradicted" not in complete and "said not mentioned" not in complete
    assert "Two by three" not in complete
    parts = {json.loads(line)["strata"]["arm_source"] for items in FINAL_BENCHMARK_ITEMS.values()
             for line in items.read_text(encoding="utf-8").splitlines()}
    sections = complete.split("\n## ")[1:]
    assert [s.splitlines()[0] for s in sections] == [
        "scientific arm", "general arm", *(FB.SOURCE_PARTS[p][0] for p in FB.SOURCE_PARTS if p in parts)]
    assert "CAP English" in [s.splitlines()[0] for s in sections]
    for section in sections:
        head = section.splitlines()[0]
        assert section.count(two_by_two) == 1 and section.count(abstention) == 1, head
        # those two tables and nothing else: two separator lines in the section
        assert sum(line.startswith("|---") for line in section.splitlines()) == 2, head
    three = _read(written, "three_class_version/T5")
    assert "|  | said supported | said contradicted | said not mentioned | statements |" in three
    for gold in ("supported", "contradicted", "not mentioned"):
        assert f"| gold {gold} |" in three
    assert "## CAP English" not in three


def test_the_domain_gap_is_exploratory_on_the_full_benchmark_and_the_pilot_sd_is_shown(written):
    """The paper reports the big pilot, so a report written on the full benchmark calls
    nothing primary, a plain detector's domain gap included (the primary results are made on the big pilot:
    tests/test_final_bigpilot.py); the mirrored pilot's run-to-run SD is still shown."""
    for key in ("three_class_version/T1", "complete_version/T1"):
        text = _read(written, key)
        assert "Primary result, named in advance" not in text and "scientific minus general" in text
        assert "is **exploratory** here: the paper reports the big pilot" in text
        assert "Holm" not in text                                    # no correction for multiple comparisons
        assert "configuration: Raw Sonnet 5.5, lenient + list prompt" in text and "0.4×" in text
        assert "first wording" in text      # the pilot's three runs used the prompt's first wording
    assert "1.07 pp" not in _read(written, "complete_version/T1")


def test_the_plain_detector_is_the_lenient_list_prompt_and_the_original_is_exploratory():
    """The plain detector is the raw model on src.final_benchmark.PLAIN_CONDITION (AN). A run on the
    original prompt (A) is kept runnable, but its domain gap is exploratory and its run-to-run SD is the original
    prompt's three-run series where the mirrored pilot has one (Opus 5.5's; Sonnet 5.5's is not listed)."""
    from analysis.mirror_pilot_sd import configuration_for
    from src import final_benchmark as FB
    from src.prompting import LENIENT_LIST_CONDITION

    assert FB.PLAIN_CONDITION == LENIENT_LIST_CONDITION == "AN"
    raw = {"model_key": "claude-sonnet-5-5-cc", "sub_condition": "effort_high", "detector": "direct"}
    assert RF._is_plain([{**raw, "prompt_condition": "AN"}] * 2)
    assert not RF._is_plain([{**raw, "prompt_condition": "A"}] * 2)
    assert not RF._is_plain([{**raw, "prompt_condition": "AN", "briefs": "x.jsonl"}])
    # on the big pilot, where a plain detector's gap is primary; on the full benchmark every gap is exploratory
    assert "exploratory" in RF._main_note(RF._is_plain([{**raw, "prompt_condition": "A"}]), "x", "bigpilot")
    assert configuration_for({**raw, "prompt_condition": "A"}) is None
    assert configuration_for({**raw, "model_key": "claude-opus-5-5-cc", "prompt_condition": "A"}) == "Raw Opus 5.5"
    assert configuration_for({**raw, "prompt_condition": "AN"}) == "Raw Sonnet 5.5, lenient + list prompt"


def test_t7_puts_both_arms_on_the_papers_three_groups(written):
    for key in ("three_class_version/T7", "complete_version/T7"):
        text = _read(written, key)
        assert "## scientific arm" in text and "## general arm" in text
        assert "short (under 1,000 characters)" in text and "long (over 5,000)" in text


# ── T11: per-class accuracy and the pooled row ─────────────────────────────────────────────

T11_HEADER = ("| grading | arm or source part | statements | accuracy | supported | contradicted | not mentioned | "
              "trivial baseline | lift |")


def _t11_row(item_id: str, arm: str, part: str, gold: str | None, pred: str, binary: int | None = None) -> dict:
    """A joined row reduced to what T11 reads. ``gold=None`` is a binary-only row (CAP): no three-class label,
    ``gold_binary`` its own."""
    from src.schema import GOLD_SCHEME_BINARY_ONLY, GOLD_SCHEME_FIELD

    strata = {"arm": arm, "arm_source": part}
    if gold is None:
        strata[GOLD_SCHEME_FIELD] = GOLD_SCHEME_BINARY_ONLY
    return {"item_id": item_id, "cluster_id": item_id, "strata": strata, "gold_3class": gold,
            "gold_binary": binary if gold is None else int(gold != "supported"), "pred_3class": pred}


def _t11_fixture() -> tuple[list[dict], list[dict]]:
    """Hand-checkable rows: (three-class version, complete version). Scientific: 6 ClimateCheck (one a missing
    answer) + 2 MSumBench (no not-mentioned statement); general: 6 TRIVIA+; every class in each arm. The complete
    version adds 5 CAP answers (one missing)."""
    from src.parse import PARSE_FAILURE

    sci, gen = "scientific", "general"
    cc, ms, tp, cap = "climatecheck_test", "msumbench_medical", "triviaplus_general", "cap_english"
    three = [
        _t11_row("s1", sci, cc, "supported", "supported"), _t11_row("s2", sci, cc, "supported", "not_mentioned"),
        _t11_row("s3", sci, cc, "contradicted", "contradicted"), _t11_row("s4", sci, cc, "contradicted", "not_mentioned"),
        _t11_row("s5", sci, cc, "not_mentioned", "not_mentioned"), _t11_row("s6", sci, cc, "supported", PARSE_FAILURE),
        _t11_row("s7", sci, ms, "supported", "supported"), _t11_row("s8", sci, ms, "contradicted", "supported"),
        _t11_row("g1", gen, tp, "supported", "supported"), _t11_row("g2", gen, tp, "supported", "supported"),
        _t11_row("g3", gen, tp, "supported", "contradicted"), _t11_row("g4", gen, tp, "contradicted", "contradicted"),
        _t11_row("g5", gen, tp, "not_mentioned", "supported"), _t11_row("g6", gen, tp, "not_mentioned", "contradicted"),
    ]
    caps = [_t11_row("c1", sci, cap, None, "supported", 0), _t11_row("c2", sci, cap, None, "contradicted", 1),
            _t11_row("c3", sci, cap, None, "supported", 1), _t11_row("c4", sci, cap, None, "not_mentioned", 0),
            _t11_row("c5", sci, cap, None, PARSE_FAILURE, 0)]
    return three, three + caps


def _t11_table(text: str) -> list[tuple[str, str, list[str]]]:
    """T11's rows in order: (grading, arm or source part, the remaining cells)."""
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and line != T11_HEADER:
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append((cells[0], cells[1], cells[2:]))
    return rows


#: (arm or source part) -> statements, accuracy, supported, contradicted, not mentioned, trivial baseline, lift;
#: worked out by hand from `_t11_fixture`. Missing answers are out of every denominator (s6, c5).
_T11_EXPECTED: dict[str, dict[str, dict[str, list[str]]]] = {
    "three_class": {
        "S3": {"scientific arm": ["7", "57.1%", "66.7%", "33.3%", "100.0%", "42.9%", "+14.3 pp"],
               "general arm": ["6", "50.0%", "66.7%", "100.0%", "0.0%", "50.0%", "+0.0 pp"],
               "both arms pooled": ["13", "53.8%", "66.7%", "50.0%", "33.3%", "46.2%", "+7.7 pp"],
               "ClimateCheck, test split": ["5", "60.0%", "50.0%", "50.0%", "100.0%", "40.0%", "+20.0 pp"],
               "MSumBench medical": ["2", "50.0%", "100.0%", "0.0%", "—", "50.0%", "+0.0 pp"],
               "TRIVIA+ without CovidQA": ["6", "50.0%", "66.7%", "100.0%", "0.0%", "50.0%", "+0.0 pp"]},
        "S1": {"scientific arm": ["7", "71.4%", "66.7%", "66.7%", "100.0%", "57.1%", "+14.3 pp"],
               "general arm": ["6", "66.7%", "66.7%", "100.0%", "50.0%", "50.0%", "+16.7 pp"],
               "both arms pooled": ["13", "69.2%", "66.7%", "75.0%", "66.7%", "53.8%", "+15.4 pp"],
               "ClimateCheck, test split": ["5", "80.0%", "50.0%", "100.0%", "100.0%", "60.0%", "+20.0 pp"],
               "MSumBench medical": ["2", "50.0%", "100.0%", "0.0%", "—", "50.0%", "+0.0 pp"],
               "TRIVIA+ without CovidQA": ["6", "66.7%", "66.7%", "100.0%", "50.0%", "50.0%", "+16.7 pp"]},
    },
    "complete": {
        "two_class": {"scientific arm": ["11", "63.6%", "60.0%", "66.7%", "100.0%", "54.5%", "+9.1 pp"],
                      "general arm": ["6", "66.7%", "66.7%", "100.0%", "50.0%", "50.0%", "+16.7 pp"],
                      "both arms pooled": ["17", "64.7%", "62.5%", "75.0%", "66.7%", "52.9%", "+11.8 pp"],
                      "ClimateCheck, test split": ["5", "80.0%", "50.0%", "100.0%", "100.0%", "60.0%", "+20.0 pp"],
                      "MSumBench medical": ["2", "50.0%", "100.0%", "0.0%", "—", "50.0%", "+0.0 pp"],
                      "CAP English": ["4", "50.0%", "50.0%", "—", "—", "50.0%", "+0.0 pp"],
                      "TRIVIA+ without CovidQA": ["6", "66.7%", "66.7%", "100.0%", "50.0%", "50.0%", "+16.7 pp"]},
    },
}


@pytest.mark.parametrize("version", ["three_class", "complete"])
def test_t11_per_class_accuracy_and_the_pooled_row_by_hand(version):
    """Every cell and the row order: each grading lists both arms, then both arms pooled, then the source parts. A
    two-class row counts a contradicted or not-mentioned statement right when it was called either; a label with no
    statements is "—"; CAP's row fills only the supported column."""
    three, complete = _t11_fixture()
    text = RF.t11(three if version == "three_class" else complete, version)
    assert T11_HEADER in text
    got = _t11_table(text)
    want = [(RF.GRADINGS[scope][0], label, cells)
            for scope, rows in _T11_EXPECTED[version].items() for label, cells in rows.items()]
    assert got == want
    note = "the contradicted and not mentioned columns cover only statements with a three-class gold label"
    assert (note in text) == (version == "complete")
    assert "Both arms pooled" in text and "the trivial baseline" in text and "never the headline" in text


@pytest.mark.parametrize("version", ["three_class", "complete"])
def test_t11_keeps_every_pre_existing_column_value(version):
    """The columns T11 had before the per-class ones (statements, accuracy, trivial baseline, lift) still carry
    exactly what `_accuracy` gives for each group, so adding the columns moved no number."""
    three, complete = _t11_fixture()
    rows = three if version == "three_class" else complete
    groups = {**{f"{a} arm": g for a, g in RF._by_arm(rows)}, **{RF._part_name(p): g for p, g in RF._by_part(rows)}}
    names = {RF.GRADINGS[scope][0]: scope for scope in RF.GRADINGS}
    checked = 0
    for grading, label, cells in _t11_table(RF.t11(rows, version)):
        if label == "both arms pooled":
            continue
        acc, base, n = RF._accuracy(groups[label], names[grading])
        assert [cells[0], cells[1], cells[5], cells[6]] == [str(n), RF._pct(acc), RF._pct(base),
                                                            f"{100 * (acc - base):+.1f} pp"], (grading, label)
        checked += 1
    assert checked == (10 if version == "three_class" else 6)


def test_t11_three_class_columns_average_to_three_class_balanced_accuracy():
    """The intro's claim: on a three-class row the per-class columns average (over the labels the row has) to the
    three-class balanced accuracy that T1 reports."""
    three, _ = _t11_fixture()
    groups = [*RF._by_arm(three), ("pooled", three), *RF._by_part(three)]
    for label, group in groups:
        values = [v for v in RF._class_accuracy(group, "S3") if v is not None]
        assert sum(values) / len(values) == pytest.approx(RF._cell(group, "S3", 0, ci=False).balanced_accuracy), label


def test_t11_in_a_full_report_pools_both_arms_once(written):
    """On the full (synthetic) report: the new header in both sets, one pooled row per grading, right after the
    general arm, its statements the sum of the two arms'; CAP's row has no contradicted / not mentioned value."""
    for key, gradings in (("three_class_version/T11", 2), ("complete_version/T11", 1)):
        text = _read(written, key)
        assert T11_HEADER in text
        rows = _t11_table(text)
        pooled = [i for i, (_, label, _) in enumerate(rows) if label == "both arms pooled"]
        assert len(pooled) == gradings, key
        for i in pooled:
            assert [rows[i - 2][1], rows[i - 1][1]] == ["scientific arm", "general arm"], key
            assert int(rows[i][2][0]) == int(rows[i - 2][2][0]) + int(rows[i - 1][2][0]), key
    cap = [cells for _, label, cells in _t11_table(_read(written, "complete_version/T11")) if label == "CAP English"]
    assert len(cap) == 1 and cap[0][2] != "—" and cap[0][3:5] == ["—", "—"]
    assert "CAP English" not in _read(written, "three_class_version/T11")


# ── T2: CovidQA against TRIVIA+ weighted to CovidQA's label x length mix ────────────────

_STEP_CHARS: dict[str, int] = {"<1K": 500, "1K-2.5K": 2_000, "2.5K-5K": 3_000, "5K-12K": 8_000, "12K-20K": 15_000,
                               "20K-40K": 30_000, "40K-60K": 50_000, "60K-80K": 70_000, ">=80K": 90_000}


def _t2_row(item_id: str, part: str, gold: str, pred: str, step: str) -> dict:
    """A joined row reduced to what T2 reads, its own cluster and its own document (the bootstrap redraws CovidQA and
    TRIVIA+ by document); ``evidence_chars`` inside ``step`` (T7 reads it)."""
    band = step if _STEP_CHARS[step] < 20_000 else ">=20K"
    return {"item_id": item_id, "cluster_id": item_id, "evidence_sha256": f"doc-{item_id}",
            "gold_3class": gold, "gold_binary": int(gold != "supported"),
            "pred_3class": pred, "evidence_chars": _STEP_CHARS[step],
            "strata": {"arm": "scientific" if part == "covidqa" else "general", "arm_source": part, "arm_band": band,
                       "arm_step": step}}


def test_t2_weights_on_the_item_files():
    """The design, on the frozen item files with every statement counted: CovidQA's 136 statements fill 11
    label-and-length groups, every one holding TRIVIA+ statements; the TRIVIA+ weights (CovidQA count / TRIVIA+ count
    per group) sum to 136 and are 0 outside those groups, every not-mentioned statement included; 960 TRIVIA+
    statements carry them, worth 438.2 equally weighted ones (Kish)."""
    from src import final_benchmark as FB
    from src.weighted_scores import kish, weights_to

    items = FB.complete_items()
    answered = lambda rows: [{**r, "pred_3class": r["gold_3class"]} for r in rows]   # noqa: E731
    cc = RF._t2_side("CovidQA", answered([r for r in items["scientific"] if r["strata"]["arm_source"] == "covidqa"]))
    tp = RF._t2_side("TRIVIA+", answered(items["general"]))
    x_c, x_t = cc.cells(), tp.cells()
    n_c, n_t = x_c.sum(axis=1), x_t.sum(axis=1)
    used = n_c > 0
    assert int(used.sum()) == 11 and int(n_c.sum()) == 136 and int(n_t.sum()) == 2_009 and (n_t[used] > 0).all()
    w = n_c[used] / n_t[used]
    assert float(w @ n_t[used]) == pytest.approx(136)
    assert int(n_t[used].sum()) == 960
    nm = [RF.GOLD_3CLASS.index("not_mentioned") * len(RF.STEPS) + s for s in range(len(RF.STEPS))]
    assert not used[nm].any() and int(n_t[nm].sum()) == 87      # TRIVIA+'s not-mentioned statements: weight 0
    share = weights_to(x_c, x_t)                                 # the bootstrap's weights: the same, on another scale
    assert np.allclose(share[used] * n_c.sum() / n_t.sum(), w) and not share[~used].any()
    assert round(kish(x_t, share), 1) == 438.2


def test_t2_weights_are_recomputed_in_every_redraw(monkeypatch):
    """At the point, TRIVIA+'s two 20K-40K statements (one right) weigh 1/2 each and its 40K-60K one weighs 1, so its
    supported recall (= balanced accuracy, one label) is 0.75. Redraw 1 draws the wrong 20K-40K statement three times:
    recomputed, that group's weight becomes 1/4 and the score 0.625 (kept at 1/2 it would read 0.5). Redraw 2 draws no
    40K-60K statement, leaving a CovidQA group with no TRIVIA+ one: skipped and counted, as
    analysis.domain_gap_least_exposed does."""
    rows = [_t2_row("c1", "covidqa", "supported", "supported", "20K-40K"),
            _t2_row("c2", "covidqa", "supported", "contradicted", "40K-60K"),
            _t2_row("t1", "triviaplus_general", "supported", "supported", "20K-40K"),
            _t2_row("t2", "triviaplus_general", "supported", "contradicted", "20K-40K"),
            _t2_row("t3", "triviaplus_general", "supported", "supported", "40K-60K")]
    queue = [np.array([1, 1]), np.array([1, 3, 1]),     # redraw 1 (CovidQA, then TRIVIA+): t2 three times
             np.array([1, 1]), np.array([1, 1, 0]),     # redraw 2: no TRIVIA+ statement in 40K-60K
             np.array([1, 1]), np.array([1, 1, 1]),     # the statement redraws behind the design effect
             np.array([1, 1]), np.array([1, 1, 1])]
    monkeypatch.setattr(RF, "draw", lambda rng, n: queue.pop(0))
    res = RF._t2_compute(rows, set(), resamples=2)
    assert queue == []
    _, _, (m_cc, m_tp, _) = res.points["all"]
    assert RF._t2_metrics(m_cc)["balanced_accuracy"] == pytest.approx(0.5)
    assert RF._t2_metrics(m_tp)["balanced_accuracy"] == pytest.approx(0.75)
    three = RF._T2_ORDER.index("three_class")
    first, second = res.draws["all"][0, three], res.draws["all"][1, three]
    assert first[0, 0] == pytest.approx(0.5) and first[1, 0] == pytest.approx(0.625)
    assert np.isnan(second).all() and res.skipped["all"] == 1


def test_t2_integer_weights_score_like_statements_listed_that_often():
    """CovidQA counts that are whole multiples of TRIVIA+'s in every group give whole weights, and a statement of
    weight k must score exactly as that statement listed k times: confusion matrix, balanced accuracy, macro-F1,
    accuracy and each label's precision / recall / F1, on both gradings, against src.score."""
    from src.score import _confusion, _metrics, _prf, select_two_class
    from src.weighted_scores import confusion_of

    tp = [_t2_row("t1", "triviaplus_general", "supported", "supported", "20K-40K"),
          _t2_row("t2", "triviaplus_general", "supported", "contradicted", "20K-40K"),
          _t2_row("t3", "triviaplus_general", "contradicted", "contradicted", "20K-40K"),
          _t2_row("t4", "triviaplus_general", "contradicted", "not_mentioned", "20K-40K"),
          _t2_row("t5", "triviaplus_general", "supported", "not_mentioned", "40K-60K"),
          _t2_row("t6", "triviaplus_general", "not_mentioned", "supported", "40K-60K")]   # CovidQA has none: 0
    times = {"t1": 2, "t2": 2, "t3": 1, "t4": 1, "t5": 3, "t6": 0}
    cq = [_t2_row(f"c{i}", "covidqa", gold, "supported", step) for i, (gold, step) in enumerate(
        [("supported", "20K-40K")] * 4 + [("contradicted", "20K-40K")] * 2 + [("supported", "40K-60K")] * 3)]
    res = RF._t2_compute(cq + tp, set(), resamples=2)
    x_c, x_t, (_, m_tp_share, _) = res.points["all"]
    n_c, n_t = x_c.sum(axis=1), x_t.sum(axis=1)
    count_w = np.where(n_c > 0, n_c / np.where(n_t > 0, n_t, 1), 0.0)
    assert [count_w[RF._cell_index(r)] for r in tp] == [times[r["item_id"]] for r in tp]
    m3 = confusion_of(x_t, len(RF.STEPS), count_w)
    listed = [r for r in tp for _ in range(times[r["item_id"]])]
    for m, (gold, pred, labels) in (
            (m3, ([r["gold_3class"] for r in listed], [r["pred_3class"] for r in listed], list(RF.GOLD_3CLASS))),
            (RF._two_class(m3), select_two_class(listed))):
        ref = _confusion(gold, pred, labels)
        assert np.array_equal(m, ref)
        want, got = _metrics(gold, pred, labels), RF._t2_metrics(m)
        for key in ("balanced_accuracy", "macro_f1", "accuracy"):
            assert got[key] == pytest.approx(want[key]), key
        for i in range(len(labels)):
            assert _prf(m, i) == pytest.approx(_prf(ref, i))
    assert RF._t2_metrics(m_tp_share) == pytest.approx(RF._t2_metrics(m3))   # the bootstrap's scale: same scores


def test_t2_holds_both_sides_and_the_gap_in_both_versions(written):
    gap = r"[+-]\d\.\d{3} \[[+-]\d\.\d{3}, [+-]\d\.\d{3}\]"
    for key in ("three_class_version/T2", "complete_version/T2"):
        text = _read(written, key)
        assert text.startswith("# T2 — CovidQA vs. weighted TRIVIA+") and "Not computed" not in text, key
        for section in ("## How TRIVIA+ is weighted", "## The two sides", "## The gap",
                        "## Confusion and the abstention check", "## By length", "## Accuracy at a glance"):
            assert section in text, (key, section)
        # 136 statements in 49 documents: the bootstrap redraws CovidQA by document, not by its 129 answers
        assert re.search(r"\| CovidQA \| 136 \| 49 \| — \| [\d.]+ \| 0\.\d{3} \[0\.\d{3}, 0\.\d{3}\] \| 0\.\d{3} \| 0 \|",
                         text), key
        assert re.search(r"\| TRIVIA\+, weighted \| 960 \| \d+ \| \d+ \| [\d.]+ \| 0\.\d{3} \[", text), key
        for score in ("Balanced accuracy", "Macro-F1"):
            assert re.search(rf"\| {score} \| 0\.\d{{3}} \| 0\.\d{{3}} \| {gap} \|", text), (key, score)
        assert "count as 136.0 statements, CovidQA's 136" in text, key
    three, complete = _read(written, "three_class_version/T2"), _read(written, "complete_version/T2")
    assert "including the 127 that the three-class version leaves out" in three
    assert "**No not-mentioned statements.**" in three and "| gold not mentioned |" in three
    assert "**Graded on two classes**" in complete and "| gold unsupported |" in complete
    assert "said not mentioned" not in complete and "the three-class version leaves out" not in complete


def test_t2_says_why_when_a_side_is_missing():
    rows = [_t2_row("c1", "covidqa", "supported", "supported", "20K-40K")]
    reason = RF._t2_compute(rows, set(), resamples=2)
    assert isinstance(reason, str) and "1 CovidQA and 0 general-arm" in reason
    text = RF.t2_covidqa(reason, "complete")
    assert text.startswith("# T2 — CovidQA vs. weighted TRIVIA+ (complete version)") and "**Not computed.**" in text


def test_a_merge_with_another_item_file_is_refused(tmp_path):
    sources = _predictions(tmp_path)
    mirror = (REPO / "items" / "items_mirror_pilot_general.jsonl",
              REPO / "results/predictions/predictions_20261018T155345Z_condA_effort_high.jsonl")
    with pytest.raises(ValueError, match="cannot be merged"):
        REP.build_all_tables(sources=[sources[0], mirror], tables_dir=tmp_path / "t",
                             manifest_dir=tmp_path, resamples=10)


def test_the_overwrite_guard_still_holds(written):
    tables = written["T9"].parent
    with pytest.raises(FileExistsError):
        REP.build_all_tables(sources=[(FINAL_BENCHMARK_ITEMS["general"], next(tables.parent.glob("pred/*01Z*")))],
                             tables_dir=tables, manifest_dir=tables, resamples=10)


# ── every older report: exactly as before ─────────────────────────────────────────────

@pytest.mark.parametrize("items", [
    REPO / "items" / "items_pilot.jsonl", REPO / "items" / "items_mirror_pilot_scientific.jsonl",
    REPO / "items" / "items_mirror_pilot_general.jsonl", REPO / "items" / "items_contamination_cc2025.jsonl",
    REPO / "items" / "items_contamination_cc2025_draw2.jsonl", REPO / "items" / "items_contamination_cc2026.jsonl",
    *(REPO / p for p in MATCHED_ARM_ITEMS.values()), *(REPO / p for p in BANDMATCHED_ARM_ITEMS.values()),
    *(REPO / p for p in BANDMATCHED_EQUALBANDS_ARM_ITEMS.values())])
def test_the_new_path_never_triggers_on_an_older_item_file(items):
    if not items.is_file():
        pytest.skip(f"{items.name} is not in this copy of the repository")
    assert not is_final_benchmark_file(items)


def test_an_older_report_regenerates_byte_for_byte(tmp_path):
    committed = REPO / "results/full_mirror_pilot_runs/raw_llm/tables_effort_high_opus55_subscription_mirror_run2"
    sources = [(REPO / "items/items_mirror_pilot_scientific.jsonl",
                REPO / "results/predictions/predictions_20261018T154729Z_condA_effort_high.jsonl"),
               (REPO / "items/items_mirror_pilot_general.jsonl",
                REPO / "results/predictions/predictions_20261018T155345Z_condA_effort_high.jsonl")]
    written = REP.build_all_tables(sources=sources, tables_dir=tmp_path / "t", manifest_dir=REPO / "manifest")
    assert sorted(written) == [f"T{n}" for n in sorted(range(1, 12), key=str)] or len(written) == 11
    for name, path in written.items():
        assert path.parent == tmp_path / "t"
        assert path.read_bytes() == (committed / f"{name}.md").read_bytes(), name
