"""The band-matched arms with four benchmarks (``src/sample_bandmatched_arms_four.py``).

Covered here: the build's rules (two labels in the two longest bands, three elsewhere; the general arm's
three-label draw inside a two-label cell, the ``general_draw_scheme_for`` hook of ``plan_band``); the
binary-only item (``schema.validate_item``, ``score.select_scope``, ``hydrate``); CAP hydration; the CLI's
guards; and, ``dataset``-marked, the build: the committed item files and report are what a fresh build
writes, byte for byte, and every promise holds. The answer-location check is tested with the CAP loader
(``tests/test_loader_cap_english.py``).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

from src import hydrate as hyd
from src import sample_bandmatched_arms as B
from src import sample_bandmatched_arms_cap as K
from src import sample_bandmatched_arms_four as F
from src import sample_bandmatched_equal_bands as E
from src import score
from src.artifacts import read_items, verify_sha256
from src.loaders import cap_english as CAPL
from src.loaders import cap_markdown as CAPM
from src.loaders.msumbench import DEFAULT_FILE as MSUMBENCH_FILE
from src.paths import BANDMATCHED_FOUR_ARM_ITEMS, FULL_BENCHMARKS_RUN, is_full_benchmark_items, tier_for
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC
from src.schema import GOLD_SCHEME_FIELD, ItemSchemaError, is_binary_only, validate_item

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(
    not ((REPO / MSUMBENCH_FILE).is_file() and (REPO / CAPL.DEFAULT_TEXT_DIR).is_dir()),
    reason="the MSumBench release or the CAP release and extraction are not on disk here")


# ── synthetic records ─────────────────────────────────────────────────────────────────

def _item(item_id: str, n_chars: int, gold: str, *, src: str = "nq", cluster: str | None = None) -> dict:
    return {
        "item_id": item_id, "benchmark": "triviaplus", "domain": "general", "task_type": "rag_qa_faithfulness",
        "cluster_id": cluster or f"c:{item_id}", "evidence": "e" * n_chars, "query": "q?", "candidate": "c",
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test",
        "strata": {"src": src, "is_supplementary": False}, "evidence_chars": n_chars, "candidate_chars": 1,
        "sample_weight": 1.0,
    }


def _cap(index: str, n_chars: int, not_supported: bool, *, paper: str = "P1") -> dict:
    answer = CAPL.CapAnswer(index=index, split="test", paper=paper, question="Q?", answer="A.",
                            model_id=CAPL.VICUNA, with_abstract=False,
                            has_factual_mistakes="y" if not_supported else "n", has_fluency_mistakes="n",
                            main_text="e" * n_chars)
    return CAPL.answer_record(answer)


def _marked(index: str = "en-tst-1", n_chars: int = 13_000, not_supported: bool = True) -> dict:
    return F.mark_binary_only(_cap(index, n_chars, not_supported))


# ── the binary-only item (schema) ─────────────────────────────────────────────────────

def test_validate_item_accepts_exactly_the_binary_only_case():
    record = _marked()
    assert is_binary_only(record) and record["gold_3class"] is None
    validate_item(record)
    validate_item(_marked("en-tst-2", not_supported=False))


def test_a_missing_three_class_label_without_the_marker_is_refused_as_before():
    with pytest.raises(ItemSchemaError, match="gold_3class must be a non-empty str"):
        validate_item(_cap("en-tst-1", 13_000, True))


def test_the_marker_on_an_item_with_a_three_class_label_is_refused():
    record = _marked()
    record["gold_3class"] = "contradicted"
    with pytest.raises(ItemSchemaError, match="no three-class label"):
        validate_item(record)
    three = _item("triviaplus:test:resp0001:sent00", 100, "contradicted")
    three["strata"][GOLD_SCHEME_FIELD] = "binary_only"
    with pytest.raises(ItemSchemaError, match="no three-class label"):
        validate_item(three)


@pytest.mark.parametrize("value", ["binary", "three_class", None, True])
def test_any_other_gold_scheme_value_is_refused(value):
    record = _item("triviaplus:test:resp0001:sent00", 100, "supported")
    record["strata"][GOLD_SCHEME_FIELD] = value
    with pytest.raises(ItemSchemaError, match="may only be"):
        validate_item(record)


@pytest.mark.parametrize("value", [2, -1, True, None, "1", 1.0])
def test_a_binary_only_gold_binary_must_be_0_or_1(value):
    record = _marked()
    record["gold_binary"] = value
    with pytest.raises(ItemSchemaError, match="must be 0 or 1"):
        validate_item(record)


def test_three_class_items_validate_exactly_as_before():
    validate_item(_item("triviaplus:test:resp0001:sent00", 100, "not_mentioned"))
    bad = _item("triviaplus:test:resp0001:sent00", 100, "supported")
    bad["gold_binary"] = 1
    with pytest.raises(ItemSchemaError, match="must be derived"):
        validate_item(bad)


# ── the binary-only item (score) ──────────────────────────────────────────────────────

@pytest.mark.parametrize("scope", score.SCOPES)
def test_the_scope_projection_refuses_a_binary_only_gold(scope):
    """A gold of None must never pass `!= "supported"` and be scored as unsupported."""
    with pytest.raises(ValueError, match="BINARY-ONLY"):
        score.select_scope([("supported", "supported"), (None, "supported")], scope)


@pytest.mark.parametrize("gold", ["contradicts", "unsure", "", "not_supported"])
def test_the_scope_projection_refuses_any_gold_outside_the_three_classes(gold):
    with pytest.raises(ValueError, match="outside"):
        score.select_scope([(gold, "supported")], "S1")


def test_score_cell_refuses_a_binary_only_row():
    rows = [{"gold_3class": "supported", "pred_3class": "supported", "cluster_id": "a"},
            {"gold_3class": None, "pred_3class": "supported", "cluster_id": "b"}]
    with pytest.raises(ValueError, match="BINARY-ONLY"):
        score.score_cell(rows, scope="S1", with_ci=False)


def test_three_class_pairs_project_as_before():
    gold, pred, labels = score.select_scope([("supported", "contradicted"), ("not_mentioned", "supported")], "S1")
    assert (gold, pred, labels) == (["0", "1"], ["1", "0"], ["0", "1"])


# ── CAP hydration ─────────────────────────────────────────────────────────────────────

def _fake_cap_index(monkeypatch, record: dict) -> None:
    def index(benchmark, *, triviaplus_path):
        assert benchmark == "cap"
        return {record["item_id"]: record}
    monkeypatch.setattr(hyd, "_source_index", index)


def test_hydration_attaches_the_papers_markdown_and_checks_its_length(monkeypatch):
    """A CAP row's evidence is its paper's markdown, and its `evidence_chars` is that markdown's
    length (picture links out, whitespace runs once), compared like any other length; so is the answer's."""
    source = _cap("en-tst-1", 1_234, True)
    _fake_cap_index(monkeypatch, source)
    monkeypatch.setattr(hyd, "_cap_markdown_text", lambda paper: f"# {paper}\n\nthe markdown")
    stripped = B.strip_text(_marked())
    stripped["evidence_chars"] = CAPM.markdown_length("# P1\n\nthe markdown")
    [filled] = hyd.hydrate([stripped], triviaplus_path="unused")
    assert filled["evidence"] == "# P1\n\nthe markdown" != source["evidence"]
    assert filled["evidence_chars"] == len("# P1 the markdown")
    assert filled["query"] == "Q?" and filled["candidate"] == "A." and is_binary_only(filled)
    with pytest.raises(hyd.HydrationError, match="its paper's markdown is"):
        hyd.hydrate([{**stripped, "evidence_chars": 1_234}], triviaplus_path="unused")
    stripped["candidate_chars"] = 99
    with pytest.raises(hyd.HydrationError, match="character-count mismatch"):
        hyd.hydrate([stripped], triviaplus_path="unused")


def test_hydration_stops_on_a_cap_paper_without_markdown(monkeypatch):
    """No document, no call: a missing paper stops the hydration, it never becomes a verdict."""
    _fake_cap_index(monkeypatch, _cap("en-tst-1", 1_234, True))

    def missing(paper: str) -> str:
        raise hyd.cap_markdown.CapMarkdownError(f"{paper}: no markdown at x.md — no document, no call")

    monkeypatch.setattr(hyd, "_cap_markdown_text", missing)
    with pytest.raises(hyd.HydrationError, match="no document, no call"):
        hyd.hydrate([B.strip_text(_marked())], triviaplus_path="unused")


def test_hydration_stops_on_an_empty_markdown(monkeypatch):
    _fake_cap_index(monkeypatch, _cap("en-tst-1", 1_234, True))
    monkeypatch.setattr(hyd, "_cap_markdown_text", lambda paper: " \n\t")
    with pytest.raises(hyd.HydrationError, match="empty markdown"):
        hyd.hydrate([B.strip_text(_marked())], triviaplus_path="unused")


def test_hydration_never_attaches_another_papers_text(monkeypatch):
    _fake_cap_index(monkeypatch, _cap("en-tst-1", 1_234, True, paper="P1"))
    monkeypatch.setattr(hyd, "_cap_markdown_text", lambda paper: "text")
    row = B.strip_text(_marked())
    row["strata"] = {**row["strata"], "paper": "P2"}
    with pytest.raises(hyd.HydrationError, match="another paper"):
        hyd.hydrate([row], triviaplus_path="unused")


def test_hydration_compares_the_binary_label_of_a_binary_only_item(monkeypatch):
    _fake_cap_index(monkeypatch, _cap("en-tst-1", 13_000, True))
    stripped = B.strip_text(_marked(not_supported=True))
    stripped["gold_binary"] = 0
    stripped["strata"] = {**stripped["strata"], "has_factual_mistakes": "n"}
    with pytest.raises(hyd.HydrationError, match="gold_binary"):
        hyd.hydrate([stripped], triviaplus_path="unused")


def test_hydration_refuses_a_marked_item_of_a_three_class_benchmark():
    item = _item("triviaplus:test:resp0001:sent00", 100, "supported")
    item["gold_3class"], item["strata"][GOLD_SCHEME_FIELD] = None, "binary_only"
    with pytest.raises(hyd.HydrationError, match="binary-only marker"):
        hyd.hydrate([B.strip_text(item)], triviaplus_path="unused")


def test_hydration_refuses_a_cap_id_under_another_benchmark():
    record = B.strip_text(_marked())
    record["benchmark"] = "triviaplus"
    with pytest.raises(hyd.HydrationError, match="namespace"):
        hyd.hydrate([record], triviaplus_path="unused")


# ── the rules of this build ───────────────────────────────────────────────────────────

def test_the_two_longest_bands_are_two_label_by_band_whatever_the_pool_holds():
    assert F.scheme_for_four([_item("x", 13_000, "supported")]) is K.TWO_CLASS          # no CAP needed
    assert F.scheme_for_four([_item("x", 25_000, "supported"), _cap("en-tst-1", 30_000, True)]) is K.TWO_CLASS
    assert F.scheme_for_four([_item("x", 11_999, "supported")]) is B.THREE_CLASS
    assert F.scheme_for_four([]) is B.THREE_CLASS
    with pytest.raises(B.BandMatchError, match="spans two bands"):
        F.scheme_for_four([_item("x", 11_999, "supported"), _item("y", 12_000, "supported")])
    assert F.TWO_LABEL_BANDS == ("12K-20K", ">=20K") and F.THREE_LABEL_BANDS == ARM_BAND_NAMES[:4]


def test_the_general_arm_draws_two_label_cells_on_three_labels():
    assert F.general_draw_scheme_four(K.TWO_CLASS) is B.THREE_CLASS
    assert F.general_draw_scheme_four(B.THREE_CLASS) is None


def test_the_binary_only_marker_is_a_stamp_and_nothing_else():
    record = _cap("en-tst-1", 13_000, True)
    marked = F.mark_binary_only(record)
    assert marked["strata"] == {**record["strata"], GOLD_SCHEME_FIELD: "binary_only"}
    assert {k: v for k, v in marked.items() if k != "strata"} == {k: v for k, v in record.items() if k != "strata"}
    with pytest.raises(B.BandMatchError, match="already sets"):
        F.mark_binary_only(marked)
    F.validate_cap_item(marked)
    with pytest.raises(B.BandMatchError, match="without the binary-only marker"):
        F.validate_cap_item(record)


# ── the general arm's finer draw (the hook in plan_band) ──────────────────────────────

def _steps_pools() -> tuple[list[dict], list[dict]]:
    """>=20K pools where the split keeps only part of the general pool in the longer steps."""
    gen = ([_item(f"triviaplus:test:resp{k:04d}:sent00", 25_000, g) for k, g in
            enumerate(["supported"] * 14 + ["contradicted"] * 5 + ["not_mentioned"] * 3)]
           + [_item(f"triviaplus:test:resp{100 + k:04d}:sent00", 45_000, g) for k, g in
              enumerate(["supported"] * 12 + ["contradicted"] * 6 + ["not_mentioned"] * 4)])
    sci = ([_item(f"triviaplus:test:resp{200 + k:04d}:sent00", 25_000, g, src="covid") for k, g in
            enumerate(["supported"] * 14 + ["contradicted"] * 8)]
           + [_cap(f"en-tst-{k}", 45_000, k >= 3, paper=f"P{k % 2}") for k in range(6)])
    return sci, gen


def test_by_default_plan_band_is_what_it_was():
    sci, gen = _steps_pools()
    plan = B.plan_band(">=20K", sci, gen, scheme_for=F.scheme_for_four)
    assert plan.draw == {} and plan.for_draw(ARM_GENERAL) is plan and plan.for_draw(ARM_SCIENTIFIC) is plan
    hooked = B.plan_band(">=20K", sci, gen, scheme_for=F.scheme_for_four,
                         general_draw_scheme_for=lambda scheme: None)
    assert hooked.draw == {} and hooked.take == plan.take and hooked.without_length == plan.without_length


def test_the_general_arm_keeps_its_pools_three_label_shares_inside_two_label_cells():
    sci, gen = _steps_pools()
    plan = B.plan_band(">=20K", sci, gen, scheme_for=F.scheme_for_four,
                       general_draw_scheme_for=F.general_draw_scheme_four)
    finer = plan.draw[ARM_GENERAL]
    assert set(finer) == {c.name for c in plan.cells} and ARM_SCIENTIFIC not in plan.draw
    partial = 0
    for cell in plan.cells:
        d = finer[cell.name]
        assert d["scheme"] is B.THREE_CLASS
        coarse = {"supported": d["take"]["supported"],
                  "not_supported": d["take"]["contradicted"] + d["take"]["not_mentioned"]}
        assert plan.take[ARM_GENERAL][cell.name] == coarse                     # the coarse take sums the finer
        assert B._within_rounding(d["take"], d["pool"])                        # the pool's own three shares
        assert B._within_rounding(coarse, plan.pool[ARM_GENERAL][cell.name])   # and the two matched ones
        partial += sum(d["take"].values()) < sum(d["pool"].values())
    assert partial, "the fixture must make the general arm keep part of its pool somewhere"
    view = plan.for_draw(ARM_GENERAL)
    assert view.scheme(plan.cells[0].name) is B.THREE_CLASS and plan.scheme(plan.cells[0].name) is K.TWO_CLASS
    kept, _ = B.draw_arm(ARM_GENERAL, [view], gen)
    for cell in plan.cells:
        got = B.THREE_CLASS.count(i for i, c in kept if c.name == cell.name)
        assert got == finer[cell.name]["take"]


# ── the equal band shares (the equal-bands sampler's helpers, given a label scheme per cell) ───

def _target(band: str, labels: dict, scheme=None) -> E.BandTarget:
    return E.BandTarget(band, (band,), {band: (12_000, 20_000)}, {band: labels}, None,
                        None if scheme is None else {band: scheme})


def _stamped(row: dict, band: str = "12K-20K") -> dict:
    return {**row, "strata": {**row["strata"], "arm_band": band, "arm_step": band}}


def test_without_a_scheme_the_equal_band_helpers_count_three_labels_as_before():
    t = _target("12K-20K", {"supported": 6, "contradicted": 3, "not_mentioned": 1})
    assert t.scheme("12K-20K") is B.THREE_CLASS
    rows = [_stamped(_item(f"a{k}", 13_000, g)) for k, g in enumerate(["supported"] * 6 + ["contradicted"] * 3)]
    assert E.held_counts(rows, [t]) == {"12K-20K": {"12K-20K": {"supported": 6, "contradicted": 3, "not_mentioned": 0}}}


def test_the_equal_band_helpers_count_split_and_draw_on_a_cells_own_labels():
    """The scientific arm in a two-label cell: CAP answers and three-label items counted, split and drawn on
    supported / not supported, the draw seeded on its own tag."""
    t = _target("12K-20K", {"supported": 6, "not_supported": 4}, K.TWO_CLASS)
    rows = ([_stamped(_marked(f"en-tst-{k}", 13_000, not_supported=k >= 3)) for k in range(7)]
            + [_stamped(_item(f"triviaplus:test:resp{k:04d}:sent00", 13_000, g, src="covid"))
               for k, g in enumerate(["supported"] * 5 + ["not_mentioned"])])
    held = E.held_counts(rows, [t])
    assert held == {"12K-20K": {"12K-20K": {"supported": 8, "not_supported": 5}}}
    sizes = E.band_feasible(t, held["12K-20K"])
    assert max(sizes) == 13 and 12 in sizes   # 13 -> 7.8 / 5.2 -> 8 / 5, every item; 12 -> 7 / 5
    take = E.plan_counts({ARM_SCIENTIFIC: [t], ARM_GENERAL: [t]},
                         {ARM_SCIENTIFIC: [10], ARM_GENERAL: [10], "weights": [1]})
    assert take[ARM_SCIENTIFIC]["12K-20K"]["12K-20K"] == {"supported": 6, "not_supported": 4}
    kept = E.draw_arm(ARM_SCIENTIFIC, rows, [t], take[ARM_SCIENTIFIC], tag=F.EQUAL_TAG)
    assert K.TWO_CLASS.count(kept) == {"supported": 6, "not_supported": 4}
    assert kept == E.draw_arm(ARM_SCIENTIFIC, rows, [t], take[ARM_SCIENTIFIC], tag=F.EQUAL_TAG)   # reproducible
    assert E._cell_rng("s", "b", "c", "l").random() != E._cell_rng("s", "b", "c", "l", F.EQUAL_TAG).random()


def test_a_finer_label_must_fold_into_one_coarse_label():
    with pytest.raises(B.BandMatchError, match="folds into both"):
        B._coarsening([_item("a", 13_000, "supported"), _item("b", 13_000, "contradicted")],
                      B.LabelScheme("odd", ("x",), lambda i: "x"), K.TWO_CLASS)
    assert B._coarsening([_item("a", 13_000, "supported"), _item("b", 13_000, "not_mentioned")],
                         B.THREE_CLASS, K.TWO_CLASS) == {"supported": "supported", "not_mentioned": "not_supported"}


# ── the registry and the CLI ──────────────────────────────────────────────────────────

def test_the_item_files_are_registered_as_a_full_benchmark():
    assert F.ITEM_PATHS == {ARM_SCIENTIFIC: BANDMATCHED_FOUR_ARM_ITEMS["scientific"],
                            ARM_GENERAL: BANDMATCHED_FOUR_ARM_ITEMS["general"]}
    for path in BANDMATCHED_FOUR_ARM_ITEMS.values():
        assert is_full_benchmark_items(path) and tier_for(3_000, full_benchmark=True) == FULL_BENCHMARKS_RUN
    assert set(F.ITEM_PATHS.values()).isdisjoint(set(B.ITEM_PATHS.values()))


def test_writing_over_the_arms_is_refused_before_anything_loads(monkeypatch, tmp_path, capsys):
    target = tmp_path / "items.jsonl"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setattr(F, "OUTPUTS", (target,))
    monkeypatch.setattr(F, "build_four", lambda *_: pytest.fail("the guard must fire before the build"))
    assert F._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "x"


def test_a_dry_run_writes_nothing(monkeypatch, tmp_path):
    paths = {ARM_SCIENTIFIC: tmp_path / "s.jsonl", ARM_GENERAL: tmp_path / "g.jsonl"}
    report = tmp_path / "r.md"
    monkeypatch.setattr(F, "ITEM_PATHS", paths)
    monkeypatch.setattr(F, "REPORT_PATH", report)
    monkeypatch.setattr(F, "OUTPUTS", (*paths.values(), report))
    monkeypatch.setattr(F, "build_four", lambda *_: {"arms": {ARM_SCIENTIFIC: [], ARM_GENERAL: []}})
    monkeypatch.setattr(F, "render_four_report", lambda built: "the report\n")
    monkeypatch.setattr(F, "print_summary", lambda built: None)
    assert F._main(["--dry-run"]) == 0
    assert not any(p.exists() for p in (*paths.values(), report))


# ── the build (dataset) ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def built():
    return F.build_four()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _per_band(rows) -> dict:
    return dict(Counter(r["strata"]["arm_band"] for r in rows))


@needs_data
@pytest.mark.dataset
def test_the_committed_item_files_and_report_are_a_fresh_build(built):
    for arm, path in F.ITEM_PATHS.items():
        assert verify_sha256(REPO / path)
        assert (REPO / path).read_bytes() == B.serialize(built["arms"][arm])


@needs_data
@pytest.mark.dataset
def test_the_three_benchmark_version_is_rebuilt_byte_for_byte(built):
    for arm, path in B.ITEM_PATHS.items():
        assert (REPO / path).read_bytes() == B.serialize(built["base"]["arms"][arm])
    assert _sha(REPO / B.ITEM_PATHS[ARM_SCIENTIFIC]).startswith("b6e3bd94")
    assert _sha(REPO / B.ITEM_PATHS[ARM_GENERAL]).startswith("d3d8adea")


@needs_data
@pytest.mark.dataset
def test_the_label_stage_is_the_pinned_one(built):
    lm = built["label_matched"]["arms"]
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        assert hashlib.sha256(B.serialize(lm[arm])).hexdigest() == F.LABEL_MATCHED_SHA256[arm]
    assert _per_band(lm[ARM_SCIENTIFIC]) == {"<1K": 150, "1K-2.5K": 806, "2.5K-5K": 257, "5K-12K": 254,
                                             "12K-20K": 346, ">=20K": 459}
    assert _per_band(lm[ARM_GENERAL]) == {"<1K": 895, "1K-2.5K": 828, "2.5K-5K": 590, "5K-12K": 300,
                                          "12K-20K": 208, ">=20K": 294}


@needs_data
@pytest.mark.dataset
def test_the_counts(built):
    arms = built["arms"]
    assert _per_band(arms[ARM_SCIENTIFIC]) == {"<1K": 150, "1K-2.5K": 806, "2.5K-5K": 257, "5K-12K": 254,
                                               "12K-20K": 203, ">=20K": 286}
    assert _per_band(arms[ARM_GENERAL]) == {"<1K": 154, "1K-2.5K": 828, "2.5K-5K": 264, "5K-12K": 261,
                                            "12K-20K": 208, ">=20K": 294}
    cap = [r for r in arms[ARM_SCIENTIFIC] if r["strata"]["arm_source"] == "cap_english"]
    assert len(cap) == 124 and sum(r["gold_binary"] for r in cap) == 81
    assert Counter(r["strata"]["arm_band"] for r in cap) == {"12K-20K": 18, ">=20K": 106}
    assert {r["strata"]["length_source"] for r in cap} == {"markdown"}   # banded by the markdown's length
    pool = built["label_matched"]["pools"]["cap_english"]
    assert len(pool.pool) == 378 and sum(r["gold_binary"] for r in pool.pool) == 324
    drops = {d["rule"]: sum(d["removed"].values()) for d in pool.drops}
    assert drops["location"] == 0 and drops["dedup_duplicate"] == 20


@needs_data
@pytest.mark.dataset
def test_every_band_is_the_same_share_of_both_arms(built):
    arms, weights = built["arms"], built["chosen"]["weights"]
    sizes = {arm: [_per_band(rows).get(b, 0) for b in ARM_BAND_NAMES] for arm, rows in arms.items()}
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        assert B._within_rounding(dict(zip(ARM_BAND_NAMES, sizes[arm])), dict(zip(ARM_BAND_NAMES, weights)))
    n_s, n_g = len(arms[ARM_SCIENTIFIC]), len(arms[ARM_GENERAL])
    for s, g in zip(sizes[ARM_SCIENTIFIC], sizes[ARM_GENERAL]):
        assert abs(100 * s / n_s - 100 * g / n_g) < 100 * (1 / n_s + 1 / n_g)
    assert built["choice"]["chosen"]["breakpoint"] == ARM_BAND_NAMES.index("1K-2.5K")


@needs_data
@pytest.mark.dataset
def test_the_arms_are_the_label_stage_with_rows_removed(built):
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        lines = {r["item_id"]: B.serialize([r]) for r in built["label_matched"]["arms"][arm]}
        assert all(lines[r["item_id"]] == B.serialize([r]) for r in built["arms"][arm])


@needs_data
@pytest.mark.dataset
def test_bands_one_to_four_of_the_label_stage_are_the_three_benchmark_versions_rows(built):
    for arm, path in B.ITEM_PATHS.items():
        frozen = [r for r in read_items(REPO / path) if r["strata"]["arm_band"] in F.THREE_LABEL_BANDS]
        now = [r for r in built["label_matched"]["arms"][arm] if r["strata"]["arm_band"] in F.THREE_LABEL_BANDS]
        assert B.serialize(sorted(now, key=lambda r: r["item_id"])) == B.serialize(frozen)


@needs_data
@pytest.mark.dataset
def test_every_promise_holds(built):
    lm = built["label_matched"]
    B.check_arms(lm["arms"], lm["plans"], sources=K.CAP_ARM_SOURCES, id_patterns=K.CAP_ID_PATTERNS)
    F.check_label_matched(lm, {arm: read_items(REPO / p) for arm, p in B.ITEM_PATHS.items()}, built["cap_facts"])
    F.check_equal_four(built["arms"], lm["arms"], built["targets"], built["chosen"], built["take"])
    schemes = {(p.band, c.name): p.scheme(c.name).name for p in lm["plans"] for c in p.cells}
    assert schemes == {("<1K", "<1K"): "three-class", ("1K-2.5K", "1K-2.5K"): "three-class",
                       ("2.5K-5K", "2.5K-5K"): "three-class", ("5K-12K", "5K-12K"): "three-class",
                       ("12K-20K", "12K-20K"): "two-class", (">=20K", "20K-40K"): "two-class",
                       (">=20K", "40K-60K"): "two-class", (">=20K", "60K-80K"): "two-class",
                       (">=20K", ">=80K"): "two-class"}
    long_plan = next(p for p in lm["plans"] if p.band == ">=20K")
    assert [(m["step"], m["merged_with"]) for m in long_plan.merges] == [(">=100K", "80K-100K")]
    for arm, targets in built["targets"].items():   # two labels for the scientific arm, three for the general
        for t in targets:
            for c in t.cells:
                two = t.band in F.TWO_LABEL_BANDS and arm == ARM_SCIENTIFIC
                assert t.scheme(c) is (K.TWO_CLASS if two else B.THREE_CLASS)


@needs_data
@pytest.mark.dataset
def test_the_label_shares_are_within_rounding_on_the_matched_labels(built):
    for row in F.two_label_gaps(built["arms"], built["label_matched"]["plans"]):
        if row["cell"] is None and row["band"] == ">=20K":
            continue   # matched step by step, not as a band
        n_s, n_g = row["shares"][ARM_SCIENTIFIC]["n"], row["shares"][ARM_GENERAL]["n"]
        assert row["max_abs_gap"] < 100 * (1 / n_s + 1 / n_g), row


@needs_data
@pytest.mark.dataset
def test_every_row_validates_and_cap_rows_are_binary_only(built):
    for arm, rows in built["arms"].items():
        for r in rows:
            validate_item(r)
            assert (r["benchmark"] == "cap") == is_binary_only(r) == (r["gold_3class"] is None)
            assert re.fullmatch(K.CAP_ID_PATTERNS[r["strata"]["arm_source"]][1], r["item_id"])
            assert all(r[f] is None for f in ("evidence", "query", "candidate"))


@needs_data
@pytest.mark.dataset
@pytest.mark.skipif(not (REPO / CAPM.DEFAULT_MARKDOWN_DIR).is_dir(), reason="CAP's markdown is not on disk here")
def test_the_cap_rows_hydrate_to_their_papers_markdown(built):
    """The evidence is the paper's markdown from the pinned folder; the question, the answer and
    the label are the release's. `evidence_chars` is that markdown's length, the one the bands use."""
    cap = [r for r in built["arms"][ARM_SCIENTIFIC] if r["benchmark"] == "cap"]
    filled = hyd.hydrate(cap)
    answers = {a.item_id: a for a in CAPL.load_cap_answers()}
    for row in filled:
        a = answers[row["item_id"]]
        assert row["evidence"] == CAPM.load_paper(row["strata"]["paper"]).text
        assert row["evidence_chars"] == CAPM.markdown_length(row["evidence"])
        assert len(row["candidate"]) == row["candidate_chars"] and row["candidate"] == a.answer
        assert row["query"] == a.question and row["gold_binary"] == int(a.not_supported)


@needs_data
@pytest.mark.dataset
def test_the_accounting_closes(built):
    by_source: dict = {}
    for (band, source), v in built["lost"].items():
        assert v["pool"] == v["lost_to_labels"] + v["lost_to_length"] + v["lost_to_bands"] + v["kept"]
        if band not in B.LENGTH_STEPS:
            assert v["lost_to_length"] == 0
        for k in ("lost_to_length", "lost_to_bands", "kept"):
            by_source.setdefault(source, Counter())[k] += v[k]
    assert {s: c["lost_to_length"] for s, c in by_source.items() if c["lost_to_length"]} == {"triviaplus_general": 170}
    assert {s: c["lost_to_bands"] for s, c in by_source.items()} == {
        "climatecheck_test": 0, "climatecheck_train2026": 5, "covidqa": 10, "msumbench_medical": 246,
        "cap_english": 55, "triviaplus_general": 1_106}
