"""The de-duplicated matched arms (``src/dedup_arms.py``).

Two layers. The synthetic tests pin the rule on hand-built rows: the key includes the
question, a conflicting group loses every copy, an agreeing group keeps its smallest
``item_id``, untouched rows are byte-identical, and no text can reach the output. The
``dataset``-marked tests pin the build against the frozen v1 files: the recorded counts,
and that the committed v2 files are exactly what a fresh build produces.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src import dedup_arms as D
from src.artifacts import read_items, sha256_file, verify_sha256
from src.paths import is_full_benchmark_items

#: Two scripts these tests read are kept out of some copies of the repository; the tests skip there.
needs_export_script = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "scripts" / "export_constructed_benchmarks.py").is_file(),
    reason="scripts/export_constructed_benchmarks.py is not in this copy of the repository")
needs_arm_drivers = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "scripts" / "run_matched_arms.sh").is_file(),
    reason="the matched arms' drivers are not in this copy of the repository")


def _row(item_id: str, *, evidence: str, candidate: str, query: str | None, gold: str,
         arm: str = "general", benchmark: str = "triviaplus", band: str = "<1K") -> dict:
    return {
        "item_id": item_id, "benchmark": benchmark, "domain": "general",
        "task_type": "rag_qa_faithfulness", "cluster_id": f"triviaplus:{item_id.split(':')[2]}",
        "evidence": evidence, "query": query, "candidate": candidate,
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
        "gold_label_source": "test", "evidence_chars": len(evidence),
        "candidate_chars": len(candidate), "sample_weight": 1.0,
        "strata": {"arm": arm, "arm_source": "triviaplus_general", "arm_band": band},
    }


def _stripped(rows: list[dict]) -> list[dict]:
    """The committed form: same rows with the text fields null."""
    out = []
    for r in rows:
        c = copy.deepcopy(r)
        for name in D.TEXT_FIELDS:
            c[name] = None
        out.append(c)
    return out


PASSAGE = "The home side scored two goals before the break. One goal came in the first ten minutes."


# ── the key ───────────────────────────────────────────────────────────────────────────

def test_the_question_is_part_of_the_key():
    a = _row("triviaplus:train:resp0001:sent00", evidence=PASSAGE, candidate="2",
             query="How many goals did the home side score before the break?", gold="supported")
    b = _row("triviaplus:train:resp0002:sent00", evidence=PASSAGE, candidate="2",
             query="How many goals came in the first ten minutes?", gold="contradicted")
    assert D.dedup_key(a) != D.dedup_key(b), "same passage and answer under different questions are different claims"
    plan = D.plan_dedup([a, b])
    assert plan["removed"] == [] and plan["groups"] == []


def test_a_null_query_keys_as_empty_and_is_stable():
    a = _row("climatecheck:test:claim0001:abs0000001", evidence="abstract", candidate="claim",
             query=None, gold="supported", benchmark="climatecheck", arm="scientific")
    assert D.dedup_key(a) == D.dedup_key(copy.deepcopy(a))


def test_keying_an_unhydrated_row_is_refused():
    a = _stripped([_row("triviaplus:train:resp0001:sent00", evidence="x", candidate="y", query="q", gold="supported")])[0]
    with pytest.raises(D.DedupError, match="hydrate before keying"):
        D.dedup_key(a)


# ── the rule ──────────────────────────────────────────────────────────────────────────

def test_a_conflicting_group_loses_every_copy():
    rows = [
        _row("triviaplus:test:resp0010:sent00", evidence=PASSAGE, candidate="True", query="q", gold="not_mentioned"),
        _row("triviaplus:test:resp0011:sent00", evidence=PASSAGE, candidate="True", query="q", gold="contradicted"),
        _row("triviaplus:test:resp0012:sent00", evidence=PASSAGE, candidate="True", query="q", gold="contradicted"),
    ]
    plan = D.plan_dedup(rows)
    assert plan["keep"] == {}
    assert [r["reason"] for r in plan["removed"]] == [D.REASON_CONFLICT] * 3
    assert all(r["kept_item_id"] is None for r in plan["removed"])
    (group,) = plan["groups"]
    assert group["conflicting"] and group["n_rows"] == 3 and group["kept_item_id"] is None


def test_an_agreeing_group_keeps_the_smallest_item_id_and_counts_the_rest():
    rows = [
        _row("triviaplus:test:resp0021:sent00", evidence=PASSAGE, candidate="Jeff", query="q", gold="supported"),
        _row("triviaplus:test:resp0020:sent00", evidence=PASSAGE, candidate="Jeff", query="q", gold="supported"),
        _row("triviaplus:test:resp0030:sent00", evidence="other", candidate="Jeff", query="q", gold="supported"),
    ]
    plan = D.plan_dedup(rows)
    assert plan["keep"] == {
        "triviaplus:test:resp0020:sent00": ("dup-0001", 1),
        "triviaplus:test:resp0030:sent00": (None, 0),
    }
    (removed,) = plan["removed"]
    assert removed["item_id"] == "triviaplus:test:resp0021:sent00"
    assert removed["reason"] == D.REASON_DUPLICATE
    assert removed["kept_item_id"] == "triviaplus:test:resp0020:sent00"


def test_group_numbering_does_not_depend_on_input_order():
    rows = [
        _row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported"),
        _row("triviaplus:test:resp0002:sent00", evidence="A", candidate="x", query="q", gold="supported"),
        _row("triviaplus:test:resp0003:sent00", evidence="B", candidate="y", query="q", gold="supported"),
        _row("triviaplus:test:resp0004:sent00", evidence="B", candidate="y", query="q", gold="supported"),
    ]
    forward = D.plan_dedup(rows)["keep"]
    backward = D.plan_dedup(list(reversed(rows)))["keep"]
    assert forward == backward
    assert forward["triviaplus:test:resp0001:sent00"] == ("dup-0001", 1)
    assert forward["triviaplus:test:resp0003:sent00"] == ("dup-0002", 1)


def test_a_group_spanning_arms_is_refused():
    rows = [
        _row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported", arm="general"),
        _row("triviaplus:test:resp0002:sent00", evidence="A", candidate="x", query="q", gold="supported", arm="scientific"),
    ]
    with pytest.raises(D.DedupError, match="spans arms"):
        D.plan_dedup(rows)


def test_a_duplicate_item_id_is_refused():
    a = _row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported")
    with pytest.raises(D.DedupError, match="duplicate item_id"):
        D.plan_dedup([a, copy.deepcopy(a)])


# ── applying the plan to the committed rows ───────────────────────────────────────────

def test_apply_plan_keeps_order_stamps_strata_and_leaves_other_fields_byte_identical():
    hydrated = [
        _row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported"),
        _row("triviaplus:test:resp0002:sent00", evidence="A", candidate="x", query="q", gold="supported"),
        _row("triviaplus:test:resp0003:sent00", evidence="B", candidate="y", query="q", gold="contradicted"),
    ]
    committed = _stripped(hydrated)
    out = D.apply_plan(committed, D.plan_dedup(hydrated))
    assert [r["item_id"] for r in out] == ["triviaplus:test:resp0001:sent00", "triviaplus:test:resp0003:sent00"]
    assert out[0]["strata"]["dup_group_id"] == "dup-0001" and out[0]["strata"]["dup_copies_removed"] == 1
    assert out[1]["strata"]["dup_group_id"] is None and out[1]["strata"]["dup_copies_removed"] == 0
    for got, want in zip(out, [committed[0], committed[2]], strict=True):
        for key in want:
            if key != "strata":
                assert got[key] == want[key]
        assert {k: v for k, v in got["strata"].items() if not k.startswith("dup_")} == want["strata"]
    # the inputs were not mutated
    assert "dup_group_id" not in committed[0]["strata"]


def test_apply_plan_refuses_to_write_text():
    hydrated = [_row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported")]
    with pytest.raises(D.DedupError, match="carries text"):
        D.apply_plan(hydrated, D.plan_dedup(hydrated))


def test_removed_rows_carry_no_text():
    rows = [
        _row("triviaplus:test:resp0001:sent00", evidence="A", candidate="x", query="q", gold="supported"),
        _row("triviaplus:test:resp0002:sent00", evidence="A", candidate="x", query="q", gold="contradicted"),
    ]
    for r in D.plan_dedup(rows)["removed"]:
        assert not (set(r) & set(D.TEXT_FIELDS))


def test_the_v2_files_are_full_benchmark_item_files():
    for path in D.V2_ARMS.values():
        assert is_full_benchmark_items(path)


# ── One arm file per arm, and it is the de-duplicated one ─────────────────────────────
# The pre-dedup arm files, the tables built from them and the ARMS_VERSION switch no
# longer exist, so the invariant worth protecting is not "v2 is the default" but "v1 has
# nowhere left to come back from". The dangerous regression is the sampler writing the
# duplicated arms under the de-duplicated names: no error, every count silently wrong.

def test_there_is_exactly_one_arm_file_per_arm_and_it_is_the_deduplicated_one():
    from src import paths
    assert {p.name for p in paths.MATCHED_ARM_ITEMS.values()} == {
        "items_arm_scientific.jsonl", "items_arm_general.jsonl"}
    assert D.V2_ARMS == paths.MATCHED_ARM_ITEMS
    # and the version machinery is gone rather than merely unused
    for removed in ("MATCHED_ARMS_VERSION", "MATCHED_ARM_ITEMS_BY_VERSION", "superseded_arm_file"):
        assert not hasattr(paths, removed), removed


def test_the_sampler_writes_an_intermediate_never_the_canonical_arm_file():
    """The whole point of the two-stage chain. If the sampler is ever repointed at the
    canonical names it overwrites de-duplicated arms with duplicated ones, silently."""
    from src import sample_matched_arms as arms
    from src import paths
    canonical = {p.name for p in paths.MATCHED_ARM_ITEMS.values()}
    assert arms.SCIENTIFIC_ITEMS_PATH.name == "items_arm_scientific_raw.jsonl"
    assert arms.GENERAL_ITEMS_PATH.name == "items_arm_general_raw.jsonl"
    assert arms.SCIENTIFIC_ITEMS_PATH.name not in canonical
    assert arms.GENERAL_ITEMS_PATH.name not in canonical
    # dedup consumes exactly what the sampler produces
    assert {p.name for p in D.V1_ARMS.values()} == {
        arms.SCIENTIFIC_ITEMS_PATH.name, arms.GENERAL_ITEMS_PATH.name}


def test_the_intermediate_is_gitignored_so_the_duplicated_arms_cannot_be_committed():
    assert "items/items_arm_*_raw.jsonl" in Path(".gitignore").read_text(encoding="utf-8")


@needs_export_script
def test_the_export_script_has_one_buildable_version_and_shares_the_registry():
    from scripts import export_constructed_benchmarks as X
    assert X.VERSIONS == ("v2",) and X.DEFAULT_VERSION == "v2"
    assert X.ARMS["v2"] == D.V2_ARMS and "v1" not in X.ARMS
    # "v1" survives as a column-set name only, and still means the 35-column schema
    assert len(X.columns_for("v2")) == 37 and len(X.columns_for("v1")) == 35
    assert X.columns_for("v2")[18:20] == ["dup_group_id", "dup_copies_removed"]


@needs_arm_drivers
def test_neither_driver_offers_a_version_switch_any_more():
    for name in ("run_matched_arms.sh", "run_matched_arms_opus.sh"):
        text = Path("scripts", name).read_text(encoding="utf-8")
        assert "ARMS_VERSION" not in text, name
        assert "SCI=items/items_arm_scientific.jsonl" in text, name
        assert "GEN=items/items_arm_general.jsonl" in text, name
        assert "_raw.jsonl" not in text, name
        for line in text.splitlines():
            if "run_stage" in line and "items_arm_" in line:
                assert "$SCI" in line or "$GEN" in line, (name, line)


# ── the build against the frozen v1 files ─────────────────────────────────────────────

pytestmark_dataset = pytest.mark.dataset


@pytest.mark.dataset
def test_committed_v2_files_verify_and_carry_the_d81_counts():
    for path in (*D.V2_ARMS.values(), D.REMOVED_ROWS_PATH):
        assert path.exists(), f"{path} missing — run python -m src.dedup_arms"
        assert verify_sha256(path), f"{path} does not match its sidecar"
    sci, gen = (read_items(D.V2_ARMS[a]) for a in ("scientific", "general"))
    removed = read_items(D.REMOVED_ROWS_PATH)
    assert (len(sci), len(gen), len(removed)) == (1245, 2485, 68)
    assert dict(__import__("collections").Counter(r["reason"] for r in removed)) == {
        D.REASON_CONFLICT: 11, D.REASON_DUPLICATE: 57}
    assert dict(__import__("collections").Counter(r["arm"] for r in removed)) == {"general": 65, "scientific": 3}
    for rows in (sci, gen):
        for r in rows:
            assert all(r[name] is None for name in D.TEXT_FIELDS)
            assert "dup_group_id" in r["strata"] and "dup_copies_removed" in r["strata"]
    kept_with_copies = [r for r in sci + gen if r["strata"]["dup_group_id"]]
    assert len(kept_with_copies) == 51
    assert sum(r["strata"]["dup_copies_removed"] for r in kept_with_copies) == 57
    v1_ids = {r["item_id"] for a in D.V1_ARMS.values() for r in read_items(a)}
    assert {r["item_id"] for r in sci + gen} | {r["item_id"] for r in removed} == v1_ids


@pytest.mark.dataset
def test_a_fresh_build_reproduces_the_committed_v2_files_byte_for_byte(tmp_path: Path):
    from src.artifacts import write_items
    result = D.build()
    for arm, path in D.V2_ARMS.items():
        scratch = tmp_path / path.name
        write_items(scratch, result["v2"][arm])
        assert sha256_file(scratch) == sha256_file(path), f"{path} is not what the builder produces now"
    scratch = tmp_path / D.REMOVED_ROWS_PATH.name
    write_items(scratch, result["removed"])
    assert sha256_file(scratch) == sha256_file(D.REMOVED_ROWS_PATH)
    report = result["report"]
    assert report["groups"]["total"] == 56 and report["groups"]["conflicting"] == 5
    assert report["long_band_mismatch_v2"] == {
        "12K-20K": {"scientific": 29, "general": 31}, ">=20K": {"scientific": 111, "general": 112}}
    committed_report = json.loads(D.REPORT_PATH.read_text(encoding="utf-8"))
    assert committed_report["arms_v2"] == report["arms_v2"]
