"""T9 — run hygiene, for **one** run.

T9 used to glob every file in `manifest/`, so the identical twelve-row table was written
into all four result directories and each one's T9 listed runs that had nothing to do
with it. The things pinned here are the ones that stop that returning:

* the table carries **exactly one row**, and it is the run whose predictions built the
  directory — resolved from the `predictions_<run_id>.jsonl` naming convention;
* a missing manifest is *stated*, never silently repaired by dumping every other run;
* the appended `reasoning tok` column renders **`n/a`** on a route that reports no
  reasoning-token count, because a `0` there reads as "it did not think" — the exact
  confident-null failure the thinking probe exists to prevent;
* a genuine zero on a route that *does* report the count still renders `0`, since the
  whole value of the column is telling those two states apart;
* the first eleven columns are byte-identical to what they always were.

One check runs against the real committed manifests and predictions. No network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report import (
    _T9_HEADERS,
    build_all_tables,
    join_predictions,
    run_id_from_predictions,
    table_t9,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"
MANIFEST_DIR = REPO_ROOT / "manifest"
PREDICTIONS_DIR = REPO_ROOT / "results" / "predictions"
PREDS_REASONING_MAX = (
    PREDICTIONS_DIR / "predictions_20260804T204759Z_condA_reasoning_max.jsonl"
)

#: The eleven columns T9 shipped with. Appending must never reorder or rename them.
_ORIGINAL_HEADERS = (
    "run_id", "model", "provider", "quant", "seed honoured", "reasoning disabled",
    "calls", "cached", "parse fails", "tok in", "tok out",
)


def _row(*, gold: str = "supported", pred: str = "supported",
         benchmark: str = "climatecheck") -> dict:
    return {
        "item_id": f"{benchmark}:x",
        "benchmark": benchmark,
        "domain": "scientific",
        "cluster_id": f"{benchmark}:c0",
        "gold_3class": gold,
        "pred_3class": pred,
        "evidence_chars": 1200,
        "strata": {},
    }


def _manifest(tmp_path: Path, run_id: str, **overrides) -> Path:
    """Write a manifest shaped like the committed ones, with fields overridden."""
    data = {
        "run_id": run_id,
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "provider": "nvidia",
        "quantization": "unknown",
        "seed_honoured": None,
        "reasoning_disabled": None,
        "n_calls": 559,
        "n_cached": 40,
        "n_parse_failures": 5,
        "tokens_in": 1418354,
        "tokens_out": 315538,
        "reasoning_tokens": 350892,
    }
    data.update(overrides)
    path = tmp_path / f"{run_id}.json"
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _hygiene_rows(table: str) -> list[list[str]]:
    """The data rows of the run-hygiene table — the one whose header starts `run_id`."""
    lines = [ln for ln in table.splitlines() if ln.startswith("|")]
    for i, line in enumerate(lines):
        if line.startswith("| run_id |"):
            body = lines[i + 2:]
            break
    else:
        return []
    rows = []
    for line in body:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(_T9_HEADERS):
            break
        rows.append(cells)
    return rows


def _cell(table: str, column: str) -> str:
    return _hygiene_rows(table)[0][_T9_HEADERS.index(column)]


# =================================================================================
# the naming convention that resolves a run
# =================================================================================


def test_run_id_is_the_predictions_stem_without_its_prefix() -> None:
    assert run_id_from_predictions(
        Path("results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl")
    ) == "20260804T204759Z_condA_reasoning_max"


def test_a_filename_outside_the_convention_yields_no_run_id() -> None:
    """Better a stated "no run id" than a confident wrong row."""
    assert run_id_from_predictions(Path("somewhere/my_predictions.jsonl")) is None
    assert run_id_from_predictions(Path("predictions_.jsonl")) is None


@pytest.mark.skipif(not MANIFEST_DIR.exists(), reason="manifests absent")
def test_every_committed_predictions_file_resolves_to_a_real_manifest() -> None:
    """The convention is asserted across all of them, not assumed from one."""
    predictions = sorted(PREDICTIONS_DIR.glob("predictions_*.jsonl"))
    assert predictions, "no committed predictions files"
    for path in predictions:
        run_id = run_id_from_predictions(path)
        assert run_id is not None, path
        assert (MANIFEST_DIR / f"{run_id}.json").exists(), path


# =================================================================================
# one row, and it is this run's
# =================================================================================


def test_the_table_carries_exactly_one_row(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_a")
    _manifest(tmp_path, "run_b")
    _manifest(tmp_path, "run_c")
    table = table_t9([_row()], tmp_path, run_id="run_b")
    assert len(_hygiene_rows(table)) == 1


def test_the_one_row_is_the_requested_run_and_no_other(tmp_path: Path) -> None:
    """The bug: a directory's T9 listed Nemotron Super runs it had nothing to do with."""
    _manifest(tmp_path, "run_a", model="OTHER-MODEL")
    _manifest(tmp_path, "run_b")
    table = table_t9([_row()], tmp_path, run_id="run_b")
    assert _cell(table, "run_id") == "run_b"
    assert "run_a" not in table
    assert "OTHER-MODEL" not in table


def test_the_original_eleven_columns_are_unchanged_and_in_order() -> None:
    assert _T9_HEADERS[:11] == _ORIGINAL_HEADERS


def test_the_reasoning_column_is_appended_after_tok_out() -> None:
    """The invariant is **adjacency to `tok out`**, which is what makes the cell readable.

    Being the *last* column is not part of the property: `items` and `calls/item` come
    after it. The guard on the original columns (`[:11]` unchanged) is a separate test.
    """
    assert _T9_HEADERS.index("reasoning tok") == _T9_HEADERS.index("tok out") + 1


def test_the_d40_columns_are_appended_after_the_original_twelve() -> None:
    """`items` and `calls/item` never displace an existing column."""
    assert _T9_HEADERS[:12] == (*_ORIGINAL_HEADERS, "reasoning tok")
    assert _T9_HEADERS[12:] == ("items", "calls/item")


def test_the_eleven_original_cells_come_straight_from_the_manifest(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_b")
    table = table_t9([_row()], tmp_path, run_id="run_b")
    assert _cell(table, "model") == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert _cell(table, "provider") == "nvidia"
    assert _cell(table, "quant") == "unknown"
    assert _cell(table, "calls") == "559"
    assert _cell(table, "cached") == "40"
    assert _cell(table, "parse fails") == "5"
    assert _cell(table, "tok in") == "1418354"
    assert _cell(table, "tok out") == "315538"


# =================================================================================
# the reasoning-token column, and the route that reports none
# =================================================================================


def test_reasoning_tokens_are_read_from_the_manifest(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_b", reasoning_tokens=350892)
    assert _cell(table_t9([_row()], tmp_path, run_id="run_b"), "reasoning tok") == "350892"


def test_a_genuine_zero_on_a_reporting_route_renders_zero(tmp_path: Path) -> None:
    """`direct` really did think nothing — that is a measurement, not a missing value."""
    _manifest(tmp_path, "run_b", reasoning_tokens=0, provider_api="openrouter")
    assert _cell(table_t9([_row()], tmp_path, run_id="run_b"), "reasoning tok") == "0"


def test_the_anthropic_route_renders_not_available_not_zero(tmp_path: Path) -> None:
    """That API has no reasoning-token field. A 0 would read as "it did not think".

    `run.py` sums the per-item `None`s with `or 0` into a field typed `int = 0`, so the
    stored value is an indistinguishable 0 — the honest cell comes from `provider_api`.
    """
    _manifest(tmp_path, "run_b", provider_api="anthropic", reasoning_tokens=0)
    assert _cell(table_t9([_row()], tmp_path, run_id="run_b"), "reasoning tok") == "n/a"


def test_an_explicit_null_also_renders_not_available(tmp_path: Path) -> None:
    """Forward compatibility if the manifest field is ever widened to `int | None`."""
    _manifest(tmp_path, "run_b", reasoning_tokens=None)
    assert _cell(table_t9([_row()], tmp_path, run_id="run_b"), "reasoning tok") == "n/a"


def test_a_manifest_predating_provider_api_is_treated_as_openrouter(tmp_path: Path) -> None:
    """The twelve committed manifests carry no `provider_api` key at all."""
    path = _manifest(tmp_path, "run_b")
    assert "provider_api" not in json.loads(path.read_text(encoding="utf-8"))
    assert _cell(table_t9([_row()], tmp_path, run_id="run_b"), "reasoning tok") == "350892"


# =================================================================================
# the cached-calls footnote
# =================================================================================


def test_cached_items_are_footnoted_with_their_count(tmp_path: Path) -> None:
    """With one row, "40 of these items were paid for elsewhere" is otherwise invisible."""
    _manifest(tmp_path, "run_b", n_cached=40)
    table = table_t9([_row()], tmp_path, run_id="run_b")
    assert "Token counts cover the calls this run made" in table
    assert "**40**" in table
    assert "billed to whichever run first called them" in table


def test_a_run_with_no_cached_items_says_so(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_b", n_cached=0)
    table = table_t9([_row()], tmp_path, run_id="run_b")
    assert "Token counts cover the calls this run made" in table
    assert "made every call itself" in table


# =================================================================================
# when the run cannot be resolved — stated, never papered over
# =================================================================================


def test_a_missing_manifest_does_not_fall_back_to_listing_other_runs(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_a")
    table = table_t9([_row()], tmp_path, run_id="absent_run")
    assert _hygiene_rows(table) == []
    assert "No manifest for `absent_run`" in table
    assert "run_a" not in table


def test_no_run_id_at_all_is_stated(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_a")
    table = table_t9([_row()], tmp_path, run_id=None)
    assert _hygiene_rows(table) == []
    assert "No run id" in table
    assert "run_a" not in table


# =================================================================================
# the sections that must not have changed
# =================================================================================


def test_parse_failure_and_uncontrolled_variable_sections_survive(tmp_path: Path) -> None:
    _manifest(tmp_path, "run_b")
    table = table_t9([_row(), _row(pred="parse_failure")], tmp_path, run_id="run_b")
    assert "## Parse failures by benchmark" in table
    assert "## Uncontrolled variable" in table
    assert "that stratum's comparison is void." in table
    assert "Quantization on the free endpoint is reported as `unknown`" in table


def test_parse_failures_are_still_counted_from_the_predictions(tmp_path: Path) -> None:
    """That section reads the predictions, not the manifest, so the one-run rule does not touch it."""
    _manifest(tmp_path, "run_b", n_parse_failures=999)
    table = table_t9([_row(), _row(pred="parse_failure")], tmp_path, run_id="run_b")
    section = table.split("## Parse failures by benchmark")[1]
    assert "| climatecheck | 2 | 1 | 50.0% |" in section


# =================================================================================
# against the real committed run
# =================================================================================


@pytest.mark.skipif(not PREDS_REASONING_MAX.exists(), reason="predictions absent")
def test_the_real_reasoning_max_run_documents_only_itself() -> None:
    """The directory whose T9 listed all twelve runs, including four Super ones."""
    run_id = run_id_from_predictions(PREDS_REASONING_MAX)
    rows = join_predictions(ITEMS_PILOT, PREDS_REASONING_MAX)
    table = table_t9(rows, MANIFEST_DIR, run_id=run_id)
    assert len(_hygiene_rows(table)) == 1
    assert _cell(table, "run_id") == "20260804T204759Z_condA_reasoning_max"
    assert _cell(table, "reasoning tok") == "350892"
    assert "nemotron-3-super" not in table
    assert "effort_medium" not in table


@pytest.mark.skipif(not PREDS_REASONING_MAX.exists(), reason="predictions absent")
def test_build_all_tables_threads_the_run_id_into_t9(tmp_path: Path) -> None:
    """End to end: the run id reaches T9 from `--predictions` with no extra argument."""
    written = build_all_tables(
        items_path=ITEMS_PILOT,
        predictions_path=PREDS_REASONING_MAX,
        tables_dir=tmp_path / "tables",
        manifest_dir=MANIFEST_DIR,
        resamples=20,
        balanced=True,
    )
    table = written["T9"].read_text(encoding="utf-8")
    assert len(_hygiene_rows(table)) == 1
    assert _cell(table, "run_id") == "20260804T204759Z_condA_reasoning_max"
    assert _cell(table, "reasoning tok") == "350892"
